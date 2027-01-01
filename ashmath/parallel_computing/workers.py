"""Other Python processes that wait for work, because one process runs Python code on only one core.

They are started when they are needed first and stay until the program ends. Python's own
multiprocessing isn't used, because on Windows it runs the user's program again in each process
unless that is written in a special way."""

import atexit
import os
import pickle
import queue
import struct
import subprocess
import sys
import threading

from .sending import packed

__all__ = []


# ---------------------------------------------------------------------------
# Messages: 8 bytes with the length, and then the message
# ---------------------------------------------------------------------------

def _write(file, data):
    file.write(struct.pack("<Q", len(data)))
    file.write(data)
    file.flush()


def _read(file):
    """The next message, or None at the end."""
    head = file.read(8)
    if len(head) < 8:
        return None
    size, = struct.unpack("<Q", head)
    data = file.read(size)
    return data if len(data) == size else None


# ---------------------------------------------------------------------------
# In the other process
# ---------------------------------------------------------------------------

def serve():
    """Do what comes in, until there is no more."""
    import signal
    signal.signal(signal.SIGINT, signal.SIG_IGN)       # Ctrl-C is for the main process, which then stops this one
    come, go = os.fdopen(os.dup(0), "rb"), os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)                                      # so that print doesn't get in between
    nothing = os.open(os.devnull, os.O_RDONLY)
    os.dup2(nothing, 0)
    from ..core.num import Num
    from ..core.state import _floats
    from .devices import use_cores
    use_cores(1)
    work = problem = None
    while True:
        data = _read(come)
        if data is None:
            return
        try:
            what, *rest = pickle.loads(data)
            if what == "work":
                work = problem = None
                try:
                    (Num.precision, _floats[0]), work = rest[0], pickle.loads(rest[1])
                except BaseException as e:             # it is the answer to the first piece
                    problem = e
                continue
            if problem is not None:
                raise problem
            answer = True, work(rest[0])
        except BaseException as e:
            answer = False, e
        try:
            data = packed(answer)
            if not answer[0]:
                pickle.loads(data)                     # some exceptions can be sent, but not read
        except Exception as e:
            data = packed((False, RuntimeError(f"{type(answer[1]).__name__}: {answer[1]}" if not answer[0] else
                                               f"another process can't send this answer back: {e}")))
        _write(go, data)


# ---------------------------------------------------------------------------
# In the main process
# ---------------------------------------------------------------------------

# without_core is for ashmath's tests of the Python version.
_START = "import sys; sys.path[:] = {path!r}; {without_core}from ashmath.parallel_computing.workers import serve; serve()"


class _Worker:
    def __init__(self):
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        path = [root] + [os.path.abspath(p) for p in sys.path if isinstance(p, str)]
        without_core = "sys.modules['ashmath._native'] = None; " if sys.modules.get("ashmath._native", 0) is None else ""
        options = {"creationflags": 0x08000000} if sys.platform == "win32" else {}      # no window
        try:
            sys.stderr.fileno()
            errors = None
        except (AttributeError, OSError, ValueError):  # a window without a console
            errors = subprocess.DEVNULL
        self.process = subprocess.Popen([sys.executable, "-c", _START.format(path=path, without_core=without_core)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                        stderr=errors, **options)
        self.owner = os.getpid()

    def send(self, data):
        _write(self.process.stdin, data)

    def answer(self, data):
        """(did it work?, the answer or the exception)"""
        self.send(data)
        found = _read(self.process.stdout)
        if found is None:
            raise RuntimeError("a process of parallel_map ended before its work was done, maybe because there wasn't enough memory")
        return pickle.loads(found)

    def is_alive(self):
        return self.owner == os.getpid() and self.process.poll() is None

    def stop(self):
        self.process.kill()
        self.process.wait()
        self.process.stdin.close()
        self.process.stdout.close()


_waiting = []                                          # workers without work
_lock = threading.Lock()


@atexit.register
def _stop_all():
    while _waiting:
        worker = _waiting.pop()
        if worker.owner == os.getpid():
            worker.stop()


def ready():
    """How many workers are there already?"""
    with _lock:
        _waiting[:] = [w for w in _waiting if w.is_alive()]
        return len(_waiting)


def _hired(count):
    ready()
    with _lock:
        found = [_waiting.pop() for _ in range(min(count, len(_waiting)))]
    try:
        while len(found) < count:
            found.append(_Worker())
    except OSError:                                    # no more processes: go on with these
        if not found:
            raise
    return found


def run(work, settings, pieces, count):
    """[work(piece) for piece in pieces], on this many processes. work and the pieces are packed already."""
    start = packed(("work", settings, work))
    todo, done = queue.Queue(), queue.Queue()
    for k, piece in enumerate(pieces):
        todo.put((k, piece))
    stop = threading.Event()

    def look_after(worker):
        try:
            worker.send(start)
            while not stop.is_set():
                try:
                    k, piece = todo.get_nowait()
                except queue.Empty:
                    break
                done.put((k, *worker.answer(piece)))
        except BaseException as e:
            done.put((-1, False, e))
        finally:
            done.put(None)
    team = _hired(min(count, len(pieces)))
    threads = [threading.Thread(target=look_after, args=(worker,), daemon=True) for worker in team]
    answers, errors, fine = [None] * len(pieces), {}, False
    try:
        for thread in threads:
            thread.start()
        busy = len(team)
        while busy:
            try:
                found = done.get(timeout=0.2)          # Ctrl-C on Windows doesn't get through without a timeout
            except queue.Empty:
                continue
            if found is None:
                busy -= 1
            elif found[1]:
                answers[found[0]] = found[2]
            else:                                      # the first pieces have been given out, so the first error is among them
                errors[found[0]] = found[2]
                stop.set()
        fine = -1 not in errors
    finally:
        stop.set()
        if fine:
            with _lock:
                _waiting.extend(team)
        else:
            for worker in team:
                worker.stop()
    if errors:
        raise errors[min(errors)]
    return answers
