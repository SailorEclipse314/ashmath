"""Graphics cards through OpenCL, the driver that comes with them, called with ctypes.

Nothing has to be installed for this: without a driver there are just no cards. Everything that
talks to a card is here. kernels.py has the programs that run on it."""

import atexit
import ctypes
import sys
from ctypes import byref, c_char_p, c_double, c_float, c_int32, c_size_t, c_uint32, c_uint64, c_void_p, POINTER, sizeof
from threading import RLock

__all__ = []

_KINDS = {2: "cpu", 4: "gpu", 8: "accelerator"}
_NOT_FOUND = -1
_NO_MEMORY = (-4, -5, -6, -61)          # no memory object, resources, host memory; too large for one piece

_ended = [False]                        # Python is going away, and the driver may be gone already
atexit.register(lambda: _ended.__setitem__(0, True))


class CardError(RuntimeError):
    """OpenCL said no."""


def _open():
    """The driver, or None."""
    if sys.platform == "win32":
        tries = [lambda: ctypes.WinDLL("OpenCL.dll", winmode=0x800)]          # only from Windows's own folder
    elif sys.platform == "darwin":
        tries = [lambda: ctypes.CDLL("/System/Library/Frameworks/OpenCL.framework/OpenCL")]
    else:
        tries = [lambda name=name: ctypes.CDLL(name) for name in ("libOpenCL.so.1", "libOpenCL.so")]
    for attempt in tries:
        try:
            lib = attempt()
            _declare(lib)
            return lib
        except (OSError, AttributeError):
            pass
    return None


def _declare(lib):
    """The inputs of the functions that are used here. Those that aren't in the list return an error code."""
    p, code, n = c_void_p, POINTER(c_int32), c_uint32
    made = {"clCreateContext": [p, n, POINTER(p), p, p, code], "clCreateCommandQueue": [p, p, c_uint64, code],
            "clCreateProgramWithSource": [p, n, POINTER(c_char_p), POINTER(c_size_t), code],
            "clCreateKernel": [p, c_char_p, code], "clCreateBuffer": [p, c_uint64, c_size_t, p, code]}
    others = {"clGetPlatformIDs": [n, p, p], "clGetPlatformInfo": [p, n, c_size_t, p, p], "clGetDeviceIDs": [p, c_uint64, n, p, p],
              "clGetDeviceInfo": [p, n, c_size_t, p, p], "clBuildProgram": [p, n, p, c_char_p, p, p],
              "clGetProgramBuildInfo": [p, p, n, c_size_t, p, p], "clSetKernelArg": [p, n, c_size_t, p],
              "clGetKernelWorkGroupInfo": [p, p, n, c_size_t, p, p],
              "clEnqueueWriteBuffer": [p, p, n, c_size_t, c_size_t, p, n, p, p],
              "clEnqueueReadBuffer": [p, p, n, c_size_t, c_size_t, p, n, p, p],
              "clEnqueueNDRangeKernel": [p, p, n, p, p, p, n, p, p], "clFinish": [p], "clReleaseMemObject": [p]}
    for name, inputs in list(made.items()) + list(others.items()):
        f = getattr(lib, name)
        f.argtypes, f.restype = inputs, p if name in made else c_int32


def _checked(code, what):
    if code in _NO_MEMORY:
        raise MemoryError(f"the graphics card doesn't have enough free memory to {what}")
    if code:
        raise CardError(f"the graphics card couldn't {what} (OpenCL error {code})")


class _Queue:
    """What is needed to send work to one card. It is made when the card is first used."""

    def __init__(self, lib, device):
        code = c_int32()
        self.lib, self.device, self.lock = lib, device, RLock()
        self.context = lib.clCreateContext(None, 1, byref(c_void_p(device)), None, None, byref(code))
        _checked(code.value, "start")
        self.queue = lib.clCreateCommandQueue(self.context, device, 0, byref(code))
        _checked(code.value, "start")
        self.kernels = {}

    def kernel(self, source):
        """The program with this text, whose function is called run."""
        if source not in self.kernels:
            lib, code, text = self.lib, c_int32(), source.encode()
            program = lib.clCreateProgramWithSource(self.context, 1, byref(c_char_p(text)), None, byref(code))
            _checked(code.value, "read a program")
            if lib.clBuildProgram(program, 1, byref(c_void_p(self.device)), None, None, None):
                size = c_size_t()
                lib.clGetProgramBuildInfo(program, self.device, 0x1183, 0, None, byref(size))
                log = ctypes.create_string_buffer(size.value + 1)
                lib.clGetProgramBuildInfo(program, self.device, 0x1183, size.value, log, None)
                raise CardError("the graphics card's driver couldn't compile a program: " + log.value.decode(errors="replace").strip()[:1000])
            made = lib.clCreateKernel(program, b"run", byref(code))
            _checked(code.value, "load a program")
            self.kernels[source] = made
        return self.kernels[source]

    def run(self, source, args, sizes, group=None, first=0):
        """Run a program. args are Buffers and ctypes numbers, and an int n is room for n bytes in each group.
        With one size, the places are counted from first."""
        with self.lock:
            kernel, n = self.kernel(source), len(sizes)
            for k, a in enumerate(args):
                size, at = (sizeof(c_void_p), byref(c_void_p(a.handle))) if isinstance(a, Buffer) else \
                    (a, None) if isinstance(a, int) else (sizeof(a), byref(a))
                _checked(self.lib.clSetKernelArg(kernel, k, size, at), "take the inputs of a program")
            many = c_size_t * n
            _checked(self.lib.clEnqueueNDRangeKernel(self.queue, kernel, n, many(first) if first else None, many(*sizes), many(*group) if group else None,
                                                     0, None, None), "run a program")
            # Waiting lets Ctrl-C through between two programs, and errors come from the right one.
            _checked(self.lib.clFinish(self.queue), "finish a program")

    def largest_group(self, source):
        """How many places can work together in this program."""
        size = c_size_t()
        with self.lock:
            _checked(self.lib.clGetKernelWorkGroupInfo(self.kernel(source), self.device, 0x11B0, sizeof(size), byref(size), None), "say how it works")
        return size.value


class Buffer:
    """Memory on a card."""

    def __init__(self, queue, size, data=None):
        self.queue, self.size, self.handle = queue, size, None
        code = c_int32()
        with queue.lock:
            handle = queue.lib.clCreateBuffer(queue.context, 1, max(size, 1), None, byref(code))
            _checked(code.value, f"hold {size} bytes")
            self.handle = handle
            if data is not None and size:
                _checked(queue.lib.clEnqueueWriteBuffer(queue.queue, handle, 1, 0, size, data, 0, None, None), "take data")

    def read(self, start=0, size=None):
        """What is in it, or size bytes from start on, as bytes."""
        size = self.size - start if size is None else size
        if not size:
            return b""
        data = bytearray(size)
        with self.queue.lock:
            _checked(self.queue.lib.clEnqueueReadBuffer(self.queue.queue, self.handle, 1, start, size, (ctypes.c_char * size).from_buffer(data),
                                                        0, None, None), "give data back")
        return bytes(data)

    def __del__(self):
        if getattr(self, "handle", None) and not _ended[0]:
            self.queue.lib.clReleaseMemObject(self.handle)


class Card:
    """One device that OpenCL knows."""

    def __init__(self, lib, device):
        self._lib, self._device, self._queue = lib, device, None
        kind = self._number(0x1000, c_uint64)
        self.name = " ".join(self._text(0x102B).split())
        self.kind = next((name for bit, name in _KINDS.items() if kind & bit), "accelerator")
        self.cores = self._number(0x1002, c_uint32)
        self.memory = self._number(0x101F, c_uint64)
        self.largest = self._number(0x1010, c_uint64)          # bytes in one piece
        self.has_doubles = "cl_khr_fp64" in self._text(0x1030).split()

    def _info(self, what):
        size = c_size_t()
        _checked(self._lib.clGetDeviceInfo(self._device, what, 0, None, byref(size)), "say what it is")
        data = ctypes.create_string_buffer(size.value or 1)
        _checked(self._lib.clGetDeviceInfo(self._device, what, size.value, data, None), "say what it is")
        return data

    def _number(self, what, kind):
        return kind.from_buffer_copy(self._info(what).raw.ljust(sizeof(kind), b"\0")).value

    def _text(self, what):
        return self._info(what).value.decode(errors="replace")

    @property
    def queue(self):
        if self._queue is None:
            self._queue = _Queue(self._lib, self._device)
        return self._queue

    def buffer(self, size, data=None):
        if size > self.largest:
            raise MemoryError(f"{self.name} takes at most {self.largest // 10**6} MB in one piece, and this is {size // 10**6} MB")
        return Buffer(self.queue, size, data)


def _cards():
    """Every device of every OpenCL driver."""
    lib = _open()
    if lib is None:
        return []

    def handles(ask):
        count = c_uint32()
        if ask(0, None, byref(count)) or not count.value:
            return []
        found = (c_void_p * count.value)()
        return [] if ask(count.value, found, None) else list(found)
    cards = []
    for platform in handles(lib.clGetPlatformIDs):
        for device in handles(lambda n, out, count: lib.clGetDeviceIDs(platform, 0xFFFFFFFF, n, out, count)):
            try:
                cards.append(Card(lib, device))
            except (CardError, MemoryError):          # a driver that is broken shouldn't hide the others
                pass
    return cards


def real(x, single):
    """x as an input of a program."""
    return (c_float if single else c_double)(x)
