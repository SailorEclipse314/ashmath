"""Which processors and graphics cards there are, and which of them do the work."""

import os
from array import array
from ctypes import c_uint32

from ..core import floats
from ..core.floats import Floats, PythonFloats
from . import opencl
from .kernels import product_program

try:
    from .. import _native
    _native.set_cores
except (ImportError, AttributeError):    # not built, or built from older code
    _native = None

__all__ = ["ComputeDevice", "compute_devices", "use_device", "use_cores"]


class ComputeDevice:
    """A processor or a graphics card that can calculate for ashmath. `compute_devices` lists them.

    See Also
    --------
    compute_devices : All of them.
    use_device : Choose one.

    Examples
    --------
    >>> processor = compute_devices()[0]
    >>> processor.kind, processor.digits
    ('cpu', 15)
    """

    def __init__(self, card=None):
        self._card = card

    @property
    def name(self):
        """What its maker calls it."""
        return self._card.name if self._card else "this computer's processor"

    @property
    def kind(self):
        """"gpu" for a graphics card, "cpu" for a processor, "accelerator" for anything else."""
        return self._card.kind if self._card else "cpu"

    @property
    def runs_with(self):
        """What does the work: "C++", "Python" or "OpenCL"."""
        return "OpenCL" if self._card else "C++" if _native else "Python"

    @property
    def cores(self):
        """How many parts work at the same time. A core of a graphics card has many small ones in it, so the numbers of different cards can't be compared."""
        return self._card.cores if self._card else _cores_now()

    @property
    def memory(self):
        """Its own memory in bytes, or None for the processor."""
        return self._card.memory if self._card else None

    @property
    def digits(self):
        """15, or 7 for a card that only has floats with 32 bits."""
        return 15 if self._card is None or self._card.has_doubles else 7

    def __eq__(self, other):
        return self._card is other._card if isinstance(other, ComputeDevice) else NotImplemented

    def __hash__(self):
        return hash(id(self._card))

    def __repr__(self):
        memory = f", {self.memory / 2**30:.1f} GB" if self.memory else ""
        return f"<{self.kind}: {self.name}, {self.cores} core{'s' if self.cores != 1 else ''}{memory}, {self.digits} digits, with {self.runs_with}>"


_PROCESSOR = ComputeDevice()
_found = [None]


def compute_devices():
    """The processor, and every graphics card that ashmath can use.

    Returns
    -------
    list of ComputeDevice
        The processor with ashmath's own code always comes first.

    See Also
    --------
    use_device : Choose one of them.
    FloatArray : Long lists of numbers to calculate with there.

    Notes
    -----
    Graphics cards are used through OpenCL, which is a part of the usual drivers from NVIDIA, AMD and Intel, and of macOS. Nothing else has to be installed. If your card
    is missing in the list, install the newest driver from its maker.

    A processor can be in the list twice, if it has an OpenCL driver too.

    Examples
    --------
    >>> [device.kind for device in compute_devices()][0]
    'cpu'
    """
    if _found[0] is None:
        _found[0] = [ComputeDevice(card) for card in opencl._cards()]
    return [_PROCESSOR] + _found[0]


class _Setting:
    """What use_cores and use_device return. It stays, unless a with statement ends it."""

    def __init__(self, text, undo):
        self._text, self._undo = text, undo

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self._undo()

    def __repr__(self):
        return self._text


# ---------------------------------------------------------------------------
# Cores
# ---------------------------------------------------------------------------

_cores = [0]                                 # 0 for all


def _cores_now():
    return _cores[0] or os.cpu_count() or 1


def use_cores(count=None):
    """Choose how many cores of the processor ashmath may use.

    Parameters
    ----------
    count : int, optional
        How many. Without it, all of them, as at the start.

    Returns
    -------
    setting
        You can ignore it, or use it in a with statement, after which the old number comes back.

    Raises
    ------
    ValueError
        If count isn't a whole number from 1 up.

    See Also
    --------
    parallel_map, parallel_sum : Your own functions on several cores.
    use_device : A graphics card for arrays and fast matrices.

    Notes
    -----
    It holds for everything that the C++ core does on several cores, such as matrices and primes, and for the processes of `parallel_map`. Fewer cores leave some for
    other programs. The answers are the same with any number.

    Examples
    --------
    >>> with use_cores(2) as setting:
    ...     print(setting, inverse(Matrix([[1, 2], [3, 4]]))[0, 0])
    <2 cores> -2
    """
    if count is not None and (not isinstance(count, int) or isinstance(count, bool) or not 1 <= count <= 1024):
        raise ValueError("count must be a whole number from 1 to 1024")
    before = _cores[0]

    def change(to):
        _cores[0] = to
        if _native:
            _native.set_cores(to)
    change(count or 0)
    now = _cores_now()
    return _Setting(f"<{now} core{'s' if now != 1 else ''}>", lambda: change(before))


# ---------------------------------------------------------------------------
# Devices
# ---------------------------------------------------------------------------

_chosen = [_PROCESSOR, False]                # the device for new arrays, and if they have only 7 digits


def _device(device, single=None):
    """(ComputeDevice, single) from what a user gives, None for what use_device chose."""
    if device is None:
        device, usual = _chosen
    else:
        usual = False
    single = usual if single is None else bool(single)
    if isinstance(device, str):
        if device not in ("cpu", "gpu"):
            raise ValueError('the device must be "cpu", "gpu" or one from compute_devices()')
        if device == "cpu":
            device = _PROCESSOR
        else:
            cards = [d for d in compute_devices() if d.kind == "gpu"]
            if not cards:
                raise ValueError("there is no graphics card with an OpenCL driver here. The newest driver from its maker has one")
            # one with 15 digits if possible, and the one with the most memory of its own
            device = max(cards, key=lambda d: (d.digits, d.memory))
    if not isinstance(device, ComputeDevice):
        raise TypeError('the device must be "cpu", "gpu" or one from compute_devices()')
    if device._card is None:
        if single:
            raise ValueError("single=True is only for graphics cards. The processor always has 15 digits")
    elif device.digits < 15 and not single:
        raise ValueError(f"{device.name} has only 7 digits. Say single=True if that is enough")
    return device, single


def use_device(device="cpu", single=False):
    """Choose what new arrays and fast matrices are worked out on: the processor or a graphics card.

    Parameters
    ----------
    device : str or ComputeDevice, optional
        "gpu" for a graphics card, "cpu" for the processor, as at the start, or one from `compute_devices`.
    single : bool, optional
        True calculates arrays with 7 digits instead of 15. Many cards are far faster that way, and some can't do 15 at all.

    Returns
    -------
    setting
        You can ignore it, or use it in a with statement, after which the old device comes back.

    Raises
    ------
    ValueError
        If there is no graphics card, or if it has only 7 digits and you didn't say that this is enough.

    See Also
    --------
    compute_devices : What there is.
    FloatArray : Long lists of numbers. They stay on the device where they were made.
    use_cores : How many cores of the processor to use.

    Notes
    -----
    It changes two things: where a new `FloatArray` is, and where products of large matrices with ``fast=True`` are worked out. Those always have 15 digits, so a card
    that can't do them leaves them to the processor.

    Everything with more than 15 digits stays on the processor, because graphics cards can't do that.

    Examples
    --------
    >>> with use_device("cpu") as setting:
    ...     print(FloatArray([1, 2, 3]).sum())
    6

    On a computer with a graphics card, this does the same there::

        use_device("gpu")
        FloatArray([1, 2, 3]).sum()
    """
    before = list(_chosen), floats.on_card[0]
    chosen = _device(device, bool(single))

    def change(to, product):
        _chosen[:] = to
        floats.on_card[0] = product
    card = chosen[0]._card
    change(chosen, (lambda a, b: _product(card, a, b)) if card and card.has_doubles else None)
    return _Setting(repr(chosen[0]), lambda: change(*before))


# ---------------------------------------------------------------------------
# Products of matrices on a card
# ---------------------------------------------------------------------------

_WORTH_IT = 128 ** 3                         # multiplications. Smaller products take longer to send than to work out
_AT_ONCE = 5 * 10 ** 8                       # in one program: Windows stops those that take more than 2 seconds


def _parts_of(a):
    """The real and the imaginary numbers of Floats as bytes, or None for no imaginary ones."""
    if not isinstance(a, PythonFloats):
        return a.to_bytes()
    rows = a.rows()
    imaginary = any(isinstance(v, complex) for r in rows for v in r)
    return (array("d", [v.real for r in rows for v in r]).tobytes(),
            array("d", [v.imag for r in rows for v in r]).tobytes() if imaginary else None)


def _floats_of(n, m, re, im):
    if Floats is not PythonFloats:
        return Floats.from_bytes(n, m, re, im)
    numbers = array("d", re)
    if im is not None:
        numbers = [complex(x, y) for x, y in zip(numbers, array("d", im))]
    return PythonFloats([numbers[i * m:(i + 1) * m] for i in range(n)])


def _tile(card):
    """(program, the side of its squares): the largest that the card can do."""
    for size in (16, 8, 4, 2, 1):
        source = product_program(size)
        if card.queue.largest_group(source) >= size * size:
            return source, size
    raise opencl.CardError("the graphics card can't multiply matrices")


def _product(card, a, b):
    """The matrix product of two Floats on this card, or None if the processor should do it."""
    (n, m), (_, k) = a.shape, b.shape
    if n * m * k < _WORTH_IT or 8 * max(n * m, m * k, n * k) > card.largest:
        return None
    try:
        source, size = _tile(card)
        left, right = ([card.buffer(len(part), part) if part is not None else None for part in _parts_of(x)] for x in (a, b))
        rows = max(size, _AT_ONCE // (m * k) // size * size)
        wide = -(-k // size) * size

        def result(pairs):
            out = card.buffer(8 * n * k, bytes(8 * n * k))
            for sign, x, y in pairs:
                for first in range(0, n, rows):
                    high = -(-min(rows, n - first) // size) * size
                    card.queue.run(source, [x, y, out, c_uint32(n), c_uint32(m), c_uint32(k), c_uint32(first), opencl.real(sign, False),
                                            8 * size * size, 8 * size * size], (high, wide), (size, size))
            return out.read()
        (are, aim), (bre, bim) = left, right
        re = result([(1, are, bre)] + ([(-1, aim, bim)] if aim and bim else []))
        mixed = ([(1, are, bim)] if bim else []) + ([(1, aim, bre)] if aim else [])
        return _floats_of(n, k, re, result(mixed) if mixed else None)
    except MemoryError:                      # the processor has more
        return None

