"""Random numbers that come out the same for the same seed: Random(seed).

They are the ones that Python's own random.Random gives for that seed. The C++ version of the generator is in cpp/python_random.cpp.
"""

from bisect import bisect
from hashlib import sha512
from itertools import accumulate
from os import urandom

from . import float_functions as floats

try:
    from .. import _native
    _native.Twister
except (ImportError, AttributeError):    # not built, or built from older code
    _native = None

__all__ = []


class PythonTwister:
    """The Mersenne Twister of M. Matsumoto and T. Nishimura (1998)."""

    def _start(self, key):
        key = [int.from_bytes(key[k:k + 4], "little") for k in range(0, len(key), 4)]
        s = [19650218]
        for i in range(1, 624):
            s.append(1812433253 * (s[-1] ^ s[-1] >> 30) + i & 0xffffffff)
        i, j = 1, 0
        for _ in range(max(624, len(key))):
            s[i] = (s[i] ^ (s[i - 1] ^ s[i - 1] >> 30) * 1664525) + key[j] + j & 0xffffffff
            i, j = i + 1, (j + 1) % len(key)
            if i == 624:
                s[0], i = s[623], 1
        for _ in range(623):
            s[i] = (s[i] ^ (s[i - 1] ^ s[i - 1] >> 30) * 1566083941) - i & 0xffffffff
            i += 1
            if i == 624:
                s[0], i = s[623], 1
        s[0] = 0x80000000
        self._numbers, self._ready, self._waiting = s, [], None

    def _state(self):
        return list(self._numbers), list(self._ready), self._waiting

    def _set_state(self, state):
        numbers, ready, self._waiting = state
        self._numbers, self._ready = list(numbers), list(ready)

    def _next(self):
        if not self._ready:
            s = self._numbers
            for k in range(624):
                y = s[k] & 0x80000000 | s[k - 623] & 0x7fffffff
                s[k] = s[k - 227] ^ y >> 1 ^ (0x9908b0df if y & 1 else 0)
            self._ready = s[::-1]
        y = self._ready.pop()
        y ^= y >> 11
        y ^= y << 7 & 0x9d2c5680
        y ^= y << 15 & 0xefc60000
        return y ^ y >> 18

    def random(self):
        """A float from 0 to 1, without 1."""
        return ((self._next() >> 5) * 67108864 + (self._next() >> 6)) / 9007199254740992

    def getrandbits(self, k):
        """A whole number with this many random bits."""
        if k < 0:
            raise ValueError("the number of bits must be 0 or more")
        out = done = 0
        while done < k:
            word = self._next()
            out |= (word >> max(0, 32 - (k - done))) << done
            done += 32
        return out

    def gauss(self, mu=0.0, sigma=1.0):
        """A normal number with this mean and standard deviation."""
        z, self._waiting = self._waiting, None
        if z is None:
            turn = self.random() * 6.283185307179586
            size = floats.sqrt(-2 * floats.log(1 - self.random()))
            z, self._waiting = floats.cos(turn) * size, floats.sin(turn) * size
        return mu + z * sigma

    def uniform(self, a, b):
        """A float between a and b."""
        return a + (b - a) * self.random()


class Random(_native.Twister if _native else PythonTwister):
    """A source of random numbers. The same seed gives the same numbers again.

    seed is an int or a text. Without one, the numbers are new every time.
    """

    def __init__(self, seed=None):
        if seed is None:
            key = urandom(2496)
        else:
            if isinstance(seed, str):
                text = seed.encode()
                seed = int.from_bytes(text + sha512(text).digest(), "big")
            seed = abs(int(seed))
            key = seed.to_bytes(max(1, (seed.bit_length() + 31) // 32) * 4, "little")
        self._start(key)

    def __reduce__(self):      # for pickle and copy
        return _again, (type(self), self._state())

    def _below(self, n):
        k = n.bit_length()
        r = self.getrandbits(k)
        while r >= n:
            r = self.getrandbits(k)
        return r

    def randrange(self, start, stop=None, step=1):
        """One of the numbers in range(start, stop, step)."""
        start, stop = (0, start) if stop is None else (start, stop)
        count = (stop - start + step - (1 if step > 0 else -1)) // step
        if count <= 0:
            raise ValueError("there is no number to choose from")
        return start + step * self._below(count)

    def randint(self, a, b):
        """A whole number from a to b, both included."""
        if b < a:
            raise ValueError("there is no number to choose from")
        return a + self._below(b - a + 1)

    def choice(self, things):
        """One of the things in a list."""
        if not len(things):
            raise IndexError("can't choose from an empty list")
        return things[self._below(len(things))]

    def choices(self, things, weights=None, *, cum_weights=None, k=1):
        """k things from a list, where the same one can come again. Those with more weight come more often."""
        n = len(things)
        if cum_weights is None:
            if weights is None:
                return [things[int(self.random() * n)] for _ in range(k)]
            cum_weights = list(accumulate(weights))
        if len(cum_weights) != n:
            raise ValueError("every thing needs one weight")
        total = cum_weights[-1] + 0.0
        if not total > 0 or not floats.isfinite(total):
            raise ValueError("the weights must add up to more than 0")
        return [things[bisect(cum_weights, self.random() * total, 0, n - 1)] for _ in range(k)]

    def shuffle(self, things):
        """Put a list into a random order."""
        for i in range(len(things) - 1, 0, -1):
            j = self._below(i + 1)
            things[i], things[j] = things[j], things[i]

    def sample(self, things, k):
        """k different places of a list, in random order."""
        n = len(things)
        if not 0 <= k <= n:
            raise ValueError("the sample is larger than the list, or its size is below 0")
        room = 21
        if k > 5:
            power = 1
            while power < 3 * k:
                power *= 4
            room += power
        if n <= room:
            pool, out = list(things), []
            for i in range(k):
                j = self._below(n - i)
                out.append(pool[j])
                pool[j] = pool[n - i - 1]
            return out
        taken, out = set(), []
        for _ in range(k):
            j = self._below(n)
            while j in taken:
                j = self._below(n)
            taken.add(j)
            out.append(things[j])
        return out

    def expovariate(self, lambd=1.0):
        """How long it takes until something happens that happens lambd times in each unit of time."""
        return -floats.log(1.0 - self.random()) / lambd

    def triangular(self, low=0.0, high=1.0, mode=None):
        """A float between low and high, most often close to the mode, which is the middle if it isn't given."""
        u = self.random()
        try:
            c = 0.5 if mode is None else (mode - low) / (high - low)
        except ZeroDivisionError:
            return low
        if u > c:
            u, c, low, high = 1.0 - u, 1.0 - c, high, low
        return low + (high - low) * floats.sqrt(u * c)

    def gammavariate(self, alpha, beta):
        """A number with the gamma distribution, whose mean is alpha*beta."""
        if alpha <= 0 or beta <= 0:
            raise ValueError("alpha and beta must be above 0")
        if alpha > 1:                          # R. C. H. Cheng (1977)
            size = floats.sqrt(2.0 * alpha - 1.0)
            b, c = alpha - 1.3862943611198906, alpha + size
            while True:
                u = self.random()
                if not 1e-7 < u < 0.9999999:
                    continue
                v = floats.log(u / (1.0 - u)) / size
                x = alpha * floats.exp(v)
                z, r = u * u * (1.0 - self.random()), b + c * v - x
                if r + 2.504077396776274 - 4.5 * z >= 0.0 or r >= floats.log(z):
                    return x * beta
        if alpha == 1:
            return -floats.log(1.0 - self.random()) * beta
        while True:                            # J. H. Ahrens and U. Dieter (1974)
            b = (floats.e + alpha) / floats.e
            p = b * self.random()
            x = p ** (1.0 / alpha) if p <= 1.0 else -floats.log((b - p) / alpha)
            u = self.random()
            if u <= (x ** (alpha - 1.0) if p > 1.0 else floats.exp(-x)):
                return x * beta


def _again(cls, state):
    new = cls(0)
    new._set_state(state)
    return new
