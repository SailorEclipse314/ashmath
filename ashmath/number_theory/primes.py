"""Prime numbers: sieve, testing, factoring and counting."""

from ..core.integers import _gcd, _isqrt
from ..core.arithmetic import _to_int
from ..core.num import Num
from ..core.precision import _whole_number

try:
    from .. import _native
    _native.count_primes
except (ImportError, AttributeError):    # not built, or built from older code
    _native = None

__all__ = ["sieve", "isprime", "factorint", "primepi", "nextprime", "prevprime", "nthprime"]


def sieve(limit):
    """All the primes up to and including limit, by the sieve of Eratosthenes.

        sieve(30)     # [2, 3, 5, 7, 11, 13, 17, 19, 23, 29]
    """
    limit = int(Num(limit).real) if not isinstance(limit, int) else limit
    if limit < 2:
        return []
    if _native and limit < 2 ** 64:
        return _native.sieve(limit)
    is_prime = bytearray([1]) * (limit + 1)
    is_prime[0] = is_prime[1] = 0
    p = 2
    while p * p <= limit:
        if is_prime[p]:
            # cross out p*p, p*p + p, ... (everything smaller was done already)
            is_prime[p * p::p] = bytearray(len(range(p * p, limit + 1, p)))
        p += 1
    return [i for i in range(limit + 1) if is_prime[i]]


_SMALL_PRIMES = sieve(1000)


def _strong_probable_prime(n, a):
    """Miller-Rabin test of n to base a."""
    d, s = n - 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    x = pow(a, d, n)
    if x == 1 or x == n - 1:
        return True
    for _ in range(s - 1):
        x = x * x % n
        if x == n - 1:
            return True
    return False


def _jacobi(a, n):
    a %= n
    result = 1
    while a:
        while a % 2 == 0:
            a //= 2
            if n % 8 in (3, 5):
                result = -result
        a, n = n, a
        if a % 4 == 3 and n % 4 == 3:
            result = -result
        a %= n
    return result if n == 1 else 0


def _strong_lucas(n):
    """The strong Lucas probable prime test (Selfridge's parameters)."""
    if _isqrt(n) ** 2 == n:
        return False
    D = 5
    while True:
        j = _jacobi(D, n)
        if j == -1:
            break
        if j == 0 and abs(D) != n:
            return False
        D = -D - 2 if D > 0 else -D + 2
    P, Q = 1, (1 - D) // 4
    d, s = n + 1, 0
    while d % 2 == 0:
        d //= 2
        s += 1
    # U_d, V_d by binary expansion of d
    def half(x):                       # x / 2 mod n
        x %= n
        return x // 2 if x % 2 == 0 else (x + n) // 2
    U, V, Qk = 0, 2, 1
    for bit in bin(d)[2:]:
        U, V = U * V % n, (V * V - 2 * Qk) % n
        Qk = Qk * Qk % n
        if bit == "1":
            U, V = half(P * U + V), half(D * U + P * V)
            Qk = Qk * Q % n
    if U == 0 or V == 0:
        return True
    for _ in range(s - 1):
        V = (V * V - 2 * Qk) % n
        Qk = Qk * Qk % n
        if V == 0:
            return True
    return False


def isprime(n):
    """Is n a prime number?

    Exact for n below 3.3 * 10**24 (Miller-Rabin with the first 13 prime
    bases); above that it uses the Baillie-PSW test, like sympy, which
    has no known counterexample.
    """
    if isinstance(n, Num):
        if not (n.is_real() and n.is_integer()):
            return False
        n = int(n)
    elif isinstance(n, float):
        if n != int(n):
            return False
        n = int(n)
    if not isinstance(n, int) or isinstance(n, bool):
        raise TypeError("isprime needs a number")
    if n < 2:
        return False
    if _native and n < 3317044064679887385961981:
        return _native.is_prime(n)
    for p in _SMALL_PRIMES:
        if n % p == 0:
            return n == p
    if n < 1000 * 1000:
        return True
    if n < 3317044064679887385961981:
        return all(_strong_probable_prime(n, a) for a in _SMALL_PRIMES[:13])
    return _strong_probable_prime(n, 2) and _strong_lucas(n)


def _pollard_brent(n):
    """A nontrivial factor of the composite n (Pollard's rho, Brent's version)."""
    if n % 2 == 0:
        return 2
    if _native and n < 10 ** 77:
        return _native.find_factor(n)
    for c in range(1, 200):
        y, m, g, r, q = 2, 128, 1, 1, 1
        x = ys = 2
        while g == 1:
            x = y
            for _ in range(r):
                y = (y * y + c) % n
            k = 0
            while k < r and g == 1:
                ys = y
                for _ in range(min(m, r - k)):
                    y = (y * y + c) % n
                    q = q * abs(x - y) % n
                g = _gcd(q, n)
                k += m
            r *= 2
        if g == n:                         # went too far: step back one at a time
            g = 1
            while g == 1:
                ys = (ys * ys + c) % n
                g = _gcd(abs(x - ys), n)
        if g != n:
            return g
    raise ArithmeticError(f"couldn't factor {n}")


def factorint(n):
    """The prime factorization of n as a dictionary {prime: power}, like sympy.

        factorint(360)    # {2: 3, 3: 2, 5: 1}
        factorint(-12)    # {-1: 1, 2: 2, 3: 1}
        factorint(1)      # {}
    """
    n = _whole_number(n, "factorint")
    if n == 0:
        return {0: 1}
    out = {}
    if n < 0:
        out[-1] = 1
        n = -n
    for p in _SMALL_PRIMES:
        if p * p > n:
            break
        while n % p == 0:
            out[p] = out.get(p, 0) + 1
            n //= p
    pending = [n] if n > 1 else []
    while pending:
        m = pending.pop()
        if isprime(m):
            out[m] = out.get(m, 0) + 1
            continue
        root = _isqrt(m)
        if root * root == m:               # a perfect square: split it evenly
            pending += [root, root]
            continue
        d = _pollard_brent(m)
        pending += [d, m // d]
    return dict(sorted(out.items()))


def primepi(x):
    """The prime-counting function: how many primes are <= x.

        primepi(100)       # 25
        primepi(10**9)     # 50847534
        primepi(10**12)    # 37607912018
    """
    x = Num(x) if not isinstance(x, int) else x
    if isinstance(x, Num):
        if not x.is_real():
            raise ValueError("primepi needs a real number")
        x = _to_int(x._re) if x >= 0 else -1
    n = x
    if n < 2:
        return 0
    if _native and n < 2 ** 62:
        return _native.count_primes(n)
    if n <= 100000:
        return len(sieve(n))
    # Lucy_Hedgehog's method: S(v) = number of primes <= v, for every v of
    # the form n // k, worked out by removing multiples of each prime in turn.
    r = _isqrt(n)
    small = [i - 1 for i in range(r + 1)]             # S(v) for v <= r
    large = [0] + [n // k - 1 for k in range(1, r + 1)]   # S(n // k)
    for p in range(2, r + 1):
        if small[p] == small[p - 1]:
            continue                                   # p isn't prime
        count = small[p - 1]
        p2 = p * p
        limit = min(r, n // p2)
        for k in range(1, limit + 1):
            kp = k * p
            v = large[kp] if kp <= r else small[n // kp]
            large[k] -= v - count
        for v in range(r, p2 - 1, -1):
            small[v] -= small[v // p] - count
    return large[1]


def nextprime(n):
    """The smallest prime bigger than n."""
    n = n if isinstance(n, int) else _to_int(Num(n).real._re) - (1 if Num(n).real < 0 else 0)
    if n < 2:
        return 2
    m = n + 1
    while not isprime(m):
        m += 1
    return m


def prevprime(n):
    """The largest prime smaller than n."""
    n = _whole_number(n, "prevprime")
    if n <= 2:
        raise ValueError("there's no prime smaller than 2")
    m = n - 1
    while not isprime(m):
        m -= 1
    return m


def nthprime(n):
    """The n-th prime: nthprime(1) is 2 and nthprime(10**6) is 15485863."""
    n = _whole_number(n, "nthprime")
    if n < 1:
        raise ValueError("nthprime needs n >= 1")
    # The n-th prime is below n (ln n + ln ln n) from n = 6 on
    if n <= 10 ** 5:
        log = float(Num(n + 5).ln())
        return sieve(int(n * (log + float(Num(log).ln()))) + 10)[n - 1]
    # li(x) is close to primepi(x), so solve li(x) = n by Newton's method. Then
    # count, and step to the right one.
    from ..special.exponential_integrals import li
    old = Num.precision
    Num.precision = len(str(n)) + 15
    try:
        log = Num(n).ln()
        x = n * (log + log.ln() - 1)
        while True:
            step = (li(x) - n) * x.ln()
            x -= step
            if abs(step) < 1:
                break
        x = int(x)
        gap = n - primepi(x)
        while abs(gap) > 1000:                  # still far: about ln(x) for each prime
            x += int(gap * Num(x).ln())
            gap = n - primepi(x)
    finally:
        Num.precision = old
    if gap <= 0:                                # there are n - gap primes up to x
        x += 1
        for _ in range(1 - gap):
            x = prevprime(x)
        return x
    for _ in range(gap):
        x = nextprime(x)
    return x
