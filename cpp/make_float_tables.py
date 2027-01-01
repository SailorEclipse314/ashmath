"""Writes cpp/float_tables.hpp, the numbers behind cpp/float_math.hpp: python cpp/make_float_tables.py

Every number comes from ashmath's own functions with 60 digits. A pair is a float and what is left over.
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from ashmath import Num, atan, cos, erfc, exp, factorial, ln, pi, sin, sqrt, zeta

Num.precision = 60


def pair(x):
    x = Num(x)
    high = float(x)
    exact = Num(high.as_integer_ratio()[0]) / high.as_integer_ratio()[1]
    return f"{{{high.hex()}, {float(x - exact).hex()}}}"


def chebyshev(f, n):
    """The numbers c with f(t) = c0/2 + c1*T1(t) + ... for -1 <= t <= 1."""
    turns = [pi() * (2 * k + 1) / (2 * n) for k in range(n)]
    values = [f(cos(a)) for a in turns]
    return [2 * sum((v * cos(j * a) for v, a in zip(values, turns)), Num(0)) / n for j in range(n)]


out = ["// Made by make_float_tables.py. Please don't change it by hand.", "#pragma once", "",
       "namespace ash {", "namespace flt {", "",
       "struct Two {   // hi + lo, where lo is too small to change hi", "    double hi, lo;", "};", ""]


def table(name, values, what="Two", show=pair, note=""):
    if note:
        out.append(f"// {note}")
    out.append(f"inline constexpr {what} {name}[] = {{")
    values = [show(v) for v in values]
    width = 2 if what == "Two" else 4
    out.extend("    " + ", ".join(values[k:k + width]) + "," for k in range(0, len(values), width))
    out.extend(["};", ""])


def single(x):
    return float(x).hex()


table("EXPS", [exp(ln(Num(2)) * k / 64) for k in range(64)], note="2**(k/64)")
table("LOGS", [ln(Num(k) / 128) for k in range(89, 183)], note="ln(k/128), from k = 89")
table("SINES", [sin(Num(k) / 32) for k in range(27)], note="sin(k/32)")
table("COSINES", [cos(Num(k) / 32) for k in range(27)], note="cos(k/32)")
table("ATANS", [atan(Num(k) / 32) for k in range(33)], note="atan(k/32)")
table("ERF", [2 / sqrt(pi()) * (-1) ** k / factorial(k) / (2 * k + 1) for k in range(20)], "double", single, "erf(x)/x in powers of x**2")
table("ERFC", chebyshev(lambda t: erfc(4 * (1 + t) / (1 - t)) * exp((4 * (1 + t) / (1 - t)) ** 2) * (1 + 8 * (1 + t) / (1 - t)), 60)[:34],
      "double", single, "exp(x**2)*erfc(x)*(1 + 2*x) in Chebyshev polynomials of (x - 4)/(x + 4)")
euler = Num("0.57721566490153286060651209008240243104215933593992359880577")
table("LOG_GAMMA", [1 - euler] + [(-1) ** k * (zeta(k) - 1) / k for k in range(2, 31)], "double", single,
      "ln(gamma(2 + x)) in powers of x, from x**1")
two_over_pi = int(2 / (lambda: (setattr(Num, "precision", 420), pi())[1])() * Num(2) ** 1216)
out.append("// The first 1216 binary digits of 2/pi")
out.append("inline constexpr unsigned long long TWO_OVER_PI[] = {")
words = [f"0x{two_over_pi >> (1216 - 64 * (k + 1)) & (2 ** 64 - 1):016x}ull" for k in range(19)]
out.extend("    " + ", ".join(words[k:k + 4]) + "," for k in range(0, 19, 4))
out.extend(["};", "", "}  // namespace flt", "}  // namespace ash", ""])
with open(os.path.join(HERE, "float_tables.hpp"), "w", encoding="utf-8") as file:
    file.write("\n".join(out))
