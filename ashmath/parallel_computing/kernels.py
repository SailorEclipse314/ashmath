"""The programs that run on a graphics card, in OpenCL's own language, which is a kind of C.

"real" in them is double, or float for single=True. A formula becomes a program line by line. The
text only has names made here and numbers, never text from outside."""

__all__ = []

MOST_NUMBERS = 32             # constants that are inputs of a program. More of them are written into its text

_HEAD = """#pragma OPENCL EXTENSION cl_khr_fp64 : enable
#pragma OPENCL FP_CONTRACT OFF
typedef double real;
"""
_HEAD_SINGLE = """#pragma OPENCL FP_CONTRACT OFF
typedef float real;
"""

# What each step of a formula does with a and b. The same as FloatFormula::some in cpp/plot.cpp.
_STEPS = {
    "neg": "-{a}", "add": "{a} + {b}", "sub": "{a} - {b}", "mul": "{a}*{b}", "div": "{a}/{b}",
    "power": "isnan({a}) || isnan({b}) ? NONE : pow({a}, {b})", "real": "{a}", "conjugate": "{a}",
    "imag": "isnan({a}) ? NONE : ZERO", "abs": "fabs({a})", "arg": "isnan({a}) ? NONE : {a} < 0 ? acos(-ONE) : ZERO",
    "atan2": "atan2({a} + ZERO, {b} + ZERO)", "gamma": "tgamma({a})", "loggamma": "{a} > 0 ? lgamma({a}) : NONE",
    "erf": "erf({a})", "erfc": "erfc({a})", "floor": "floor({a})", "ceil": "ceil({a})", "sign": "isnan({a}) ? NONE : sign({a})",
    "ln": "log({a})", "sec": "1/cos({a})", "csc": "1/sin({a})", "cot": "1/tan({a})",
    **{name: name + "({a})" for name in ("sqrt", "exp", "sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh",
                                         "asinh", "acosh", "atanh")}}


class NotOnCards(ValueError):
    """A formula needs something that OpenCL doesn't have."""


def head(single):
    return (_HEAD_SINGLE if single else _HEAD) + "#define NONE ((real)NAN)\n#define ZERO ((real)0)\n#define ONE ((real)1)\n"


def _whole_power(x, n):
    """x**n for a whole number from -64 to 64."""
    if n < 0:
        return f"1/({_whole_power(x, -n)})"
    if n == 0:
        return f"(isnan({x}) ? NONE : ONE)"
    return "*".join([x] * n) if n <= 4 else f"pown({x}, {n})"


def formula_program(steps, end, inputs, single):
    """(text, constants that it takes after the arrays) for a formula from ashmath/plotting/drawing.py."""
    constants = [k for k, (kind, *_) in enumerate(steps) if kind == "c"]
    given = constants if len(constants) <= MOST_NUMBERS else []
    lines = []
    for k, (kind, a, b, extra) in enumerate(steps):
        if kind == "var":
            text = f"x{a}[i]"
        elif kind == "c":
            if k in given:
                continue                       # an input with the same name
            text = f"(real){extra.real!r}{'f' if single else ''}"
        elif kind == "root":
            text = f"t{a} < 0 ? NONE : pow(t{a}, ONE/{int(extra)})"
        elif kind == "power" and steps[b][0] == "c" and steps[b][3].real == int(steps[b][3].real) and abs(steps[b][3].real) <= 64:
            text = _whole_power(f"t{a}", int(steps[b][3].real))
        elif kind in _STEPS:
            text = _STEPS[kind].format(a=f"t{a}", b=f"t{b}")
        else:
            raise NotOnCards(f"a graphics card can't work out {kind.split('_')[0]}(x)")
        lines.append(f"    const real t{k} = {text};\n")
    takes = [f"global const real* x{j}" for j in range(inputs)] + ["global real* out"] + [f"const real t{k}" for k in given]
    return (f"{head(single)}kernel void run({', '.join(takes)}) {{\n    const size_t i = get_global_id(0);\n{''.join(lines)}"
            f"    out[i] = isfinite(t{end}) ? t{end} : NONE;\n}}\n", [steps[k][3].real for k in given])


# Each place adds up every get_global_size-th number, and keeps what is lost in rounding.
_SUM = """kernel void run(global const real* a, %sglobal real* out, const ulong n) {
    const size_t id = get_global_id(0), step = get_global_size(0);
    real total = 0, lost = 0;
    for (ulong i = id; i < n; i += step) {
        const real x = %s, next = total + x;
        lost += fabs(total) >= fabs(x) ? (total - next) + x : (x - next) + total;
        total = next;
    }
    out[2*id] = total;
    out[2*id + 1] = lost;
}
"""

_ENDS = """kernel void run(global const real* a, global real* out, const ulong n) {
    const size_t id = get_global_id(0), step = get_global_size(0);
    real least = a[id], most = a[id];
    for (ulong i = id; i < n; i += step) {
        const real x = a[i];
        if (x < least || isnan(x)) least = x;
        if (x > most || isnan(x)) most = x;
    }
    out[2*id] = least;
    out[2*id + 1] = most;
}
"""

# The same random numbers as mixed() in cpp/python_arrays.cpp gives.
_RANDOM = """kernel void run(global real* out, const ulong start) {
    const size_t i = get_global_id(0);
    ulong z = start + ((ulong)i + 1)*0x9E3779B97F4A7C15UL;
    z = (z ^ (z >> 30))*0xBF58476D1CE4E5B9UL;
    z = (z ^ (z >> 27))*0x94D049BB133111EBUL;
    z ^= z >> 31;
    out[i] = %s;
}
"""

_PLACES = "kernel void run(global real* out) { out[get_global_id(0)] = (real)get_global_id(0); }\n"

# A product of matrices. Each group works out a square of T x T numbers, and first copies the squares
# that it needs to its own memory, which is far faster. sign is 1 or -1, and the result is added to c.
_PRODUCT = """#define T %d
kernel void run(global const real* a, global const real* b, global real* c, const uint rows, const uint inner, const uint columns,
                const uint first, const real sign, local real* left, local real* right) {
    const uint i = get_global_id(0) + first, j = get_global_id(1), y = get_local_id(0), x = get_local_id(1);
    real sum = 0;
    for (uint start = 0; start < inner; start += T) {
        left[y*T + x] = i < rows && start + x < inner ? a[(ulong)i*inner + start + x] : ZERO;
        right[y*T + x] = start + y < inner && j < columns ? b[(ulong)(start + y)*columns + j] : ZERO;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (uint k = 0; k < T; k++) sum += left[y*T + k]*right[k*T + x];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (i < rows && j < columns) c[(ulong)i*columns + j] += sign*sum;
}
"""


def sum_program(single):
    return head(single) + _SUM % ("", "a[i]")


def dot_program(single):
    return head(single) + _SUM % ("global const real* b, ", "a[i]*b[i]")


def ends_program(single):
    return head(single) + _ENDS


def random_program(single):
    return head(single) + _RANDOM % ("((real)(z >> 41) + 0.5f)*0x1p-23f" if single else "((real)(z >> 12) + 0.5)*0x1p-52")


def places_program(single):
    return head(single) + _PLACES


def product_program(size):
    return head(False) + _PRODUCT % size
