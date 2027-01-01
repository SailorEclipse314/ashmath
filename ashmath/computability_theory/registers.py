"""Register machines, which only count up and down, and Conway's language of fractions."""

import re

from ..automata_theory.words import _count
from ..core.fraction import Fraction
from .numbering import cantor_pair, cantor_unpair, decode_list, encode_list

__all__ = ["RegisterMachine", "fractran"]


class RegisterRun:
    """How far a register machine got."""

    __slots__ = {"halted": "Did it stop by itself?", "steps": "How many steps it took.", "registers": "What is in each "
                 "register at the end, as a dict."}

    def __init__(self, halted, steps, registers):
        self.halted, self.steps, self.registers = halted, steps, registers

    def __getitem__(self, name):
        return self.registers[name]

    def __repr__(self):
        return f"<{'halted' if self.halted else 'still running'} after {self.steps} steps: " \
               f"{', '.join(f'{k} = {v}' for k, v in self.registers.items())}>"


class RegisterMachine:
    """A machine with a few registers that hold whole numbers, and a program that adds 1 or takes 1 away.

    Parameters
    ----------
    program : str
        One step in each line: ``inc a`` adds 1 to a, ``dec a else done`` takes 1 away, or goes to the line done if a is 0,
        ``goto loop`` goes to that line, and ``halt`` stops. ``loop:`` in front of a step gives the line its name. After a # comes a
        remark.

    Raises
    ------
    ValueError
        If a line can't be read, or a name is missing.

    See Also
    --------
    TuringMachine : A machine with a tape, which can compute the same.
    fractran : An even smaller language.
    encode_list : How a program becomes a number.

    Notes
    -----
    It also stops after the last line. All registers are 0 at the start, unless you say otherwise. Minsky showed that such machines
    can compute everything that a Turing machine can.

    number() gives a program a number, and RegisterMachine.from_number(n) makes a program from any number. So there are
    only as many programs as whole numbers, but there are more functions than that.

    Examples
    --------
    >>> multiply = RegisterMachine('''
    ...     outer: dec a else end
    ...     inner: dec b else back      # add b to c, and keep a copy in d
    ...            inc c
    ...            inc d
    ...            goto inner
    ...     back:  dec d else outer     # put the copy back
    ...            inc b
    ...            goto back
    ...     end:   halt''')
    >>> multiply.run(a=6, b=7)["c"]
    42
    >>> RegisterMachine("again: goto again").run(steps=100).halted
    False
    """

    __slots__ = {"program": "The steps as tuples: (\"inc\", a), (\"dec\", a, line), (\"goto\", line) or (\"halt\",). Lines count "
                 "from 0.", "registers": "The names of all registers, as a tuple."}

    def __init__(self, program):
        steps, names = [], {}
        for line in program.splitlines():
            line = line.partition("#")[0].strip()
            while True:
                found = re.match(r"(\w+)\s*:\s*", line)
                if not found:
                    break
                if found.group(1) in names:
                    raise ValueError(f"two lines have the name {found.group(1)}")
                names[found.group(1)], line = len(steps), line[found.end():]
            if line:
                steps.append(line)
        self.program = []
        for line in steps:
            found = re.fullmatch(r"(inc)\s+(\w+)|(dec)\s+(\w+)\s+else\s+(\w+)|(goto)\s+(\w+)|(halt)", line)
            if not found:
                raise ValueError(f"{line!r} isn't inc a, dec a else b, goto b or halt")
            what, *more = [part for part in found.groups() if part]
            if what in ("dec", "goto"):
                if more[-1] not in names:
                    raise ValueError(f"no line has the name {more[-1]}")
                more[-1] = names[more[-1]]
            self.program.append((what, *more))
        self.program = tuple(self.program)
        self.registers = tuple(dict.fromkeys(step[1] for step in self.program if step[0] in ("inc", "dec")))

    def run(self, steps=1_000_000, **registers):
        """Run it, with what is in the registers at the start, for at most so many steps: run(a=2, b=3). The result has halted, steps
        and registers, and result["a"] is what is in a."""
        _count(steps, "steps")
        now = dict.fromkeys(self.registers, 0)
        for name, value in registers.items():
            now[name] = _count(value, name)
        line, done, program, end = 0, 0, self.program, len(self.program)
        while done < steps and line < end:
            step = program[line]
            what = step[0]
            if what == "halt":
                break
            done += 1
            line += 1
            if what == "inc":
                now[step[1]] += 1
            elif what == "goto":
                line = step[1]
            elif now[step[1]]:
                now[step[1]] -= 1
            else:
                line = step[2]
        return RegisterRun(line >= end or program[line][0] == "halt", done, now)

    def number(self):
        """The number of the program. The names of registers and lines don't matter, only their order."""
        place = {name: k for k, name in enumerate(self.registers)}
        codes = []
        for what, *more in self.program:
            codes.append(0 if what == "halt" else 1 + 3 * place[more[0]] if what == "inc" else 2 + 3 * more[0] if what == "goto"
                         else 3 + 3 * cantor_pair(place[more[0]], more[1]))
        return encode_list(codes)

    @classmethod
    def from_number(cls, n):
        """The program with this number. Its registers are r0, r1, and so on. A line that doesn't exist is the end."""
        new, steps = object.__new__(cls), []
        for code in decode_list(n):
            kind, rest = (code - 1) % 3, (code - 1) // 3
            if not code:
                steps.append(("halt",))
            elif kind == 0:
                steps.append(("inc", f"r{rest}"))
            elif kind == 1:
                steps.append(("goto", rest))
            else:
                k, line = cantor_unpair(rest)
                steps.append(("dec", f"r{k}", line))
        new.program = tuple(steps)
        used = {step[1] for step in steps if step[0] in ("inc", "dec")}
        new.registers = tuple(sorted(used, key=lambda name: int(name[1:])))
        return new

    def __str__(self):
        lines = {step[-1] for step in self.program if step[0] in ("dec", "goto")}
        found = []
        for k, step in enumerate(self.program + (("halt",),) * bool(lines and max(lines) >= len(self.program))):
            what = step[0]
            text = what if what == "halt" else f"{what} {step[1]}" if what == "inc" else \
                f"goto L{min(step[1], len(self.program))}" if what == "goto" else f"dec {step[1]} else L{min(step[2], len(self.program))}"
            name = f"L{k}: " if k in lines or k == len(self.program) else ""
            found.append(name + text)
        return "\n".join(found)

    def __repr__(self):
        return f"<register machine with {len(self.program)} steps and the registers {', '.join(self.registers) or 'none'}>"


def fractran(fractions, n, steps=20):
    """Run a program in Conway's language FRACTRAN, where a program is a list of fractions.

    Parameters
    ----------
    fractions : list, or str
        The program, such as ["3/2"] or "17/91 78/85".
    n : int
        The number to start with, 1 or more.
    steps : int, optional
        How many steps to do at most.

    Returns
    -------
    list of int
        n and the number after each step. If there are fewer than steps + 1, the program halted.

    Raises
    ------
    ValueError
        If a fraction isn't above 0, or n is below 1.

    See Also
    --------
    RegisterMachine : The registers are the exponents of 2, 3, 5, ... here.

    Notes
    -----
    In each step, n is multiplied by the first fraction for which the result is a whole number. If there is none, it halts. This can
    compute everything that a Turing machine can.

    Examples
    --------
    >>> fractran(["3/2"], 2**3 * 3**4)[-1] == 3**7                # it adds the exponents
    True
    >>> primes = "17/91 78/85 19/51 23/38 29/33 77/29 95/23 77/19 1/17 11/13 13/11 15/2 1/7 55/1"
    >>> [n.bit_length() - 1 for n in fractran(primes, 2, 3000)[1:] if n & (n - 1) == 0]      # powers of 2
    [2, 3, 5, 7, 11]
    """
    program = [Fraction(str(f)) for f in (fractions.replace(",", " ").split() if isinstance(fractions, str) else fractions)]
    if any(f <= 0 for f in program):
        raise ValueError("the fractions must be above 0")
    program = [(f.numerator, f.denominator) for f in program]
    found = [_count(n, "n", 1)]
    for _ in range(_count(steps, "steps")):
        for p, q in program:
            if not n % q:
                n = n // q * p
                break
        else:
            break
        found.append(n)
    return found
