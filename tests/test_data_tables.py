"""Checks tables against plain Python lists, and files that are written and read back: python tests/test_data_tables.py"""

import json
import os
import random
import sys
import tempfile

from checks import close, method_examples, raises, run
from ashmath import *


def test_examples():
    method_examples(Table, Column, TableGroups)


def test_columns():
    x = Column([3, 1, None, 2], "m", "x")
    assert len(x) == 4 and x.count == 3 and x.unit == "m" and x.kind == "number" and x.name == "x"
    assert x[0] == Quantity("3 m") and x[2] is None and x[-1] == Quantity("200 cm") and x[:2].numbers == [3, 1]
    assert (x + x).numbers == [6, 2, None, 4] and (x*x).unit == "m^2" and (x/x).numbers == [1, 1, None, 1] and (x/x).unit == ""
    assert (x + Quantity("50 cm")).numbers == [Num("3.5"), Num("1.5"), None, Num("2.5")]
    assert (Quantity("50 cm") + x).numbers == [350, 150, None, 250] and (6/x).numbers == [2, 6, None, 3] and (6/x).unit == "1/m"
    assert (x**2).numbers == [9, 1, None, 4] and (-x).numbers == [-3, -1, None, -2] and abs(-x).numbers == x.numbers
    assert (Quantity("1 m")*x)[0] == Quantity("3 m^2") and (x*[1, 2, 3, 4]).numbers == [3, 2, None, 8]
    assert list(x > Quantity("150 cm")) == [True, False, False, True] and list(~(x > Quantity("1 m")) | (x == Quantity("3 m"))) == [True, True, True, False]
    assert list(x.is_missing()) == [False, False, True, False]
    assert x.sum() == Quantity("6 m") and x.mean() == Quantity("2 m") and x.median() == Quantity("2 m") and x.min() == Quantity("1 m") and x.max() == Quantity("3 m")
    assert x.variance() == Quantity("1 m^2") and x.standard_deviation() == Quantity("1 m")
    close(x.standard_error().value, 1/sqrt(3))
    assert x.fill_missing(Quantity("10 cm")).numbers == [3, 1, Num("0.1"), 2]
    assert Column([Quantity("1 m"), Quantity("50 cm")]).numbers == [1, Num("0.5")]
    assert Column([1, float("nan"), True]).kind == "mixed" and Column([float("nan")]).kind == "empty" and Column(["a", None]).kind == "text"
    assert Column([2, 1, 2]).unique().numbers == [2, 1] and Column([2, 1, 2]).counts() == {2: 2, 1: 1}
    t = Column([20, 30], "degC")
    assert t.to("K").numbers == [Num("293.15"), Num("303.15")] and t.mean() == Quantity("25 degC") and (t - Quantity("20 degC")).unit == "K"
    # with uncertainties, that stay correlated
    m = Column(["1.0", Measurement("2.0 +- 0.3"), Measurement("4.0 +- 0.4")][1:], "V")
    assert m.kind == "measurement" and m.mean().unit == "V" and m[0].unit == "V"
    close(m.mean().uncertainty, "0.25")
    assert (m - m).uncertainties == [0, 0] and (m + 0*m).numbers == [2, 4]
    raises(ValueError, Column, [Quantity("1 m"), Quantity("1 s")])
    raises(ValueError, Column, ["a"], "m")
    raises(TypeError, bool, x)
    raises(ValueError, lambda: x + [1, 2])
    raises(TypeError, Column(["a"]).mean)
    raises(ValueError, Column([]).mean)
    raises(ValueError, x.to, "s")
    raises(TypeError, lambda: x & x)


def test_tables():
    t = Table({"a": [3, 1, 2], "b [m]": [1, None, 2], "c": ["x", "y", "x"]})
    assert t.columns == ["a", "b", "c"] and t.units == {"b": "m"} and len(t) == 3 and "a" in t
    assert t[0]["b"] == Quantity("1 m") and t[0].c == "x" and dict(t[-1])["a"] == 2 and [r.a for r in t] == [3, 1, 2]
    assert t == Table([{"a": 3, "b": Quantity("1 m"), "c": "x"}, {"a": 1, "c": "y"}, {"a": 2, "b": Quantity("200 cm"), "c": "x"}])
    assert t == Table({"a": [3, 1, 2], "b": [1, None, 2], "c": ["x", "y", "x"]}, units={"b": "m"}) and t != t.sort("a")
    assert t["c", "a"].columns == ["c", "a"] and t[["a"]].columns == ["a"] and t[1:]["a"].numbers == [1, 2]
    assert t.filter(lambda a: a > 1)["a"].numbers == t.filter(lambda row: row["a"] > 1)["a"].numbers == t[t["a"] > 1]["a"].numbers == [3, 2]
    assert t.filter(lambda a, c: a > 1 and c == "x" and a < 3)["a"].numbers == [2]
    assert t.sort("a")["a"].numbers == [1, 2, 3] and t.sort("b", descending=True)["a"].numbers == [2, 3, 1] and t.sort("c", "a")["a"].numbers == [2, 3, 1]
    assert len(t.drop_missing()) == 2 and len(t.unique("c")) == 2 and t.without("a", "c").columns == ["b"]
    assert t.with_column("d", 5)["d"].numbers == [5]*3 and t.with_column("a", t["a"]*2)["a"].numbers == [6, 2, 4] and t.columns == ["a", "b", "c"]
    assert t.with_column("d", "z")["d"][0] == "z" and t.fill_missing({"b": 0})["b"].numbers == [1, 0, 2]
    assert t.to_units({"b": "cm", "a": "kg"}).units == {"a": "kg", "b": "cm"}
    assert Table({"size [large]": [1]}).columns == ["size [large]"] and len(Table()) == 0 and repr(Table()) == "<empty table>"
    s = t.stack(Table({"b [cm]": [50], "e": [1]}))
    assert s["b"].numbers == [1, None, 2, Num("0.5")] and s["a"].numbers == [3, 1, 2, None] and s["e"].numbers == [None]*3 + [1]
    assert "<th" in t._repr_html_() and "&lt;b&gt;" in Table({"x": ["<b>"]})._repr_html_() and "... and 2 more rows" in Table({"x": range(12)}).to_text()
    raises(ValueError, Table, {"a": [1], "b": [1, 2]})
    raises(ValueError, Table, {"a": [1]}, {"b": "m"})
    raises(TypeError, Table, {"a": 5})
    raises(KeyError, lambda: t["z"])
    raises(KeyError, t.filter, lambda a, z: a > z)
    raises(AttributeError, lambda: t[0].z)
    raises(IndexError, lambda: t[3])
    raises(ValueError, t.with_column, "d", [1])
    raises(ValueError, t.rename, {"a": "c"})
    raises(TypeError, Table({"x": [1, "a"]}).sort, "x")


def test_groups_and_joins():
    chance = random.Random(4)
    rows = [{"g": chance.choice("abc"), "h": chance.randint(0, 2), "x": chance.randint(-50, 50)} for _ in range(300)]
    t = Table(rows)
    found = t.group("g", "h").summary(n="count", total=("x", "sum"), top=("x", "max"), span=("x", lambda c: c.max() - c.min()), low=lambda part: part["x"].min(), last=("x", "last"))
    for row in found:
        xs = [r["x"] for r in rows if (r["g"], r["h"]) == (row["g"], row["h"])]
        assert (row["n"], row["total"], row["top"], row["span"], row["low"], row["last"]) == (len(xs), sum(xs), max(xs), max(xs) - min(xs), min(xs), xs[-1])
    assert found["n"].sum() == 300 and len(t.group("g")) == 3
    assert Table({"g": ["a", "b", "b"], "x": [1, 2, 4]}).group("g").summary(s=("x", "standard_deviation"))["s"][0] is None
    raises(ValueError, t.group("g").summary, m=("x", "average"))
    raises(ValueError, t.group("g").summary, g="count")
    raises(ValueError, t.group)
    # joins, against two loops
    left = Table({"k": [chance.randint(0, 8) for _ in range(20)] + [None], "a": range(21)})
    right = Table({"k": [chance.randint(4, 12) for _ in range(15)] + [None], "b": range(16)})
    both = [(p["a"], q["b"]) for p in left for q in right if p["k"] is not None and p["k"] == q["k"]]
    def pairs(how):
        j = left.join(right, "k", how)
        return j, sorted(((-1 if r["a"] is None else int(r["a"])), (-1 if r["b"] is None else int(r["b"]))) for r in j)
    lonely = [(int(p["a"]), -1) for p in left if p["a"] not in [a for a, _ in both]]
    others = [(-1, int(q["b"])) for q in right if q["b"] not in [b for _, b in both]]
    both = [(int(a), int(b)) for a, b in both]
    for how, right_answer in (("inner", both), ("left", both + lonely), ("right", both + others), ("outer", both + lonely + others)):
        j, got = pairs(how)
        assert got == sorted(right_answer), how
        for r in j:                                   # the key comes from whichever side has it
            assert r["k"] == (left[int(r["a"])]["k"] if r["a"] is not None else right[int(r["b"])]["k"])
    assert pairs("right")[0]["b"].numbers == sorted(pairs("right")[0]["b"].numbers)
    a, b = Table({"d [m]": [1, 2], "v": [5, 6]}), Table({"way [cm]": [200, 300], "v": [7, 8]})
    j = a.join(b, {"d": "way"})
    assert j.columns == ["d", "v", "v_2"] and [int(v) for v in j[0].values() if isinstance(v, Num)] == [6, 7]
    raises(ValueError, a.join, b.without("v"))
    raises(ValueError, a.join, b, "v", "all")
    raises(ValueError, a.join, Table({"d [s]": [1]}))
    w = Table({"r": [1, 1, 2], "c": ["p", "p", "q"], "v": [1, 3, 5]})
    raises(ValueError, w.wide, "r", "c", "v")
    assert w.wide("r", "c", "v", "mean")["p"].numbers == [2, None]


def test_csv():
    t = Table({"n": [1, Num(1)/3, None, Num("1e-40")], "text": ['say "hi"', "a, b", "two\nlines", None], "ok": [True, None, False, True], "v [km/h]": [1, 2, 3, 4], "zip": ["01234", "00001", "99999", "12"]})
    for delimiter, decimal in ((",", "."), (";", ","), ("\t", "."), ("|", ".")):
        text = t.to_csv(delimiter=delimiter, decimal=decimal)
        assert parse_csv(text, delimiter=delimiter, decimal=decimal) == t, delimiter
    assert parse_csv(t["n", "v", "zip"].to_csv()) == t["n", "v", "zip"]              # finds the delimiter by itself
    assert t.to_csv(units=False).startswith("n,text,ok,v,zip")
    folder = tempfile.mkdtemp()
    path = os.path.join(folder, "t.csv")
    with open(path, "w", encoding="utf-8-sig", newline="") as file:
        file.write("# made by a machine\r\nname;größe\r\nä;1,5\r\n\r\nb;2\r\n")
    r = read_csv(path, comment="#")
    assert r.columns == ["name", "größe"] and r["größe"].numbers == [Num("1.5"), 2] and r["name"][0] == "ä"
    raises(OSError, read_csv, os.path.join(folder, "none.csv"))
    m = parse_csv("a,b,c\n9.81 +- 0.02,5(1),x\n9.80,6(1),5 +- 1")
    assert [m[k].kind for k in "abc"] == ["measurement", "measurement", "text"] and m["a"].uncertainties == [Num("0.02"), 0]
    again = parse_csv(m.to_csv())
    assert again["a"].numbers == m["a"].numbers and again["b"].uncertainties == m["b"].uncertainties
    assert parse_csv("1 2\n 3   4", delimiter=" ", header=False)["column 2"].numbers == [2, 4]
    assert parse_csv("1,2", header=["x", "y"]).columns == ["x", "y"] and parse_csv("x,x\n1,2").columns == ["x", "x_2"] and len(parse_csv("")) == 0
    assert parse_csv("x,y,\n1,2,\n3,4,").columns == ["x", "y"]
    assert parse_csv("x\n1.234\n5", types={"x": "text"})["x"][0] == "1.234" and parse_csv("x\n5 kg\n200 g", types={"x": "quantity"})["x"].numbers == [5, Num("0.2")]
    assert parse_csv("x\n1\n-999", missing=["-999"])["x"].numbers == [1, None] and parse_csv("x\nyes\nno", types={"x": "bool"})["x"][0] is True
    assert parse_csv("day\n2026-12-31\n2026-01-01").sort("day")["day"][0] == "2026-01-01"
    assert parse_csv("x\n1\n2", units={"x": "m"}).units == {"x": "m"} and parse_csv("junk\nx,y\n1,2", skip=1).columns == ["x", "y"]
    raises(ValueError, parse_csv, "x,y\n1,2\n3")
    raises(ValueError, parse_csv, "x\n1\na", types={"x": "number"})
    raises(ValueError, parse_csv, "x [m]\n1\na")
    raises(ValueError, parse_csv, "x\n1", units={"y": "m"})
    raises(ValueError, parse_csv, "x\n1", types={"x": "date"})


def test_json():
    t = Table({"n": [1, Num(1)/3, None], "s": ['"q"', "ü", None], "ok": [True, False, None], "v [m/s]": [1, 2, 3]})
    assert parse_json(t.to_json()) == t and json.loads(t.to_json())["units"] == {"v": "m/s"}
    assert parse_json(t.without("v").to_json()) == t.without("v") and isinstance(json.loads(t.without("v").to_json()), list)
    m = Table({"x [V]": [Measurement("1.5 +- 0.1"), 2]})
    assert parse_json(m.to_json())["x"].uncertainties == [Num("0.1"), 0]
    assert parse_json('{"a": [1, 2], "b": ["x", null]}') == parse_json('{"a": 1, "b": "x"}\n{"a": 2}') == Table({"a": [1, 2], "b": ["x", None]})
    assert parse_json('[{"a": [1, 2], "b": {"c": NaN}}]')["a"][0] == "[1, 2]" and parse_json("[]") == Table() and parse_json('{"a": 1}')["a"].numbers == [1]
    raises(ValueError, parse_json, "{")
    raises(ValueError, parse_json, "[1, 2]")
    raises(ValueError, parse_json, "5")


def test_plots():
    if "--python" in sys.argv:            # plots need the C++ core
        return
    t = Table({"x [s]": [2, 1, None, 3], "y [m]": [Measurement(1, "0.1"), 2, 3, 4], "z [cm]": [100, 200, 300, 400], "g": ["a", "b", "a", "a"]})
    p = t.plot("x", "y")
    assert len(p.layers) == 1 and p._settings["x_label"] == "x [s]" and p._settings["y_label"] == "y [m]" and [float(v) for v in p.layers[0].numbers[0]] == [2, 1, 3]
    assert [float(e[0]) for e in p.layers[0].errors[1]] == [0.1, 0, 0] and p.layers[0].errors[0] is None
    p = t.plot("x", ["y", "z"], kind="line")
    assert len(p.layers) == 2 and [float(v) for v in p.layers[1].numbers[1]] == [2, 1, 4]
    assert len(t.plot("x", "y", by="g").layers) == 2 and len(t.plot("g", "z", kind="bars").layers) == 1
    assert len(t.plot("y", kind="histogram").layers) == 1 and len(t.plot("y", by="g", kind="box").layers) == 1
    raises(ValueError, t.plot, "x")
    raises(ValueError, t.plot, "g", "y")
    raises(ValueError, t.plot, "x", "y", kind="pie")
    raises(ValueError, t.plot, "x", ["y", "x"])


if __name__ == "__main__":
    run(globals())
