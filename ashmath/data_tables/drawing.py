"""Plots of the columns of a table."""

from ..core.num import Num
from ..plotting.plot import Plot
from .showing import heading
from .tables import _in_units

__all__ = []


def _numbers(column, name):
    if column.kind not in ("number", "measurement", "empty"):
        raise ValueError(f"the column {name!r} isn't made of numbers")
    return column


def drawn(table, x, y, by, kind, style):
    if kind not in ("points", "line", "bars", "histogram", "box"):
        raise ValueError('kind must be "points", "line", "bars", "histogram" or "box"')
    parts = [(None, table)] if by is None else [(str(key), part) for key, part in table.group(by)]
    p = Plot()
    if kind in ("histogram", "box"):
        if y is not None:
            raise ValueError(f"a {kind} needs only one column")
        _numbers(table._column(x), x)
        lists = [(key, [v for v in part[x].numbers if v is not None]) for key, part in parts]
        lists = [(key, values) for key, values in lists if values]
        if not lists:
            raise ValueError(f"the column {x!r} has no values")
        title = heading(x, table[x])
        if kind == "box":
            names = [key for key, _ in lists] if by is not None else [str(x)]
            p.box([values for _, values in lists], names=names, **style)
            p.settings(y_label=title, x_label=str(by or ""))
        else:
            for key, values in lists:
                p.histogram(values, **({"label": key} if key is not None else {}), **style)
            p.settings(x_label=title, y_label="count")
        return p
    if y is None:
        raise ValueError(f'this needs a column for y too, like plot("{x}", "y")')
    ys = [y] if isinstance(y, str) else list(y)
    first = table._column(ys[0])
    names = kind == "bars" and table._column(x).kind == "text"
    if not names:
        _numbers(table._column(x), x)
    for key, part in parts:
        for name in ys:
            column = _numbers(part._column(name), name)
            values = _in_units(column, first._units, name)
            across = part._column(x)
            kept = [i for i in range(len(part)) if across._values[i] is not None and values[i] is not None]
            if not kept:
                continue
            label = " ".join(t for t in (key, name if len(ys) > 1 or key is None else None) if t)
            how = {"label": label, **style}
            line = column._made(values, {}, name)
            heights, gaps = line.numbers, line.uncertainties
            if kind == "bars":
                p.bars([across._values[i] if names else across.numbers[i] for i in kept], [heights[i] for i in kept], **how)
                continue
            if kind == "line":
                kept.sort(key=lambda i: across.numbers[i])
                how = {"line": True, **how}
            for option, c, widths in (("x_error", across, across.uncertainties), ("y_error", column, gaps)):
                if c.kind == "measurement":
                    how.setdefault(option, [widths[i] or Num(0) for i in kept])
            p.points([across.numbers[i] for i in kept], [heights[i] for i in kept], **how)
    if not p.layers:
        raise ValueError("there are no rows with both values")
    p.settings(x_label=heading(x, table[x]), y_label=heading(ys[0], first) if len(ys) == 1 else first.unit)
    return p
