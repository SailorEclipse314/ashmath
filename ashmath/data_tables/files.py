"""CSV and JSON, read and written with all digits."""

import csv
import io
import json
import re

from ..core.num import Num
from ..error_propagation.measurement import Measurement
from ..error_propagation.writing import read_measurement
from ..physics.quantities import Quantity
from ..physics.unit_table import read
from .columns import Column
from .tables import Table, split_heading

__all__ = ["read_csv", "parse_csv", "read_json", "parse_json"]

_MISSING = ("", "NA", "N/A", "NaN", "nan", "null", "NULL", "None", "-")
_NUMBER = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")
_COMMA_NUMBER = re.compile(r"[+-]?(?:\d+,\d+|\d+)(?:[eE][+-]?\d+)?")
_CODE = re.compile(r"[+-]?0\d")                        # 007 and 01234 are names, not numbers
_KINDS = ("number", "text", "bool", "measurement", "quantity")


# ---------------------------------------------------------------------------
# What the texts of a column mean
# ---------------------------------------------------------------------------

def _is_number(text, decimal):
    return bool((_COMMA_NUMBER if decimal == "," else _NUMBER).fullmatch(text)) and not _CODE.match(text)


def _as_number(text, decimal):
    return Num(text.replace(",", ".") if decimal == "," else text)


def _measured(text):
    if "+-" not in text and "±" not in text and "+/-" not in text and not re.search(r"\d\(\d", text):
        return None
    try:
        return Measurement(text) if read_measurement(text) else None
    except ValueError:
        return None


def _meant(texts, name, kind, decimal):
    """The values of a column of texts, where None is missing."""
    known = [t for t in texts if t is not None]
    if kind is None:
        if known and all(_is_number(t, decimal) for t in known):
            kind = "number"
        elif known and all(t in ("true", "false", "True", "False", "TRUE", "FALSE") for t in known):
            kind = "bool"
        elif any(_measured(t) for t in known) and all(_is_number(t, decimal) or _measured(t) for t in known):
            kind = "measurement"
        else:
            return texts
    if kind not in _KINDS:
        raise ValueError(f"a type must be one of {', '.join(_KINDS)}, not {kind!r}")
    if kind == "text":
        return texts
    out = []
    for i, t in enumerate(texts):
        try:
            if t is None:
                out.append(None)
            elif kind == "number":
                out.append(_as_number(t, decimal))
            elif kind == "bool":
                if t.lower() not in ("true", "false", "yes", "no", "1", "0"):
                    raise ValueError
                out.append(t.lower() in ("true", "yes", "1"))
            elif kind == "measurement":
                out.append(Measurement(_as_number(t, decimal)) if _is_number(t, decimal) else Measurement(t))
            else:
                out.append(Quantity(t))
        except ValueError:
            raise ValueError(f"the column {name!r} has {t!r} in row {i + 1}, which isn't a {kind}") from None
    return out


# ---------------------------------------------------------------------------
# CSV
# ---------------------------------------------------------------------------

def _split(text, delimiter):
    if delimiter == " ":
        return [(k, line.split()) for k, line in enumerate(text.splitlines(), 1)]
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter, skipinitialspace=True)
    try:
        return [(reader.line_num, row) for row in reader]
    except csv.Error as problem:
        raise ValueError(f"line {reader.line_num} can't be read: {problem}") from None


def _find_delimiter(text):
    """The one that cuts the first lines into the most parts, as many in each."""
    lines = "\n".join([line for line in text.splitlines() if line.strip()][:20])
    best, found = 1, ","
    for delimiter in ("\t", ";", ",", "|"):
        counts = {len(row) for _, row in _split(lines, delimiter) if row}
        if len(counts) == 1 and next(iter(counts)) > best:
            best, found = next(iter(counts)), delimiter
    return found


def parse_csv(text, delimiter=None, decimal=None, header=True, types=None, units=None, missing=None, skip=0, comment=None):
    """A table from CSV text.

    Parameters
    ----------
    text : str
        The lines.
    delimiter, decimal, header, types, units, missing, skip, comment
        As in read_csv.

    Returns
    -------
    Table
        The data.

    Raises
    ------
    ValueError
        If a line has too many or too few values, or a value isn't what types says.

    See Also
    --------
    read_csv : The same for a file, with all inputs explained.
    Table.to_csv : Writes it.

    Examples
    --------
    >>> t = parse_csv("name,length [cm],ok\\na,1.50,true\\nb,,false")
    >>> t
    name  length [cm]  ok
    a             1.5  True
    b                  False
    >>> t["length"][0].to("mm")
    Quantity('15 mm')
    >>> parse_csv("t;x\\n0;1,5\\n1;2,5")["x"].sum()
    4
    """
    text = text.lstrip("\ufeff")
    if skip or comment:
        lines = text.splitlines(keepends=True)[skip:]
        text = "".join(line for line in lines if not (comment and line.lstrip().startswith(comment)))
    if delimiter is None:
        delimiter = _find_delimiter(text)
    if len(delimiter) != 1:
        raise ValueError("the delimiter must be a single character")
    if decimal not in (None, ".", ","):
        raise ValueError('decimal must be "." or ","')
    rows = [(k, [cell.strip() for cell in row]) for k, row in _split(text, delimiter) if any(cell.strip() for cell in row)]
    if not rows:
        return Table()
    names = None
    if header is True:
        names = rows.pop(0)[1]
        while len(names) > 1 and not names[-1] and all(len(row) < len(names) or not row[-1] for _, row in rows):          # a delimiter at the end of each line
            names, rows = names[:-1], [(k, row[:len(names) - 1]) for k, row in rows]
    elif header:
        names = list(header)
    width = len(names) if names is not None else len(rows[0][1])
    if names is None:
        names = [f"column {k + 1}" for k in range(width)]
    for k, row in rows:
        if len(row) != width:
            raise ValueError(f"line {k + skip} has {len(row)} value{'s' * (len(row) != 1)}, not {width}")
    if decimal is None:
        cells = [cell for _, row in rows for cell in row]
        decimal = "," if delimiter != "," and any(re.fullmatch(r"[+-]?\d+,\d+(?:[eE][+-]?\d+)?", c) for c in cells) and not any(
            re.fullmatch(r"[+-]?\d+\.\d+(?:[eE][+-]?\d+)?", c) for c in cells) else "."
    gone, types, units = set(_MISSING if missing is None else missing), dict(types or {}), dict(units or {})
    columns = {}
    for k, heading in enumerate(names):
        name, unit = split_heading(heading or f"column {k + 1}")
        base, count = name, 1
        while name in columns:
            count += 1
            name = f"{base}_{count}"
        texts = [None if row[k] in gone else row[k] for _, row in rows]
        values = _meant(texts, name, types.pop(name, None), decimal)
        unit = units.pop(name, unit)
        if unit and any(isinstance(v, (str, bool)) for v in values):
            if name not in units and split_heading(heading)[1] and unit == split_heading(heading)[1]:
                wrong = next(v for v in values if isinstance(v, (str, bool)))
                raise ValueError(f"the column {name!r} has the unit {unit}, but {wrong!r} isn't a number. If it means a missing value, add it to missing=")
            raise ValueError(f"the column {name!r} isn't made of numbers, so it can't have the unit {unit}")
        columns[name] = Column(values, unit, name)
    for left, what in ((types, "type"), (units, "unit")):
        if left:
            raise ValueError(f"there is no column {next(iter(left))!r} for this {what}, only {', '.join(columns)}")
    return Table._of(columns)


def read_csv(path, delimiter=None, decimal=None, header=True, types=None, units=None, missing=None, skip=0, comment=None, encoding="utf-8"):
    """Read a table from a CSV file.

    Parameters
    ----------
    path : str
        The file.
    delimiter : str, optional
        What is between two values: ``","``, ``";"``, a tab ``"\\t"``, or ``" "`` for any number of spaces. Without it the function finds out.
    decimal : str, optional
        "." or ",". Without it the function finds out.
    header : bool or list of str
        Does the first line have the names? If not, give False or the names.
    types : dict, optional
        For some columns: "number", "text", "bool", "measurement", or "quantity" for text like 5 kg. The others are found out.
    units : dict, optional
        For some columns their unit. A name like ``mass [kg]`` has it already.
    missing : list of str, optional
        What means that a value is missing. Without it: nothing at all, NA, N/A, NaN, null, None and -.
    skip : int
        How many lines to leave out at the start.
    comment : str, optional
        Lines that begin with this are left out.
    encoding : str
        How the file stores letters. Old files from Windows often need "cp1252".

    Returns
    -------
    Table
        The data.

    Raises
    ------
    ValueError
        If a line has too many or too few values, or a value isn't what types says.
    OSError
        If the file can't be opened.

    See Also
    --------
    parse_csv : From text that you have already.
    read_json : For JSON.

    Notes
    -----
    A column is made of numbers if every value in it is one, and they keep all their digits. ``9.81 +- 0.02`` and ``9.81(2)`` become Measurements. Numbers that begin with an extra 0, like 01234, stay text, because they are
    usually codes. So do dates. Written as 2026-12-31 they still sort in the right order. A name that comes twice gets a number.

    Examples
    --------
    >>> import os, tempfile
    >>> path = os.path.join(tempfile.mkdtemp(), "fall.csv")
    >>> Table({"t [s]": [0, 1, 2], "way [m]": [0, 4.9, 19.6]}).to_csv(path)
    >>> read_csv(path)
    t [s]  way [m]
        0        0
        1      4.9
        2     19.6
    """
    with open(path, encoding="utf-8-sig" if encoding.lower().replace("_", "-") in ("utf-8", "utf8") else encoding, newline="") as file:
        text = file.read()
    return parse_csv(text, delimiter, decimal, header, types, units, missing, skip, comment)


def _full_text(v):
    """A value as text that is read back as the same."""
    if v is None:
        return ""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, Measurement):
        return f"{v._value} +- {v.uncertainty}"
    return str(v)


def written_csv(table, delimiter, decimal, units):
    if len(delimiter) != 1 or delimiter in ' "\n\r':
        raise ValueError('the delimiter must be a single character, like "," or ";"')
    if decimal not in (".", ",") or decimal == delimiter:
        raise ValueError('decimal must be "." or ",", and not the delimiter')
    out = io.StringIO()
    writer = csv.writer(out, delimiter=delimiter, lineterminator="\n")
    writer.writerow([f"{name} [{c.unit}]" if units and c._units else name for name, c in table._columns.items()])
    for row in zip(*[c._values for c in table._columns.values()]):
        writer.writerow([str(v).replace(".", ",") if decimal == "," and isinstance(v, Num) else _full_text(v) for v in row])
    return out.getvalue()


# ---------------------------------------------------------------------------
# JSON
# ---------------------------------------------------------------------------

def _loaded(text):
    return json.loads(text, parse_float=Num, parse_constant=lambda word: None)


def _flat(row, before=""):
    """{"a": {"b": 1}} as {"a.b": 1}."""
    out = {}
    for name, v in row.items():
        if isinstance(v, dict) and v:
            out.update(_flat(v, f"{before}{name}."))
        else:
            out[before + name] = json.dumps(v, ensure_ascii=False, default=str) if isinstance(v, (list, dict)) else v
    return out


def parse_json(text, units=None):
    """A table from JSON text.

    Parameters
    ----------
    text : str
        A list of objects, an object with a list for each column, or one object on each line.
    units : dict, optional
        For some columns their unit.

    Returns
    -------
    Table
        The data. Objects inside a row become columns like "place.city", and lists inside it stay as text.

    Raises
    ------
    ValueError
        If the text isn't JSON, or not a table.

    See Also
    --------
    read_json : The same for a file.
    Table.to_json : Writes it.

    Examples
    --------
    >>> parse_json('[{"x": 0.1, "at": {"y": 2}}, {"x": 0.2}]')
      x  at.y
    0.1     2
    0.2
    """
    text = text.lstrip("\ufeff")
    try:
        data = _loaded(text)
    except ValueError as problem:
        lines = [line for line in text.splitlines() if line.strip()]
        try:
            data = [_loaded(line) for line in lines]
        except ValueError:
            data = None
        if not data or len(lines) < 2:
            raise ValueError(f"this isn't JSON: {problem}") from None
    known = {}
    if isinstance(data, dict) and isinstance(data.get("rows"), list) and set(data) <= {"rows", "units"}:
        known, data = data.get("units") or {}, data["rows"]
    if isinstance(data, dict):
        if data and all(isinstance(v, list) for v in data.values()):
            columns = {name: [json.dumps(v, ensure_ascii=False, default=str) if isinstance(v, (list, dict)) else v for v in values] for name, values in data.items()}
        else:
            columns = {name: [v] for name, v in _flat(data).items()}
    elif isinstance(data, list) and all(isinstance(row, dict) for row in data):
        rows = [_flat(row) for row in data]
        names = list(dict.fromkeys(name for row in rows for name in row))
        columns = {name: [row.get(name) for row in rows] for name in names}
    else:
        raise ValueError("a table needs a list of objects, or an object with a list for each column")
    for name, values in columns.items():
        found = [v for v in values if v is not None]
        if any(isinstance(v, str) for v in found) and all(isinstance(v, (int, Num)) and not isinstance(v, bool) or isinstance(v, str) and _measured(v) for v in found):
            columns[name] = [_measured(v) if isinstance(v, str) else v for v in values]
    return Table(columns, {**known, **(units or {})})


def read_json(path, units=None, encoding="utf-8"):
    """Read a table from a JSON file.

    Parameters
    ----------
    path : str
        The file.
    units : dict, optional
        For some columns their unit.
    encoding : str
        How the file stores letters.

    Returns
    -------
    Table
        The data, as from parse_json.

    Raises
    ------
    ValueError
        If the file isn't JSON, or not a table.
    OSError
        If the file can't be opened.

    See Also
    --------
    parse_json : From text that you have already.
    read_csv : For CSV.

    Examples
    --------
    >>> import os, tempfile
    >>> path = os.path.join(tempfile.mkdtemp(), "data.json")
    >>> t = Table({"m [kg]": [1, 2.5]})
    >>> t.to_json(path)
    >>> read_json(path) == t
    True
    """
    with open(path, encoding=encoding) as file:
        return parse_json(file.read(), units)


def _json_value(v):
    if v is None:
        return "null"
    if isinstance(v, Num) and v.is_real():
        return str(v)
    return json.dumps(v if isinstance(v, (bool, str)) else _full_text(v), ensure_ascii=False)


def written_json(table):
    names = [json.dumps(str(name), ensure_ascii=False) for name in table._columns]
    rows = ["{" + ", ".join(f"{name}: {_json_value(v)}" for name, v in zip(names, row)) + "}" for row in zip(*[c._values for c in table._columns.values()])]
    body = "[\n" + ",\n".join(rows) + "\n]" if rows else "[]"
    if table.units:
        body = f'{{"units": {json.dumps(table.units, ensure_ascii=False)},\n"rows": {body}}}'
    return body + "\n"
