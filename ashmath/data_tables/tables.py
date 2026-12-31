"""Tables: named columns of the same length."""

from collections.abc import Mapping
from inspect import Parameter, signature

from ..core.num import Num
from ..error_propagation.measurement import Measurement
from ..physics.unit_table import dimension, write
from . import showing
from .columns import Column, _clean

__all__ = ["Table", "TableGroups"]


class Row(Mapping):
    """One row of a table: row["name"] or row.name."""

    __slots__ = ("_table", "_i")

    def __init__(self, table, i):
        self._table, self._i = table, i

    def __getitem__(self, name):
        return self._table._column(name)[self._i]

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        try:
            return self[name]
        except KeyError as problem:
            raise AttributeError(problem.args[0]) from None

    def __iter__(self):
        return iter(self._table._columns)

    def __len__(self):
        return len(self._table._columns)

    def __repr__(self):
        return "<row " + ", ".join(f"{name}={value!r}" for name, value in self.items()) + ">"


def _by_row(table, f):
    """f as a function of the number of a row. Its inputs are columns if they have such names, or else it gets the whole row."""
    if not callable(f):
        raise TypeError("this needs a function, like lambda x, y: x > y with names of columns, or lambda row: row['x'] > 2")
    try:
        inputs = [p for p in signature(f).parameters.values() if p.default is Parameter.empty]
    except (TypeError, ValueError):
        inputs = []
    names = [p.name for p in inputs]
    if names and all(n in table._columns for n in names):
        columns = [table._columns[n] for n in names]
        return lambda i: f(*[c[i] for c in columns])
    if len(names) > 1:
        wrong = next(n for n in names if n not in table._columns)
        table._column(wrong)                                       # raises the error
    return lambda i: f(Row(table, i))


# The summaries that have a name.
_NAMED = {"mean": Column.mean, "median": Column.median, "sum": Column.sum, "min": Column.min, "max": Column.max, "count": lambda c: c.count, "variance": Column.variance,
          "standard_deviation": Column.standard_deviation, "standard_error": Column.standard_error, "measurement": Column.measurement,
          "first": lambda c: next((v for v in c if v is not None), None), "last": lambda c: next((v for v in reversed(list(c)) if v is not None), None)}


def _summarized(table, wanted):
    """The answers of {name: what} for one table."""
    out = {}
    for name, what in wanted.items():
        if what == "count":
            out[name] = len(table)
        elif callable(what):
            out[name] = what(table)
        elif isinstance(what, tuple) and len(what) == 2:
            column, how = table._column(what[0]), what[1]
            if isinstance(how, str) and how not in _NAMED:
                raise ValueError(f"there is no summary {how!r}, only {', '.join(_NAMED)}")
            try:
                out[name] = (_NAMED[how] if isinstance(how, str) else how)(column)
            except ValueError:
                if column.count > 1 or not isinstance(how, str):
                    raise
                out[name] = None                                   # too few values for this
        else:
            raise TypeError('a summary is "count", ("column", "mean") or a function')
    return out


class Table:
    """Data in columns that have names and units.

    Parameters
    ----------
    data : dict or list of dict
        A list of values for each name, or one dict for each row. A name can include the unit, like ``"mass [kg]"``.
    units : dict, optional
        The units of some columns, by name. This is quicker than giving every value a unit.

    Raises
    ------
    ValueError
        If the columns don't have the same length, or units don't fit.

    See Also
    --------
    read_csv, read_json : Tables from files.
    Column : What you can do with ``table["name"]``.

    Notes
    -----
    A Table never changes. Every method gives a new one, so you can write them one after another.

    ``t["x"]`` is a column, ``t["x", "y"]`` a table with only these, ``t[0]`` a row, ``t[2:5]`` some rows and ``t[t["x"] > 2]`` those where that is true.
    .columns is the list of names, .units a dict of the units, and len(t) the number of rows. Values can be numbers, text, True and False, Measurements, or None if
    they are missing.

    Functions that you give to .filter and .with_column can have the names of columns as their inputs, as in ``lambda mass, speed: mass*speed``. With another name they
    get the whole row: ``lambda row: row["top speed"]``. The values have their units.

    A table prints its first 10 rows, with 6 digits. The values have all of theirs.

    Examples
    --------
    >>> t = Table({"car": ["a", "b", "c", "d"], "way [km]": [120, 95, 200, 30], "time [min]": [60, 57, 100, 40]})
    >>> t = t.with_column("speed", lambda way, time: way/time, "km/h")
    >>> t
    car  way [km]  time [min]  speed [km/h]
    a         120          60           120
    b          95          57           100
    c         200         100           120
    d          30          40            45
    >>> t.filter(lambda speed: speed > Quantity("30 m/s")).columns
    ['car', 'way', 'time', 'speed']
    >>> t.group("speed").summary(cars="count", way=("way", "sum"))
    speed [km/h]  cars  way [km]
             120     2       320
             100     1        95
              45     1        30
    """

    __slots__ = ("_columns", "_length")
    __hash__ = None

    def __init__(self, data=(), units=None):
        if isinstance(data, Table):
            data = dict(data._columns)
        if not isinstance(data, Mapping):
            rows = list(data)
            if not all(isinstance(row, Mapping) for row in rows):
                raise TypeError("a Table needs a dict of columns, or a list with a dict for every row")
            names = list(dict.fromkeys(name for row in rows for name in row))
            data = {name: [row.get(name) for row in rows] for name in names}
        units, columns = dict(units or {}), {}
        for name, values in data.items():
            short, unit = (name, None) if name in units else split_heading(name)
            if short in columns:
                raise ValueError(f"there are two columns {short!r}")
            if isinstance(values, (str, int, float, Num)):
                raise TypeError(f"the column {short!r} must be a list")
            columns[short] = Column(values, units.pop(short, unit), short)
        if units:
            raise ValueError(f"there is no column {next(iter(units))!r} for this unit")
        self._set(columns)

    def _set(self, columns):
        lengths = {name: len(c) for name, c in columns.items()}
        if len(set(lengths.values())) > 1:
            raise ValueError("the columns must have the same length, not " + ", ".join(f"{n} for {name!r}" for name, n in lengths.items()))
        self._columns, self._length = columns, next(iter(lengths.values()), 0)

    @staticmethod
    def _of(columns):
        self = object.__new__(Table)
        self._set({name: Column._made(c._values, c._units, name) for name, c in columns.items()})
        return self

    # ---- looking inside ----

    @property
    def columns(self):
        """The names of the columns, a list."""
        return list(self._columns)

    @property
    def units(self):
        """The units of the columns that have one, a dict."""
        return {name: c.unit for name, c in self._columns.items() if c._units}

    @property
    def rows(self):
        """All rows, a list. Each one is like a dict: row["x"] or row.x."""
        return [Row(self, i) for i in range(len(self))]

    def _column(self, name):
        if name not in self._columns:
            raise KeyError(f"there is no column {name!r}, only {', '.join(map(str, self._columns)) or 'an empty table'}")
        return self._columns[name]

    def __len__(self):
        return self._length

    def __iter__(self):
        return iter(self.rows)

    def __contains__(self, name):
        return name in self._columns

    def __getitem__(self, what):
        if isinstance(what, str):
            return self._column(what)
        if isinstance(what, slice):
            return self._of({name: c[what] for name, c in self._columns.items()})
        if isinstance(what, int) and not isinstance(what, bool):
            if not -len(self) <= what < len(self):
                raise IndexError(f"there are only {len(self)} rows")
            return Row(self, what % len(self))
        if isinstance(what, Column):
            if len(what) != len(self):
                raise ValueError(f"this has {len(what)} values for {len(self)} rows")
            return self._chosen([i for i, yes in enumerate(what._yes_or_no()) if yes])
        if isinstance(what, (tuple, list)) and all(isinstance(n, str) for n in what):
            return self._of({name: self._column(name) for name in what})
        raise TypeError('use t["x"] for a column, t["x", "y"] for several, t[0] for a row and t[t["x"] > 2] for some rows')

    def _chosen(self, places):
        return self._of({name: c._chosen(places) for name, c in self._columns.items()})

    def __eq__(self, other):
        if not isinstance(other, Table):
            return NotImplemented
        return self.columns == other.columns and len(self) == len(other) and all(
            a._units == b._units and all(v == w for v, w in zip(a._values, b._values)) for a, b in zip(self._columns.values(), other._columns.values()))

    def __repr__(self):
        return self.to_text() if self._columns else "<empty table>"

    def _repr_html_(self):
        return showing.as_html(self, 20, 6)

    # ---- rows ----

    def filter(self, condition):
        """The rows where something is true.

        Parameters
        ----------
        condition : function or Column
            A function of values in the row, or a column of True and False.

        Returns
        -------
        Table
            Only these rows. A comparison with a missing value in a function is an error, so use .drop_missing first or compare columns.

        Examples
        --------
        >>> t = Table({"x": [1, 2, 3, 4], "y": [4, 3, 2, 1]})
        >>> t.filter(lambda x, y: x > y)
        x  y
        3  2
        4  1
        >>> t[(t["x"] > 1) & (t["y"] > 1)]
        x  y
        2  3
        3  2
        """
        if isinstance(condition, Column):
            return self[condition]
        test = _by_row(self, condition)
        return self._chosen([i for i in range(len(self)) if test(i)])

    def head(self, n=5):
        """The first rows.

        Parameters
        ----------
        n : int
            How many.

        Returns
        -------
        Table
            With at most so many rows.
        """
        return self[:n]

    def sort(self, *names, descending=False):
        """The rows in order.

        Parameters
        ----------
        *names : str
            The columns to sort by. The second one counts where the first is equal, and so on.
        descending : bool
            The largest first?

        Returns
        -------
        Table
            Sorted. Rows where the value is missing come last. Rows that are equal stay in their order.

        Examples
        --------
        >>> Table({"name": ["b", "a", "c"], "n": [1, 2, 1]}).sort("n", "name")
        name  n
        b     1
        c     1
        a     2
        """
        if not names:
            raise ValueError('say by which column, like t.sort("x")')
        order = list(range(len(self)))
        for name in reversed(names):
            values = self._column(name)._values
            known = [i for i in order if values[i] is not None]
            try:
                known.sort(key=values.__getitem__, reverse=descending)
            except TypeError:
                raise TypeError(f"the column {name!r} has values that can't be compared") from None
            order = known + [i for i in order if values[i] is None]
        return self._chosen(order)

    def drop_missing(self, *names):
        """Without the rows that have a missing value.

        Parameters
        ----------
        *names : str
            Look only at these columns. Without a name at all of them.

        Returns
        -------
        Table
            The complete rows.

        Examples
        --------
        >>> Table({"x": [1, None, 3], "y": [None, 5, 6]}).drop_missing("x")
        x  y
        1
        3  6
        """
        looked = [self._column(name)._values for name in names or self._columns]
        return self._chosen([i for i in range(len(self)) if all(values[i] is not None for values in looked)])

    def unique(self, *names):
        """Without rows that come again.

        Parameters
        ----------
        *names : str
            Rows with the same values in these columns count as the same. Without a name it is all columns.

        Returns
        -------
        Table
            The first of each.
        """
        seen = {}
        looked = [self._column(name)._values for name in names or self._columns]
        for i in range(len(self)):
            seen.setdefault(tuple(values[i] for values in looked), i)
        return self._chosen(list(seen.values()))

    def stack(self, *others):
        """The rows of other tables below those of this one.

        Parameters
        ----------
        *others : Table
            They can have their columns in another order and in other units.

        Returns
        -------
        Table
            All rows. What a table doesn't have is missing.

        Examples
        --------
        >>> Table({"x [m]": [1]}).stack(Table({"x [cm]": [250], "y": [3]}))
        x [m]  y
            1
          2.5  3
        """
        tables = [self, *others]
        names = list(dict.fromkeys(name for t in tables for name in t._columns))
        columns = {}
        for name in names:
            units = next((t._columns[name]._units for t in tables if name in t._columns and t._columns[name]._units), {})
            values = []
            for t in tables:
                c = t._columns.get(name)
                values += [None] * len(t) if c is None else _in_units(c, units, name)
            columns[name] = Column._made(values, units, name)
        return self._of(columns)

    # ---- columns ----

    def with_column(self, name, values, unit=None):
        """With one more column, or with another one in its place.

        Parameters
        ----------
        name : str
            Its name.
        values : function, list, Column or a single value
            A function of values in the row, the values, or one for all rows.
        unit : str, optional
            The unit to convert it to, or the unit of plain numbers.

        Returns
        -------
        Table
            A new table.

        Examples
        --------
        >>> t = Table({"r [cm]": [1, 2]})
        >>> t.with_column("area", lambda r: pi()*r**2, "mm^2")
        r [cm]  area [mm^2]
             1      314.159
             2      1256.64
        >>> t.with_column("twice", 2*t["r"])
        r [cm]  twice [cm]
             1           2
             2           4
        """
        if callable(values):
            f = _by_row(self, values)
            values = [f(i) for i in range(len(self))]
        elif not isinstance(values, (Column, list, tuple)) and (isinstance(values, str) or not hasattr(values, "__len__")):
            values = [values] * len(self)
        made = Column(list(values), unit, name)
        if self._columns and len(made) != len(self):
            raise ValueError(f"the new column has {len(made)} values for {len(self)} rows")
        return self._of({**self._columns, name: made})

    def without(self, *names):
        """Without these columns.

        Parameters
        ----------
        *names : str
            The columns to leave out.

        Returns
        -------
        Table
            The others.
        """
        for name in names:
            self._column(name)
        return self._of({name: c for name, c in self._columns.items() if name not in names})

    def rename(self, names):
        """With other names.

        Parameters
        ----------
        names : dict
            The new name for each old one that changes.

        Returns
        -------
        Table
            The same data.

        Examples
        --------
        >>> Table({"a": [1], "b": [2]}).rename({"a": "x"}).columns
        ['x', 'b']
        """
        for name in names:
            self._column(name)
        new = [names.get(name, name) for name in self._columns]
        if len(set(new)) < len(new):
            raise ValueError("two columns would have the same name")
        return self._of(dict(zip(new, self._columns.values())))

    def to_units(self, units):
        """With some columns in other units.

        Parameters
        ----------
        units : dict
            The new unit for each column that changes. A column without one gets it.

        Returns
        -------
        Table
            With the numbers converted.

        Examples
        --------
        >>> Table({"t [min]": [90, 120]}).to_units({"t": "h"})
        t [h]
          1.5
            2
        """
        changed = {name: self._column(name).to(unit) if self._column(name)._units else Column(self._column(name), unit) for name, unit in units.items()}
        return self._of({**self._columns, **changed})

    def fill_missing(self, values):
        """With something in place of missing values.

        Parameters
        ----------
        values : dict
            What to fill in, for each column.

        Returns
        -------
        Table
            A new table.
        """
        return self._of({**self._columns, **{name: self._column(name).fill_missing(v) for name, v in values.items()}})

    # ---- groups ----

    def group(self, *names):
        """The rows in groups that have the same values in some columns.

        Parameters
        ----------
        *names : str
            These columns.

        Returns
        -------
        TableGroups
            Use its .summary, or go through it: ``for key, part in t.group("x")``.

        Examples
        --------
        >>> t = Table({"kind": ["a", "b", "a"], "x": [1, 2, 5]})
        >>> t.group("kind").summary(n="count", mean=("x", "mean"))
        kind  n  mean
        a     2     3
        b     1     2
        """
        if not names:
            raise ValueError('say by which column, like t.group("x")')
        return TableGroups(self, names)

    def summary(self, **wanted):
        """One row with summaries of the whole table.

        Parameters
        ----------
        **wanted : str, tuple or function
            As in TableGroups.summary.

        Returns
        -------
        Table
            With one row.

        Examples
        --------
        >>> Table({"x [m]": [1, 2, 6]}).summary(mean=("x", "mean"), largest=("x", "max"))
        mean [m]  largest [m]
               3            6
        """
        return Table([_summarized(self, wanted)])

    def describe(self):
        """The most important numbers about each column of numbers.

        Returns
        -------
        Table
            A row for each, in the unit of the column.

        Examples
        --------
        >>> Table({"x": [1, 2, 3, 4], "name": ["a", "b", "c", "d"]}).describe()
        column  unit  count  missing  mean  standard deviation  min  quarter  median  three quarters  max
        x                 4        0   2.5             1.29099    1     1.75     2.5            3.25    4
        """
        rows = []
        for name, c in self._columns.items():
            if c.kind not in ("number", "measurement"):
                continue
            c = Column._made([None if v is None else v for v in c.numbers], {}, name)
            rows.append({"column": str(name), "unit": self._columns[name].unit, "count": c.count, "missing": len(c) - c.count, "mean": c.mean(),
                         "standard deviation": c.standard_deviation() if c.count > 1 else None, "min": c.min(), "quarter": c.quantile(Num("0.25")), "median": c.median(),
                         "three quarters": c.quantile(Num("0.75")), "max": c.max()})
        return Table(rows)

    # ---- two tables ----

    def join(self, other, on=None, how="inner"):
        """Two tables side by side, with the rows that belong together.

        Parameters
        ----------
        other : Table
            The other one.
        on : str, list of str or dict, optional
            The columns that must be equal. A dict has the name in the other table for each one here. Without it, all names that both have.
        how : str
            "inner" for rows that are in both, "left" for all rows of this table, "right" for all of the other, "outer" for all of both.

        Returns
        -------
        Table
            If a row fits several, each pair is there. Other columns that have the same name get "_2" in the second table. What is missing never fits.

        Raises
        ------
        ValueError
            If there is no column to join by.

        Examples
        --------
        >>> people = Table({"name": ["Ada", "Bo", "Cy"], "city": ["Rome", "Oslo", "Bern"]})
        >>> cities = Table({"city": ["Oslo", "Rome", "Paris"], "height [m]": [23, 21, 35]})
        >>> people.join(cities)
        name  city  height [m]
        Ada   Rome          21
        Bo    Oslo          23
        >>> len(people.join(cities, how="left")), len(people.join(cities, how="outer"))
        (3, 4)
        """
        if how not in ("inner", "left", "right", "outer"):
            raise ValueError('how must be "inner", "left", "right" or "outer"')
        if on is None:
            on = [name for name in self._columns if name in other._columns]
        pairs = dict(on) if isinstance(on, Mapping) else {name: name for name in ([on] if isinstance(on, str) else on)}
        if not pairs:
            raise ValueError("the tables have no column in common, so say which belong together with on={\"name here\": \"name there\"}")
        ours = [self._column(a)._values for a in pairs]
        theirs = [_in_units(other._column(b), self._columns[a]._units, a) for a, b in pairs.items()]
        places = {}
        for j, key in enumerate(zip(*theirs)):
            if None not in key:
                places.setdefault(key, []).append(j)
        left, right, used = [], [], set()
        for i, key in enumerate(zip(*ours)):
            found = places.get(key, []) if None not in key else []
            used.update(found)
            if found or how in ("left", "outer"):
                left += [i] * max(len(found), 1)
                right += found or [None]
        if how in ("right", "outer"):
            extra = [j for j in range(len(other)) if j not in used]
            left += [None] * len(extra)
            right += extra
            if how == "right":                                      # in the order of the other table
                order = sorted(range(len(left)), key=lambda k: right[k])
                left, right = [left[k] for k in order], [right[k] for k in order]
        columns = {name: c._chosen(left) for name, c in self._columns.items()}
        for name, values in zip(pairs, theirs):
            columns[name] = Column._made([v if v is not None or j is None else values[j] for v, j in zip(columns[name]._values, right)], columns[name]._units, name)
        for name, c in other._columns.items():
            if name not in pairs.values():
                while name in columns:
                    name += "_2"
                columns[name] = c._chosen(right)
        return self._of(columns)

    # ---- other forms ----

    def wide(self, rows, columns, values, how=None):
        """One column of values as a table with rows and columns.

        Parameters
        ----------
        rows : str
            The column whose values say in which row.
        columns : str
            The one whose values become the names of the new columns.
        values : str
            The one to spread out.
        how : str or function, optional
            What to do with several values in one place, like "mean" or "sum". Without it that is an error.

        Returns
        -------
        Table
            A row for each value of the first column.

        Raises
        ------
        ValueError
            If there are several values in one place and you don't say how to put them together.

        Examples
        --------
        >>> t = Table({"day": [1, 1, 2, 2], "place": ["in", "out", "in", "out"], "T [degC]": [20, 5, 21, 3]})
        >>> t.wide("day", "place", "T")
        day  in [degC]  out [degC]
          1         20           5
          2         21           3
        >>> t.wide("day", "place", "T").long(["in", "out"], "place", "T") == t
        True
        """
        across, down, c = self._column(columns), self._column(rows), self._column(values)
        cells = {}
        for i, (a, b) in enumerate(zip(down._values, across._values)):
            if b is not None:
                cells.setdefault((a, b), []).append(i)
        heads, sides = list(dict.fromkeys(v for v in across._values if v is not None)), list(dict.fromkeys(down._values))
        made = {rows: Column._made(sides, down._units, rows)}
        for head in heads:
            found = []
            for side in sides:
                places = cells.get((side, head), [])
                if not places:
                    found.append(None)
                elif how is None:
                    if len(places) > 1:
                        raise ValueError(f"there are {len(places)} values for {side} and {head}. Say how to put them together, like how=\"mean\"")
                    found.append(c[places[0]])
                else:
                    found.append(_summarized(self._chosen(places), {"x": (values, how)})["x"])
            name = str(head)
            if name in made:
                raise ValueError(f"two columns would be called {name!r}")
            made[name] = Column(found, None if how is not None else c.unit or None, name)
        return self._of(made)

    def long(self, columns, name="name", value="value"):
        """Several columns below each other in one, the opposite of wide.

        Parameters
        ----------
        columns : list of str
            These columns.
        name : str
            What to call the new column with their names.
        value : str
            What to call the one with their values.

        Returns
        -------
        Table
            A row for every value. The other columns are repeated.

        Examples
        --------
        >>> Table({"t": [0, 1], "a": [5, 6], "b": [7, 8]}).long(["a", "b"])
        t  name  value
        0  a         5
        0  b         7
        1  a         6
        1  b         8
        """
        chosen = [self._column(c) for c in columns]
        if not chosen:
            raise ValueError("say which columns")
        units = chosen[0]._units
        lists = [_in_units(c, units, n) for c, n in zip(chosen, columns)]
        kept = {n: c._chosen([i for i in range(len(self)) for _ in chosen]) for n, c in self._columns.items() if n not in columns}
        for n in (name, value):
            if n in kept or name == value:
                raise ValueError(f"there is a column {n!r} already. Choose other names")
        kept[name] = Column._made([str(n) for _ in range(len(self)) for n in columns], {}, name)
        kept[value] = Column._made([values[i] for i in range(len(self)) for values in lists], units, value)
        return self._of(kept)

    # ---- output ----

    def to_text(self, rows=10, digits=6):
        """The table as text, with columns below their names.

        Parameters
        ----------
        rows : int or None
            How many to show. None for all.
        digits : int
            How many digits of each number.

        Returns
        -------
        str
            What print shows.
        """
        return showing.as_text(self, rows, digits)

    def to_markdown(self, digits=6):
        """The table in Markdown, for a README or a web page.

        Parameters
        ----------
        digits : int
            How many digits of each number.

        Returns
        -------
        str
            With all rows.

        Examples
        --------
        >>> print(Table({"name": ["a"], "x [m]": [1.5]}).to_markdown())
        | name | x [m] |
        | --- | ---: |
        | a | 1.5 |
        """
        return showing.as_markdown(self, digits)

    def to_csv(self, path=None, delimiter=",", decimal=".", units=True):
        """Write the table as CSV, which every spreadsheet reads.

        Parameters
        ----------
        path : str, optional
            The file. An old one is replaced. Without a path you get the text.
        delimiter : str
            What is between two values. Spreadsheets in many countries expect ``";"``.
        decimal : str
            "." or ",".
        units : bool
            Write units behind the names, as in ``mass [kg]``? read_csv understands that.

        Returns
        -------
        str or None
            The text, if there is no path.

        Notes
        -----
        Numbers keep all their digits. A Measurement is written as ``9.81 +- 0.02``, so how it is correlated with others is lost.

        Examples
        --------
        >>> print(Table({"name": ["a", "b, c"], "x [m]": [1.5, None]}).to_csv())
        name,x [m]
        a,1.5
        "b, c",
        """
        from .files import written_csv
        return _saved(written_csv(self, delimiter, decimal, units), path)

    def to_json(self, path=None):
        """Write the table as JSON: a list with one object for each row.

        Parameters
        ----------
        path : str, optional
            The file. An old one is replaced. Without a path you get the text.

        Returns
        -------
        str or None
            The text, if there is no path.

        Notes
        -----
        If there are units, it writes ``{"units": {...}, "rows": [...]}``, which read_json understands. Numbers keep all their digits, but most other programs read only 16.

        Examples
        --------
        >>> print(Table({"x": [1, 2.5], "ok": [True, None]}).to_json())
        [
        {"x": 1, "ok": true},
        {"x": 2.5, "ok": null}
        ]
        """
        from .files import written_json
        return _saved(written_json(self), path)

    def plot(self, x, y=None, by=None, kind="points", **style):
        """A plot of some columns.

        Parameters
        ----------
        x : str
            The column for the x axis, or the only one for a histogram.
        y : str or list of str, optional
            One or more columns for the y axis. They all get the unit of the first.
        by : str, optional
            A column whose values split the rows into groups, each with its own color.
        kind : str
            "points", "line", "bars", "histogram" or "box".
        **style
            Styles like color and size, as in Plot.points.

        Returns
        -------
        Plot
            Show it with .show(), or add more to it. The axes have the names and units. Measurements get error bars. Rows with missing values are left out.

        Raises
        ------
        RuntimeError
            Without the C++ core, which plots need.

        Examples
        --------
        >>> t = Table({"t [s]": [0, 1, 2], "x [m]": [0, 5, 20], "run": ["a", "a", "b"]})
        >>> p = t.plot("t", "x", by="run")
        >>> len(p.layers)
        2
        """
        from .drawing import drawn
        return drawn(self, x, y, by, kind, style)


def _saved(text, path):
    if path is None:
        return text.rstrip("\n")
    with open(path, "w", encoding="utf-8", newline="") as file:
        file.write(text)
    return None


def split_heading(name):
    """('mass', 'kg') for 'mass [kg]'. Other names stay whole."""
    if isinstance(name, str) and name.rstrip().endswith("]") and "[" in name:
        short, _, unit = name.rstrip()[:-1].rpartition("[")
        try:
            from ..physics.unit_table import read
            read(unit)
        except ValueError:
            return name, None
        if short.strip():
            return short.strip(), unit.strip() or None
    return name, None


def _in_units(column, units, name):
    """The plain values of a column in these units."""
    if column._units == units or column.count == 0:
        return column._values
    if dimension(column._units) != dimension(units):
        raise ValueError(f"the columns {name!r} don't fit together: one is in {write(units) or 'plain numbers'} and the other in {column.unit or 'plain numbers'}")
    return column.to(write(units))._values


class TableGroups:
    """The rows of a table in groups. This is what Table.group returns.

    See Also
    --------
    Table.group : How to get one.

    Notes
    -----
    ``for key, part in groups`` gives the value that a group shares, or a tuple if there are several columns, and the Table with its rows. len(groups) is how many there are.

    Examples
    --------
    >>> t = Table({"kind": ["a", "b", "a"], "x": [1, 2, 5]})
    >>> for key, part in t.group("kind"):
    ...     print(key, part["x"].numbers)
    a [1, 5]
    b [2]
    """

    def __init__(self, table, names):
        self._table, self._names = table, list(names)
        columns, places = [table._column(name) for name in names], {}
        for i in range(len(table)):
            places.setdefault(tuple(c._values[i] for c in columns), []).append(i)
        self._places = list(places.values())

    def __len__(self):
        return len(self._places)

    def __iter__(self):
        for places in self._places:
            key = tuple(self._table._columns[name][places[0]] for name in self._names)
            yield key if len(key) > 1 else key[0], self._table._chosen(places)

    def summary(self, **wanted):
        """A table with one row for each group.

        Parameters
        ----------
        **wanted : str, tuple or function
            The new columns. Each one is "count", a column and what to do with it such as ``("x", "mean")`` or ``("x", f)``, or a function of the group's table. The words are mean, median, sum, min, max,
            count, variance, standard_deviation, standard_error, measurement, first and last.

        Returns
        -------
        Table
            The columns of the groups and then these.

        Examples
        --------
        >>> t = Table({"kind": ["a", "a", "a", "b", "b"], "x [V]": [1.0, 1.2, 1.1, 5.0, 5.4]})
        >>> t.group("kind").summary(x=("x", "measurement"), spread=("x", lambda c: c.max() - c.min()))
        kind           x [V]  spread [V]
        a     1.100 +- 0.058         0.2
        b       5.20 +- 0.20         0.4
        """
        if not wanted:
            raise ValueError('say what you want, like summary(n="count", mean=("x", "mean"))')
        for name in wanted:
            if name in self._names:
                raise ValueError(f"{name!r} is what the groups were made by, so choose another name")
        keys = self._table[self._names]._chosen([places[0] for places in self._places])
        made = [_summarized(self._table._chosen(places), wanted) for places in self._places]
        return Table._of({**keys._columns, **{name: Column([row[name] for row in made], name=name) for name in wanted}})

    def apply(self, f):
        """The groups' tables after a function, below each other.

        Parameters
        ----------
        f : function
            It gets the Table of a group and gives a Table.

        Returns
        -------
        Table
            All of them together.

        Examples
        --------
        The largest of each kind:

        >>> t = Table({"kind": ["a", "b", "a"], "x": [1, 2, 5]})
        >>> t.group("kind").apply(lambda g: g.sort("x", descending=True).head(1))
        kind  x
        a     5
        b     2
        """
        parts = [f(part) for _, part in self]
        return parts[0].stack(*parts[1:]) if parts else self._table

    def __repr__(self):
        return f"<{len(self)} groups by {', '.join(map(str, self._names))}>"
