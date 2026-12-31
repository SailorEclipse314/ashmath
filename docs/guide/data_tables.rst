Data tables and files
=====================

.. currentmodule:: ashmath

A `Table` has columns with names and units. You can write one yourself or read it from a CSV or JSON file:

>>> runs = Table({"car": ["a", "b", "c", "d"], "way [km]": [120, 95, 200, 30], "time [min]": [60, 57, 100, 40]})
>>> runs
car  way [km]  time [min]
a         120          60
b          95          57
c         200         100
d          30          40

``read_csv("runs.csv")`` finds out by itself what is between the values, if numbers have a comma or a point, and what kind each column is. Units in square brackets become the units of the columns. Here from text in place of a file:

>>> t = parse_csv("sample;mass [g];ok\n007;1,25;true\n008;;false")
>>> t
sample  mass [g]  ok
007         1.25  True
008               False

Numbers keep all their digits, and what is missing is ``None``. Codes such as 007 stay text. `read_json` does the same for JSON, and `Table.to_csv` and `Table.to_json` write files that are read back as the same table.

Columns
-------

``runs["way"]`` is a `Column`. Calculations work on all values at once and look after the units:

>>> runs["way"].mean(), runs["time"].to("h").max()
(Quantity('111.25 km'), Quantity('1.6666666666666666666666666666666666666666666666667 h'))
>>> runs = runs.with_column("speed", lambda way, time: way/time, "km/h")
>>> runs["speed"]
<column of 4 in km/h: 120, 100, 120, 45>

The inputs of such a function are the names of the columns. If a name has a space, take the whole row: ``lambda row: row["top speed"]``.

A Table never changes. Every method gives a new one.

Choosing and sorting
--------------------

>>> runs.filter(lambda speed: speed > Quantity("30 m/s"))["car"].numbers
['a', 'c']
>>> runs[(runs["way"] > Quantity("50 km")) & (runs["car"] != "a")].sort("way", descending=True)["car", "way"]
car  way [km]
c         200
b          95

`Table.drop_missing`, `Table.fill_missing` and `Table.unique` clean up, and `Table.describe` shows the most important numbers about every column.

Groups
------

`Table.group` puts rows with the same value together, and `TableGroups.summary` says something about each group. ``"measurement"`` gives the mean with its uncertainty:

>>> t = Table({"metal": ["Fe", "Fe", "Fe", "Al", "Al", "Al"], "density [g/cm^3]": [7.85, 7.89, 7.86, 2.71, 2.69, 2.70]})
>>> t.group("metal").summary(runs="count", density=("density", "measurement"))
metal  runs  density [g/cm^3]
Fe        3    7.867 +- 0.012
Al        3  2.7000 +- 0.0058

Two tables
----------

`Table.join` puts tables side by side where a column is equal, and `Table.stack` below each other:

>>> names = Table({"metal": ["Al", "Fe", "Cu"], "number": [13, 26, 29]})
>>> t.group("metal").summary(mean=("density", "mean")).join(names)
metal  mean [g/cm^3]  number
Fe           7.86667      26
Al               2.7      13

`Table.wide` turns the values of a column into columns, and `Table.long` does the opposite.

Plots
-----

`Table.plot` makes a `Plot` with the names and units on the axes. ``by=`` gives each group its own color, and a column of measurements gets error bars:

.. code-block:: python

   runs.plot("time", "way", by="car").show()
   runs.plot("speed", kind="histogram").show()

For fits to columns, see :doc:`scientists_toolbox`.
