Stochastic processes
====================

.. currentmodule:: ashmath

The page about :doc:`probability <probability>` is about one random number, or a few. Here a random thing goes on in time: the weather, a queue, a family, a
particle in water. If the chances are fractions, most answers are exact fractions too.

From one state to the next
--------------------------

In a `MarkovChain`, the next state depends only on where it is now. Tomorrow's weather, if today's is all you need to know:

>>> weather = MarkovChain({"sun": {"sun": "0.8", "rain": "0.2"}, "rain": {"sun": "0.4", "rain": "0.6"}})
>>> weather.after(2, "sun")
{'sun': Fraction(18, 25), 'rain': Fraction(7, 25)}
>>> weather.stationary()                    # in the long run
{'sun': Fraction(2, 3), 'rain': Fraction(1, 3)}

How long does it take to get somewhere, and where does it end? A player with 3 coins bets one at a time until there are 10 or none:

>>> game = MarkovChain.gamblers_ruin(10)
>>> game.absorption_chances(3)
{0: Fraction(7, 10), 10: Fraction(3, 10)}
>>> game.hitting_times([0, 10])[3]
Fraction(21, 1)

The game is fair: on average, the player has as many coins later as now. That is a martingale:

>>> game.is_martingale(lambda coins: coins)
True

`optimal_stopping` finds out when to stop. You throw a die and get as much as it shows, or pay 1 to throw again:

>>> die = MarkovChain([["1/6"]*6]*6, range(1, 7))
>>> optimal_stopping(die, lambda k: k, cost=1)
<stop at 3, 4, 5, 6>

At any time
-----------

A `MarkovProcess` can jump at any time, and you give the rates. A machine breaks twice a year, and a repair takes a twentieth of a year:

>>> machine = MarkovProcess({"works": {"broken": 2}, "broken": {"works": 20}})
>>> machine.stationary()
{'works': Fraction(10, 11), 'broken': Fraction(1, 11)}

A `BirthDeathProcess` counts something that goes up and down by one, such as animals. It may have infinitely many states:

>>> BirthDeathProcess(lambda n: 3*n, lambda n: n).extinction_chance(2)
Num('0.11111111111111111111111111111111111111111111111111')

Waiting
-------

Four customers an hour come to a `Queue` where five could be served. That sounds fine, but on average each spends an hour there:

>>> shop = Queue(4, 5)
>>> shop.customers, shop.time
(Fraction(4, 1), Fraction(1, 1))
>>> float(Queue(4, 5, servers=2).time)      # with a second server
0.23809523809523808

Things that happen at random times, with a rate, are a `PoissonProcess`. The rate can change with the time:

>>> visitors = PoissonProcess(lambda t: 2*t)
>>> visitors.count(0, 5)
<random variable: poisson(25)>

A `RenewalProcess` has any random time from one to the next. It explains why you wait so long for the bus. These come every 10 minutes on average, but the gaps are 2 or 18 minutes:

>>> bus = RenewalProcess(RandomVariable({2: "0.5", 18: "0.5"}))
>>> bus.wait_from_now()
Num('8.2')

Families and walks
------------------

Does a family name die out? In a `BranchingProcess` everyone has a random number of children:

>>> BranchingProcess({0: "1/4", 1: "1/4", 2: "1/2"}).extinction_chance()
Num('0.5')

A `RandomWalk` goes to the left or to the right at each step. On a line and in a plane it always comes home, but not in space:

>>> [round(lattice_return_chance(d), 6) for d in (1, 2, 3)]
[Num('1'), Num('1'), Num('0.340537')]

At a roulette table, the chance to win 10 before you lose 10 is not a half, and it is worse if you play for longer:

>>> roulette = RandomWalk({1: "18/37", -1: "19/37"})
>>> [f"{float(roulette.chance_before(n, -n)):.3}" for n in (1, 10, 100)]
['0.486', '0.368', '0.00447']

Random curves
-------------

`BrownianMotion` is a random walk with tiny steps, all the time. The largest value, the time to get to a place, and more have formulas:

>>> W = BrownianMotion()
>>> W.at(4)
<random variable: normal(0, 2)>
>>> W.chance_before(1, -3), W.time_between(1, -3)
(Num('0.75'), Num('3'))
>>> probability(W.maximum(1) < 1)
Num('0.68268949213708589717046509126407584495582593345321')

The page about :doc:`Itô calculus <stochastic_calculus>` goes on from here.

A `GaussianProcess` is any random curve whose values are normal together. If you know a few points of it, it tells what lies between them, and how sure that is:

>>> curve = GaussianProcess.smooth(1).given([0, 1, 3], [1, 2, 0])
>>> [f"{curve.mean(t):.3} +- {curve.sd(t):.2}" for t in (0, "0.5", 2)]
['1 +- 0', '1.66 +- 0.17', '1.14 +- 0.54']

What you can't see
------------------

In a `HiddenMarkovModel` you see only signals. Someone comes in with an umbrella or without. What was the weather?

>>> model = HiddenMarkovModel({"sun": {"sun": "0.7", "rain": "0.3"}, "rain": {"sun": "0.3", "rain": "0.7"}},
...                           {"sun": {"umbrella": "0.2", "none": "0.8"}, "rain": {"umbrella": "0.9", "none": "0.1"}})
>>> model.most_likely_path(["umbrella", "umbrella", "none", "umbrella"])
['rain', 'rain', 'sun', 'rain']

If you don't know the chances, ``.fit`` learns them from the signals.

Random paths
------------

Nearly everything here has ``.simulate``, which gives a path that you can draw. With a seed it is always the same:

>>> weather.simulate("sun", 6, seed=1)
['sun', 'rain', 'rain', 'sun', 'sun', 'sun', 'sun']

What to watch out for
---------------------

- Give chances as fractions or texts such as ``"0.1"`` or ``"1/3"``, not as ``1/3``, which is a float and only close to a third.
- `MarkovChain` solves its equations exactly. That is made for up to about a hundred states.
- A name such as ``shop.time`` without brackets is a number that doesn't need anything more. ``shop.chance(3)`` needs an input.
