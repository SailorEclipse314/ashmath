"""What options are worth."""

from ..core.float_functions import erfc as _erfc, exp as _exp, log as _log, sqrt as _root
from ..core.functions import exp, ln, sqrt
from ..core.num import Num
from ..statistics.distributions import normal_cdf, normal_pdf
from ..stochastic_processes.chances import _count_of, _Digits, _positive_number
from .early_exercise import ExerciseBoundary, extra_value, perpetual_exercise

__all__ = ["black_scholes", "OptionPrice", "implied_volatility", "american_option"]


class OptionPrice:
    """The value of an option, and how it changes when something else changes (the "Greeks"), as black_scholes gives it.

    Parameters
    ----------
    value : Num
        What the option is worth.
    delta : Num
        How much the value changes with the price of the stock.
    gamma : Num
        How much delta changes with it.
    vega : Num
        How much the value changes with the volatility.
    theta : Num
        How much the value changes while the time passes.
    rho : Num
        How much the value changes with the interest rate.

    See Also
    --------
    black_scholes : Makes it.

    Examples
    --------
    >>> option = black_scholes(100, 100, 1, "0.05", "0.2")
    >>> round(option.delta, 6), round(option.vega, 6)
    (0.636831, 37.524035)
    """

    def __init__(self, value, delta, gamma, vega, theta, rho):
        self.value, self.delta, self.gamma, self.vega, self.theta, self.rho = value, delta, gamma, vega, theta, rho

    def __repr__(self):
        return f"<option worth {float(self.value):.6g}, delta {float(self.delta):.4g}>"


def _kind(kind):
    if kind not in ("call", "put"):
        raise ValueError('kind must be "call" or "put"')
    return 1 if kind == "call" else -1


def black_scholes(price, strike, time, rate, volatility, kind="call", dividend=0):
    """What an option is worth that can be used at one time only, by the formula of Black and Scholes.

    Parameters
    ----------
    price : number
        The price of the stock now.
    strike : number
        For how much you may buy or sell it with the option.
    time : number
        How long until then, usually in years.
    rate : number
        The interest rate, 0.05 for 5% a year, with interest paid all the time.
    volatility : number
        How much the price moves: the standard deviation of ln(price) in a year.
    kind : str, optional
        "call" if you may buy, "put" if you may sell.
    dividend : number, optional
        What the stock pays, as a rate.

    Returns
    -------
    OptionPrice
        .value, and .delta, .gamma, .vega, .theta and .rho, which say how it changes.

    Raises
    ------
    ValueError
        If a price, the time or the volatility isn't above 0, or kind isn't known.

    See Also
    --------
    implied_volatility : The other way around.
    american_option : If you can use it at any time.
    ItoProcess.geometric : The model of the stock.

    Notes
    -----
    The price of the stock is a geometric Brownian motion. The value is what the option pays on average, if the stock grew at the interest rate, times
    exp(-rate*time). How fast the stock really grows doesn't matter.

    Real prices have larger jumps than this model, so it is no advice for real money.

    Examples
    --------
    >>> black_scholes(100, 100, 1, "0.05", "0.2")
    <option worth 10.4506, delta 0.6368>

    A call minus a put is the stock minus what the strike is worth today:

    >>> call, put = (black_scholes(100, 90, 1, "0.05", "0.2", kind).value for kind in ("call", "put"))
    >>> round(call - put, 40) == round(100 - 90*exp(Num("-0.05")), 40)
    True
    """
    sign = _kind(kind)
    S, K = _positive_number(price, "the price"), _positive_number(strike, "the strike")
    T, s, r, q = _positive_number(time, "the time"), _positive_number(volatility, "the volatility"), Num(rate), Num(dividend)
    with _Digits():
        size = s * sqrt(T)
        d1 = (ln(S / K) + (r - q + s * s / 2) * T) / size
        d2 = d1 - size
        stock, cash = exp(-q * T), K * exp(-r * T)
        n1, n2, bell = normal_cdf(sign * d1), normal_cdf(sign * d2), normal_pdf(d1)
        out = [sign * (S * stock * n1 - cash * n2), sign * stock * n1, stock * bell / (S * size), S * stock * bell * sqrt(T),
               -S * stock * bell * s / (2 * sqrt(T)) - sign * r * cash * n2 + sign * q * S * stock * n1, sign * T * cash * n2]
    return OptionPrice(*[v + 0 for v in out])


def implied_volatility(value, price, strike, time, rate, kind="call", dividend=0):
    """The volatility at which the formula of Black and Scholes gives this value.

    Parameters
    ----------
    value : number
        What the option costs.
    price, strike, time, rate, kind, dividend
        As in `black_scholes`.

    Returns
    -------
    Num
        The volatility.

    Raises
    ------
    ValueError
        If no volatility gives this value.

    See Also
    --------
    black_scholes : The value from the volatility.

    Notes
    -----
    If the model were right, it would be the same for all strikes. In real markets it isn't: a curve of it over the strike looks like a smile.

    Examples
    --------
    >>> implied_volatility(12, 100, 100, 1, "0.05")
    0.24111689368216441635262629818152099128804657374427
    """
    sign, value, S, K = _kind(kind), Num(value), _positive_number(price, "the price"), _positive_number(strike, "the strike")
    T, r, q = _positive_number(time, "the time"), Num(rate), Num(dividend)
    with _Digits():
        stock, cash = S * exp(-q * T), K * exp(-r * T)
        low, high = max(sign * (stock - cash), Num(0)), stock if sign > 0 else cash
        if not low < value < high:
            raise ValueError(f"no volatility gives this: the value must be between {low:.6} and {high:.6}")
        # From where the curve bends the other way, Newton's method never goes too far.
        x = sqrt(2 * abs(ln(stock / cash)) / T) or sqrt(2 * Num.pi() / T) * value / stock
        small = Num(10) ** (5 - Num.precision)
        for _ in range(300):
            option = black_scholes(S, K, T, r, x, kind, q)
            if not option.vega:
                break
            step = (option.value - value) / option.vega
            x = x - step if step < x else x / 2
            if abs(step) < small * x:
                return _rounded(x)
    raise ArithmeticError("the value is too close to an end, so the volatility can't be found")


def _rounded(x):
    Num.precision -= 15
    try:
        return x + 0
    finally:
        Num.precision += 15


def american_option(price, strike, time, rate, volatility, kind="put", dividend=0, steps=1000):
    """What an option is worth that you can use at any time until the end.

    Parameters
    ----------
    price, strike, time, rate, volatility, dividend
        As in `black_scholes`.
    kind : str, optional
        "put" if you may sell, "call" if you may buy.
    steps : int, optional
        Only for a dividend below a rate that isn't above 0: in how many steps the time is divided there.

    Returns
    -------
    Num
        The value.

    Raises
    ------
    ValueError
        If a price, the time or the volatility isn't above 0, or kind isn't known.
    ArithmeticError
        If so many digits can't be reached.

    See Also
    --------
    black_scholes : If it can only be used at the end.
    optimal_stopping : When to stop in general.

    Notes
    -----
    At each time there is a price at which one should use the option. An integral equation gives it (Kim, 1990), and the value of the option is that of
    black_scholes plus an integral over what one gains by using it early. 50 digits take 2 to 20 seconds, and 15 digits less than a second.

    A call on a stock without dividends is never used before the end, so it is worth the same as with black_scholes.

    With a dividend below a rate that isn't above 0 there can be two such prices at the same time. Then the price goes up or down by a factor in each of the steps
    (Cox, Ross and Rubinstein), and the value has about 5 digits.

    Examples
    --------
    >>> Num.precision = 10
    >>> american_option(100, 100, 1, "0.05", "0.2")
    6.090370591
    >>> Num.precision = 50
    >>> black_scholes(100, 100, 1, "0.05", "0.2", "put")
    <option worth 5.57353, delta -0.3632>
    """
    sign = _kind(kind)
    S, K = _positive_number(price, "the price"), _positive_number(strike, "the strike")
    T, s, r, q = _positive_number(time, "the time"), _positive_number(volatility, "the volatility"), Num(rate), Num(dividend)
    steps = _count_of(steps, "steps", 10)
    if sign > 0:                                         # a call is a put with everything the other way round
        S, K, r, q = K, S, q, r
    if r <= 0 and q < r:
        return Num(f"{_by_tree(*map(float, (S, K, T, s, r, q)), steps):.5g}")
    with _Digits():
        value = black_scholes(S, K, T, r, s, "put", q).value
        if r > 0:
            value = _with_early_use(value, S, K, T, r, s, q)
    return value + 0


def _with_early_use(value, S, K, T, r, s, q):
    """The value of an American put, from that of a European one. r is above 0. Num.precision is 15 more than is needed."""
    if S <= perpetual_exercise(K, r, s, q):              # it should be used now even if there was no end
        return K - S
    boundary = ExerciseBoundary(K, T, r, s, q, Num.precision - 11)
    if S <= boundary.price():
        return K - S
    return value + extra_value(boundary, S)


def _by_tree(S, K, T, s, r, q, steps):
    """The value of an American put with floats, by two trees."""
    def tree(n):
        h = T / n
        up = _exp(s * _root(h))
        p = (_exp((r - q) * h) - 1 / up) / (up - 1 / up)
        if not 0 < p < 1:
            raise ValueError("the rate is too large for so few steps. Take more")
        a, b = _exp(-r * h) * p, _exp(-r * h) * (1 - p)
        prices = [S * up**k for k in range(-n, n + 1)]
        size, stock, cash = s * _root(h), _exp(-q * h), K * _exp(-r * h)
        values = []
        for x in prices[1:-1:2]:                         # one step before the end, with the formula of Black and Scholes
            d = (_log(x / K) + (r - q + s * s / 2) * h) / size
            wait = (cash * _erfc((d - size) / _root(2)) - x * stock * _erfc(d / _root(2))) / 2
            values.append(max(wait, K - x))
        for m in range(n - 2, -1, -1):
            now = prices[n - m:n + m + 1:2]
            values = [max(a * v + b * u, K - x) for u, v, x in zip(values, values[1:], now)]
        return values[0]
    half = steps // 2
    return 2 * tree(2 * half) - tree(half)               # the error is about 1/steps, and goes away like this
