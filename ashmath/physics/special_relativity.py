"""Equations of special relativity: fast particles, rockets, collisions and light from moving things."""

from .equations import topic

__all__ = []

_FAST = {
    "v": "m/s: speed", "gamma": "1 to 1000000: Lorentz factor", "m": "kg: mass", "E": "J: total energy",
    "p": "kg m/s: momentum", "K": "J: kinetic energy", "M": "kg: mass of all together", "phi": ": rapidity",
    "tau": "s: time on board", "a": "m/s^2: acceleration that is felt on board", "q": "C: charge",
    "B": "T: magnetic field", "f": "Hz: frequency that is seen", "f_0": "Hz: frequency of the source"}

# ---- spacetime ----

add = topic("spacetime", _FAST)

add("spacetime_interval", "s2 = x**2 - (c*t)**2", "Everybody gets the same one. Below 0, something can go from one to the other.",
    s2="m^2 signed: interval squared", x="m signed: distance", t="s signed: time between them")
add("proper_time", "tau = sqrt(t**2 - (x/c)**2)", "The time on a clock that goes from one event to another.",
    tau="s: time on the clock", t="s: time between them", x="m: distance between them")
add("proper_length", "L = sqrt(x**2 - (c*t)**2)", "The distance of two events for whom they happen at the same time.",
    L="m: proper length", t="s: time between them", x="m: distance between them")
add("relativity_of_simultaneity", "Delta_t = v*x/(c**2*sqrt(1 - v**2/c**2))",
    "How far apart two things happen for a traveler, if they are at the same time for us.",
    Delta_t="s: time between them", x="m: distance between them")
add("rapidity", "phi = atanh(v/c)", "Rapidities along a line simply add up.")
add("lorentz_factor_from_rapidity", "gamma = cosh(phi)", "The same as an angle that isn't one.")
add("four_velocity_in_space", "u = v/sqrt(1 - v**2/c**2)", "The distance by the time on board. It has no limit.",
    u="m/s: distance on the map for each second on board")
add("velocity_addition_across", "u = u_1*sqrt(1 - v**2/c**2)/(1 + w*v/c**2)",
    "The part of a velocity at a right angle to the ship.", u="m/s: velocity across that we see",
    u_1="m/s: velocity across seen from the ship", w="m/s signed: velocity along the way of the ship, seen from it")
add("lorentz_transformation_of_electric_field", "E_1 = (E + v*B)/sqrt(1 - v**2/c**2)",
    "The field across the way for someone who moves with v, if v, E and B are at right angles.",
    E_1="V/m signed: electric field for them", E="V/m signed: electric field", B="T signed: magnetic field")
add("lorentz_transformation_of_magnetic_field", "B_1 = (B + v*E/c**2)/sqrt(1 - v**2/c**2)",
    "The other field, for the same directions.", B_1="T signed: magnetic field for them",
    E="V/m signed: electric field", B="T signed: magnetic field")

# ---- light from moving things ----

add = topic("light from moving things", _FAST)

add("relativistic_doppler_effect_at_an_angle", "f = f_0*sqrt(1 - v**2/c**2)/(1 - v/c*cos(theta))",
    "The frequency for any direction.", theta="deg: angle between the velocity and the way to us")
add("transverse_doppler_effect", "f = f_0*sqrt(1 - v**2/c**2)", "Light from something that moves past is redder.")
add("redshift", "z = (wavelength - wavelength_0)/wavelength_0", "How much longer the waves got.",
    z="signed: redshift", wavelength="m: wavelength that is seen", wavelength_0="m: wavelength of the source")
add("redshift_from_speed", "1 + z = sqrt((1 + v/c)/(1 - v/c))", "Light from something that flies away.",
    z=": redshift")
add("aberration_of_light", "cos(theta_1) = (cos(theta) + v/c)/(1 + v/c*cos(theta))",
    "If you move, all stars seem to come together ahead.", theta_1="deg: angle from the way ahead that you see",
    theta="deg: angle from the way ahead for someone at rest")
add("superluminal_motion", "u = v*sin(theta)/(1 - v/c*cos(theta))",
    "A jet that comes nearly toward us seems faster than light.", u="m/s: speed that it seems to have across the sky",
    theta="deg: angle between the jet and the way to us")
add("doppler_boosting", "S = S_0*(sqrt(1 - v**2/c**2)/(1 - v/c*cos(theta)))**(3 + k)",
    "A jet toward us is much brighter.", S="W/m^2: brightness that is seen", S_0="W/m^2: brightness if it were at rest",
    theta="deg: angle between the jet and the way to us", k="0 to 3: spectral index, about 0.7")
add("force_of_light_on_a_moving_mirror", "F = 2*P/c*(1 - v/c)/(1 + v/c)", "How a laser pushes a light sail.",
    F="N: force", P="W: power of the light")

# ---- fast particles ----

add = topic("fast particles", _FAST)

add("speed_from_momentum", "v = p*c**2/E", "Also for light.")
add("lorentz_factor_from_energy", "gamma = E/(m*c**2)", "How many times the energy at rest.")
add("momentum_from_kinetic_energy", "p*c = sqrt(K**2 + 2*K*m*c**2)", "Without the speed in between.")
add("relativistic_force_along", "F = gamma**3*m*a", "It gets ever harder to speed something up.",
    F="N: force along the way", a="m/s^2: acceleration")
add("relativistic_force_across", "F = gamma*m*a", "It is easier to turn it.", F="N: force across the way",
    a="m/s^2: acceleration")
add("relativistic_gyroradius", "r = p/(q*B)", "The circles of fast charges in a magnetic field.", r="m: radius")
add("speed_after_a_voltage", "v = c*sqrt(1 - 1/(1 + q*V/(m*c**2))**2)", "How fast a voltage makes a charge.",
    V="V: voltage")
add("invariant_mass_of_two", "(M*c**2)**2 = (E_1 + E_2)**2 - (p*c)**2", "What a collision can turn into new particles.",
    E_1="J: first energy", E_2="J: second energy", p="kg m/s: momentum of both together")
add("energy_in_a_collider", "E = 2*E_1", "Two equal beams that meet head-on.", E="J: energy in the center of mass",
    E_1="J: energy of each particle")
add("energy_on_a_fixed_target", "E = sqrt((m*c**2)**2 + (m_2*c**2)**2 + 2*E_1*m_2*c**2)",
    "Most of the energy is lost to the motion of the center of mass.", E="J: energy in the center of mass",
    E_1="J: energy of the particle that comes", m="kg: its mass", m_2="kg: mass of the one at rest")
add("threshold_energy", "K = ((M*c)**2 - ((m + m_2)*c)**2)/(2*m_2)",
    "The least energy that makes new particles.", K="J: kinetic energy of the particle that comes", m="kg: its mass",
    m_2="kg: mass of the one at rest", M="kg: mass of all particles afterwards")
add("two_body_decay", "E_1 = (M**2 + m_1**2 - m_2**2)*c**2/(2*M)", "The energy of one of two parts.",
    E_1="J: total energy of the first part", M="kg: mass of what falls apart", m_1="kg: mass of the first part",
    m_2="kg: mass of the second part")
add("decay_length", "L = gamma*v*tau", "How far a particle gets before it falls apart.", L="m: distance",
    tau="s: mean lifetime at rest")
add("cherenkov_angle", "cos(theta) = c/(n*v)", "Something faster than the light in water shines blue.",
    theta="deg 0 to 90: angle of the light", n="1 to 3: refractive index")
add("synchrotron_power", "P = q**2*c*gamma**4*(v/c)**4/(6*pi*epsilon_0*r**2)",
    "Fast charges on a circle lose energy as light.", P="W: power", r="m: radius of the circle")
add("inverse_compton_scattering", "E_2 = 4*gamma**2*E_1", "The greatest energy that a fast electron gives to light.",
    E_1="J: energy of the photon before", E_2="J: energy of the photon after")
add("thomas_precession", "omega_T = (gamma - 1)*omega", "The spin of something on a circle turns the other way.",
    omega_T="rad/s: angular velocity of the spin", omega="rad/s: angular velocity on the circle")

# ---- rockets ----

add = topic("relativistic rockets", _FAST)

add("rocket_speed", "v = c*tanh(a*tau/c)", "The speed of a rocket that always pushes as hard.")
add("rocket_distance", "x = c**2/a*(cosh(a*tau/c) - 1)", "How far it gets.", x="m: distance seen from earth")
add("rocket_time_on_earth", "t = c/a*sinh(a*tau/c)", "The time that passes on earth.", t="s: time on earth")
add("rocket_time_on_board", "tau = c/a*acosh(1 + a*x/c**2)", "The time to get to something, without stopping there.",
    x="m: distance seen from earth")
add("relativistic_rocket_equation", "v = c*tanh(v_e/c*ln(m_0/m_1))", "How fast the fuel makes a rocket.",
    v_e="m/s: speed of the exhaust", m_0="kg: mass with the fuel", m_1="kg: mass without it")
add("rindler_horizon", "x = c**2/a", "Light from further behind never reaches the rocket.",
    x="m: distance behind the rocket")
add("unruh_temperature", "T = hbar*a/(2*pi*c*k_B)", "Who speeds up sees warm light in empty space.",
    T="K: temperature")
