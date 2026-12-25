"""Equations of celestial mechanics: orbits, spaceflight, tides, and how orbits turn."""

from .equations import topic

__all__ = []

# ---- orbits ----

add = topic("orbits", {
    "a": "m: half of the long axis", "e": ": eccentricity", "r": "m: distance from the center",
    "M": "kg: mass of the center", "m": "kg: mass", "v": "m/s: speed", "T": "s: time for one orbit",
    "nu": "deg: angle from the closest point, seen from the center (true anomaly)",
    "E": "rad 0 to 6.283185307: eccentric anomaly", "h": "m^2/s: angular momentum for each kilogram",
    "r_p": "m: closest distance", "r_a": "m: farthest distance", "n": "rad/s: mean motion"})

add("orbit_equation", "r = a*(1 - e**2)/(1 + e*cos(nu))", "Kepler's first law: orbits are ellipses.",
    e=" 0 to 1: eccentricity")
add("conic_orbit", "r = h**2/(G*M)/(1 + e*cos(nu))", "Every orbit, also a parabola (e = 1) or hyperbola (e > 1).")
add("equal_areas", "A = h*t/2", "Kepler's second law: the line to the center covers equal areas in equal times.",
    A="m^2: area", t="s: time")
add("closest_distance", "r_p = a*(1 - e)", "The periapsis: for the sun the perihelion, for the Earth the perigee.")
add("farthest_distance", "r_a = a*(1 + e)", "The apoapsis: for the sun the aphelion, for the Earth the apogee.")
add("eccentricity_from_distances", "e = (r_a - r_p)/(r_a + r_p)", "The shape of an orbit from its two ends.")
add("speed_at_the_closest_point", "v = sqrt(G*M*(1 + e)/(a*(1 - e)))", "The highest speed on an orbit.",
    e=" 0 to 1: eccentricity")
add("angular_momentum_of_an_orbit", "h = sqrt(G*M*a*(1 - e**2))", "It stays the same all the way around.",
    e=" 0 to 1: eccentricity")
add("mean_motion", "n = sqrt(G*M/a**3)", "The average angular speed.")
add("keplers_equation", "M_a = E - e*sin(E)", "Where something is on its orbit after a time.",
    M_a="rad 0 to 6.283185307: mean anomaly, which goes up evenly with time", e=" 0 to 1: eccentricity")
add("mean_anomaly", "M_a = 2*pi*t/T", "The part of the period that went by, as an angle.",
    M_a="rad: mean anomaly", t="s: time since the closest point")
add("distance_from_eccentric_anomaly", "r = a*(1 - e*cos(E))", "The distance without the true anomaly.",
    e=" 0 to 1: eccentricity")
add("true_and_eccentric_anomaly", "tan(nu/2) = sqrt((1 + e)/(1 - e))*tan(E/2)",
    "From the angle seen from the middle of the ellipse to the one seen from the center.",
    e=" 0 to 1: eccentricity", E="rad 0 to 3.141592653589793: eccentric anomaly")
add("synodic_period", "1/S = 1/T_1 - 1/T_2", "How often a faster planet overtakes a slower one.",
    S="s: time from one meeting to the next", T_1="s: period of the inner planet", T_2="s: period of the outer planet")
add("binary_star_masses", "M_1 + M_2 = 4*pi**2*a**3/(G*T**2)", "Two stars weighed by their orbit.",
    M_1="kg: first mass", M_2="kg: second mass", a="m: half of the long axis of the orbit of one around the other")
add("radial_velocity_of_a_star", "K = (2*pi*G/T)**(1/3)*m*sin(i)/M**(2/3)",
    "How fast a star moves back and forth because of a light planet on a round orbit.",
    K="m/s: speed of the star along the line of sight", m="kg: mass of the planet", M="kg: mass of the star",
    i="deg 0 to 90: angle between the orbit and the plane of the sky")

# ---- spaceflight ----

add = topic("spaceflight", {
    "r_1": "m: radius of the first orbit", "r_2": "m: radius of the second orbit", "M": "kg: mass of the center",
    "Delta_v": "m/s: change of speed", "v": "m/s: speed", "v_inf": "m/s: speed far away", "t": "s: time",
    "r": "m: distance from the center"})

add("hohmann_first_burn", "Delta_v = sqrt(G*M/r_1)*(sqrt(2*r_2/(r_1 + r_2)) - 1)",
    "Leaves a round orbit for a larger one.")
add("hohmann_second_burn", "Delta_v = sqrt(G*M/r_2)*(1 - sqrt(2*r_1/(r_1 + r_2)))",
    "Arrives on the larger round orbit.")
add("hohmann_time", "t = pi*sqrt((r_1 + r_2)**3/(8*G*M))", "How long the way from one orbit to the other takes.")
add("plane_change", "Delta_v = 2*v*sin(i/2)", "Turns the plane of an orbit without changing its shape.",
    i="deg: angle between the planes")
add("hyperbolic_excess_speed", "v**2 = v_inf**2 + 2*G*M/r", "The speed near a planet, and what is left far away.")
add("flyby_angle", "sin(delta/2) = 1/(1 + r*v_inf**2/(G*M))",
    "How much a planet turns the path of a spacecraft that flies past.", delta="deg: angle it is turned by",
    r="m: closest distance from the center of the planet")
add("flyby_aim", "b = r*sqrt(1 + 2*G*M/(r*v_inf**2))",
    "How far to the side of a planet to aim, to pass it at a distance.", b="m: impact parameter",
    r="m: closest distance from the center of the planet")
add("specific_impulse", "v_ex = I_sp*g", "How good a rocket engine is, as a time.", v_ex="m/s: speed of the exhaust",
    I_sp="s: specific impulse")
add("staged_rocket", "Delta_v = v_1*ln(R_1) + v_2*ln(R_2)", "A rocket with two stages.",
    v_1="m/s: speed of the exhaust, first stage", v_2="m/s: speed of the exhaust, second stage",
    R_1=": mass before divided by after the first burn", R_2=": mass before divided by after the second burn")

# ---- tides and perturbations ----

add = topic("tides and perturbations", {
    "M": "kg: mass of the center", "m": "kg: mass", "r": "m: distance", "R": "m: radius of the center",
    "a": "m: half of the long axis", "e": " 0 to 1: eccentricity", "T": "s: time for one orbit"})

add("tidal_acceleration", "a_t = 2*G*M*d/r**3", "How differently gravity pulls on the near side and on the middle.",
    a_t="m/s^2: difference of the accelerations", M="kg: mass that raises the tide", d="m: distance from the middle",
    r="m: distance of the mass")
add("roche_limit", "d = R*(2*rho_M/rho_m)**(1/3)", "Closer than this, tides tear a solid moon apart.",
    d="m: distance from the center", rho_M="kg/m^3: density of the center", rho_m="kg/m^3: density of the moon")
add("roche_limit_of_a_liquid", "d = 2.44*R*(rho_M/rho_m)**(1/3)", "The same for a moon that isn't stiff.",
    d="m: distance from the center", rho_M="kg/m^3: density of the center", rho_m="kg/m^3: density of the moon")
add("hill_radius", "r_H = a*(1 - e)*(m/(3*M))**(1/3)", "How far away a planet can keep its moons.",
    r_H="m: radius of the Hill sphere", m="kg: mass of the planet")
add("sphere_of_influence", "r_S = a*(m/M)**(2/5)", "Where a planet matters more to a spacecraft than the sun.",
    r_S="m: radius of the sphere", m="kg: mass of the planet", a="m: distance of the planet from the sun")
add("routh_criterion", "(M + m)**2 = 27*M*m", "The lightest center for which L4 and L5 are stable.",
    law=True)
add("node_precession", "omega_n = -3/2*J_2*(R/(a*(1 - e**2)))**2*sqrt(G*M/a**3)*cos(i)",
    "How fast the plane of an orbit turns because the planet is flattened.",
    omega_n="rad/s signed: angular velocity of the node", J_2=": flattening term, 0.0010826 for the Earth",
    R="m: radius of the planet at the equator", i="deg: angle between the orbit and the equator")
add("periapsis_precession", "omega_p = 3/4*J_2*(R/(a*(1 - e**2)))**2*sqrt(G*M/a**3)*(5*cos(i)**2 - 1)",
    "How fast the closest point moves on because the planet is flattened.",
    omega_p="rad/s signed: angular velocity of the closest point", J_2=": flattening term, 0.0010826 for the Earth",
    R="m: radius of the planet at the equator", i="deg: angle between the orbit and the equator")
add("relativistic_perihelion_shift", "Delta_phi = 6*pi*G*M/(c**2*a*(1 - e**2))",
    "How far the closest point moves on in each orbit, by general relativity.", Delta_phi="rad: angle")
add("virial_theorem", "2*K + U = 0", "The averages over a long time, for bodies held together by gravity.",
    K="J: average kinetic energy", U="J signed: average potential energy")
add("jeans_length", "L = c_s*sqrt(pi/(G*rho))", "A cloud larger than this falls together into stars.",
    L="m: size", c_s="m/s: speed of sound", rho="kg/m^3: density")
add("free_fall_time", "t = sqrt(3*pi/(32*G*rho))", "How long a cloud takes to fall together.", t="s: time",
    rho="kg/m^3: density")
