"""Equations of analytical mechanics: Lagrange, Hamilton, small swings, rigid bodies and turning frames."""

from .equations import topic

__all__ = []

# ---- analytical mechanics ----

add = topic("analytical mechanics", {
    "L": "J signed: Lagrangian", "T": "J: kinetic energy", "V": "J signed: potential energy",
    "H": "J signed: Hamiltonian", "q": ": a coordinate", "p": ": its momentum", "t": "s: time",
    "S": "J s signed: action", "m": "kg: mass", "r": "m: distance from the center",
    "l": "kg m^2/s: angular momentum", "E": "J signed: energy"})

add("lagrangian", "L = T - V", "Kinetic energy minus potential energy.")
add("euler_lagrange_equation", "derivative(dL_dv)(t) - dL_dq = 0",
    "The motion of every system without friction, in any coordinates. The class Lagrangian works it out.",
    law=True, dL_dv=": derivative of L by the velocity q'", dL_dq=": derivative of L by the coordinate q")
add("stationary_action", "S = integral(t_1, t_2, L)",
    "Of all ways from one place to another, the real one makes the action smallest, or at least stationary.",
    law=True, t_1="s: start", t_2="s: end")
add("generalized_momentum", "p = partial(L, v)", "The momentum that goes with a coordinate.", law=True,
    v=": velocity q'")
add("dalemberts_principle", "(F - m*a)*delta_r = 0",
    "Forces that only hold a constraint do no work for small moves that obey it. Summed over all parts.",
    law=True, F="N signed: force, without those of constraints", a="m/s^2 signed: acceleration",
    delta_r="m signed: a small move")
add("hamiltonian_from_lagrangian", "H = p*v - L", "The Legendre transform, summed over all coordinates.",
    p="kg m/s signed: momentum", v="m/s signed: velocity")
add("hamiltonian_of_a_particle", "H = p**2/(2*m) + V", "Kinetic plus potential energy, with the momentum.",
    p="kg m/s: momentum")
add("hamiltons_equation_for_the_coordinate", "derivative(q)(t) = partial(H, p)",
    "How fast a coordinate changes.", law=True)
add("hamiltons_equation_for_the_momentum", "derivative(p)(t) = -partial(H, q)",
    "How fast a momentum changes.", law=True)
add("poisson_bracket_equation_of_motion", "derivative(f)(t) = poisson_bracket(f, H) + partial(f, t)",
    "How fast anything changes along the motion. What has 0 here is conserved.", law=True,
    f=": a function of q, p and t")
add("hamilton_jacobi_equation", "H(q, partial(S, q)) + partial(S, t) = 0",
    "One equation for the action that holds the whole motion.", law=True)
add("noethers_theorem", "Q = p*delta_q",
    "If L stays the same when q moves by delta_q, then Q is conserved. Summed over all coordinates.", law=True,
    Q=": what is conserved", delta_q=": how q moves")
add("liouvilles_theorem", "derivative(rho)(t) = 0",
    "A cloud of systems keeps its density in the space of coordinates and momenta.", law=True,
    rho=": density along the motion")
add("action_variable", "J = integral(p)/(2*pi)",
    "The area of a closed path in the plane of q and p, divided by 2 pi. It hardly changes if the system is changed "
    "slowly.", law=True, J="J s: action variable")
add("frequency_from_the_action", "omega = derivative(H)(J)", "The angular frequency of any swing.", law=True,
    omega="rad/s: angular frequency", J="J s: action variable")
add("rayleigh_dissipation", "F = c*v**2/2", "Half of the energy that friction takes per second.",
    F="W: Rayleigh's function", c="kg/s: friction for each unit of speed", v="m/s: speed")
add("effective_potential", "V_eff = V + l**2/(2*m*r**2)",
    "Turns the motion around a center into one along a line.", V_eff="J signed: effective potential energy")
add("radial_energy", "E = m*v_r**2/2 + l**2/(2*m*r**2) + V",
    "The energy of a motion around a center.", v_r="m/s: speed away from the center")
add("reduced_mass", "mu = m_1*m_2/(m_1 + m_2)", "Turns two bodies into one that moves around a fixed center.",
    mu="kg: reduced mass", m_1="kg: first mass", m_2="kg: second mass")
add("binet_equation", "derivative(u, 2)(phi) + u = -m*F/(l**2*u**2)",
    "The shape of the orbit for any force toward a center, with u = 1/r.", law=True, u="1/m: 1 divided by the distance",
    phi="rad: angle", F="N signed: force away from the center")
add("coulomb_scattering", "b = K/(2*E)/tan(theta/2)",
    "How closely a charge must aim to be turned by an angle, by the force K/r^2.",
    b="m: impact parameter", K="N m^2: strength of the force", E="J: energy", theta="deg: angle it is turned by")
add("rutherford_cross_section", "D = (K/(4*E))**2/sin(theta/2)**4",
    "The area for each steradian that turns particles by an angle, for the force K/r^2.",
    D="m^2: area for each steradian", K="N m^2: strength of the force", E="J: energy",
    theta="deg: angle they are turned by")
add("normal_modes_of_two_masses", "omega = sqrt((k + 2*k_c)/m)",
    "Two equal masses on springs, joined by a third spring, that swing against each other. Together they swing as if "
    "k_c were 0.", omega="rad/s: angular frequency", k="N/m: spring constant of the outer springs",
    k_c="N/m: spring constant of the one between them")

# ---- rigid bodies and turning frames ----

add = topic("rigid bodies", {
    "I": "kg m^2: moment of inertia", "I_1": "kg m^2: first moment of inertia",
    "I_2": "kg m^2: second moment of inertia", "I_3": "kg m^2: third moment of inertia",
    "omega_1": "rad/s signed: angular velocity around the first axis",
    "omega_2": "rad/s signed: angular velocity around the second axis",
    "omega_3": "rad/s signed: angular velocity around the third axis",
    "tau_1": "N m signed: torque around the first axis", "alpha_1": "rad/s^2 signed: angular acceleration around the first axis",
    "Omega": "rad/s signed: angular velocity of the frame", "m": "kg: mass",
    "h": "m: from the tip to the center of mass", "v": "m/s: speed in the frame", "r": "m: distance from the axis"})

add("eulers_equation", "tau_1 = I_1*alpha_1 - (I_2 - I_3)*omega_2*omega_3",
    "How a rigid body turns, in its own axes. The other two follow by going around 1, 2, 3.")
add("energy_of_rotation", "T = (I_1*omega_1**2 + I_2*omega_2**2 + I_3*omega_3**2)/2",
    "The energy of a body that turns around any axis.", T="J: kinetic energy")
add("size_of_the_angular_momentum", "L = sqrt((I_1*omega_1)**2 + (I_2*omega_2)**2 + (I_3*omega_3)**2)",
    "The angular momentum of a body that turns around any axis.", L="kg m^2/s: angular momentum")
add("free_precession", "Omega = (I_3 - I_1)/I_1*omega_3",
    "How fast the axis of a round body wobbles, seen from the body, if no torque acts.",
    Omega="rad/s signed: angular velocity of the wobble")
add("perpendicular_axis_theorem", "I_3 = I_1 + I_2", "For flat things, where the third axis stands on them.")
add("sleeping_top", "omega_3 = 2*sqrt(I_1*m*g*h)/I_3",
    "The slowest spin with which a top stands upright.", omega_3="rad/s: angular speed", m="kg: mass of the top")
add("steady_precession", "I_3*omega_3*Omega - I_1*Omega**2*cos(theta) = m*g*h",
    "A top that goes around evenly. There is a slow way and a fast one.", omega_3="rad/s: spin around its own axis",
    Omega="rad/s: angular speed of the precession", theta="deg: angle from upright", m="kg: mass of the top")
add("centrifugal_force", "F = m*Omega**2*r", "Pushes things outward in a frame that turns.", F="N: force",
    Omega="rad/s: angular speed of the frame")
add("coriolis_force", "F = 2*m*Omega*v*sin(theta)", "Pushes moving things to the side in a frame that turns.",
    F="N: force", Omega="rad/s: angular speed of the frame", theta="deg: angle between the velocity and the axis")
add("euler_force", "F = m*alpha*r", "Pushes things in a frame that turns faster and faster.", F="N signed: force",
    alpha="rad/s^2 signed: angular acceleration of the frame")
add("acceleration_in_a_turning_frame",
    "a = a_0 - 2*cross(Omega, v) - cross(Omega, cross(Omega, r)) - cross(alpha, r)",
    "The acceleration that someone sees who turns along.", law=True, a="m/s^2: acceleration in the frame",
    a_0="m/s^2: true acceleration", alpha="rad/s^2: angular acceleration of the frame")
add("foucault_pendulum", "T = T_day/sin(phi)", "The time in which the swings of a pendulum turn around once.",
    T="s: time for one turn", T_day="s: time in which the Earth turns once", phi="deg 0 to 90: latitude")
add("coriolis_deflection", "d = Omega*g*t**3*cos(phi)/3", "How far to the east a falling thing lands.",
    d="m: distance to the east", Omega="rad/s: angular speed of the Earth", t="s: time of the fall",
    phi="deg 0 to 90: latitude")
