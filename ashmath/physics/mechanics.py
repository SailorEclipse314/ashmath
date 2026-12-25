"""Equations of mechanics: motion, forces, energy, momentum, rotation and gravity."""

from .equations import topic

__all__ = []

# ---- motion ----

add = topic("motion", {
    "x": "m signed: position", "x_0": "m signed: position at the start",
    "Delta_x": "m signed: displacement", "Delta_t": "s: time that passes", "t": "s: time",
    "v": "m/s signed: velocity", "v_0": "m/s signed: velocity at the start",
    "v_avg": "m/s signed: average velocity", "Delta_v": "m/s signed: change of velocity",
    "a": "m/s^2 signed: acceleration", "theta": "deg 0 to 90: angle above the horizontal",
    "r": "m: radius of the circle", "T": "s: time for one turn", "omega": "rad/s: angular speed"})

add("average_speed", "v = d/t", "The distance traveled divided by the time.",
    v="m/s: average speed", d="m: distance")
add("average_velocity", "v_avg = Delta_x/Delta_t", "The displacement divided by the time.")
add("average_acceleration", "a = Delta_v/Delta_t", "The change of velocity divided by the time.")
add("velocity_with_constant_acceleration", "v = v_0 + a*t",
    "The velocity after a time, when the acceleration stays the same.")
add("position_with_constant_acceleration", "x = x_0 + v_0*t + a*t**2/2",
    "The position after a time, when the acceleration stays the same.")
add("velocity_from_displacement", "v**2 = v_0**2 + 2*a*Delta_x",
    "Velocity and displacement without the time, when the acceleration stays the same.")
add("position_from_average_velocity", "x = x_0 + (v_0 + v)*t/2",
    "The position when the acceleration stays the same, without the acceleration itself.")
add("free_fall_distance", "h = g*t**2/2", "How far something falls from rest in a time.",
    h="m: distance fallen")
add("free_fall_speed", "v = sqrt(2*g*h)", "The speed after falling from rest.",
    v="m/s: speed", h="m: distance fallen")
add("projectile_horizontal_position", "x = v_0*cos(theta)*t",
    "How far a thrown object has moved sideways, without air.", x="m: horizontal distance",
    v_0="m/s: speed at the start")
add("projectile_height", "y = y_0 + v_0*sin(theta)*t - g*t**2/2",
    "The height of a thrown object after a time, without air.", y="m signed: height",
    y_0="m signed: height at the start", v_0="m/s: speed at the start")
add("projectile_vertical_velocity", "v_y = v_0*sin(theta) - g*t",
    "The upward velocity of a thrown object after a time.", v_y="m/s signed: upward velocity",
    v_0="m/s: speed at the start")
add("projectile_path", "y = x*tan(theta) - g*x**2/(2*v_0**2*cos(theta)**2)",
    "The parabola that a thrown object follows.", x="m: horizontal distance",
    y="m signed: height above the start", v_0="m/s: speed at the start")
add("projectile_range", "R = v_0**2*sin(2*theta)/g",
    "How far a thrown object lands, at the height it started from.", R="m: range",
    v_0="m/s: speed at the start")
add("projectile_maximum_height", "H = v_0**2*sin(theta)**2/(2*g)",
    "How high a thrown object gets above its start.", H="m: greatest height",
    v_0="m/s: speed at the start")
add("projectile_flight_time", "t = 2*v_0*sin(theta)/g",
    "How long a thrown object flies until it is back at the height it started from.",
    v_0="m/s: speed at the start")
add("relative_velocity", "v_AC = v_AB + v_BC",
    "The velocity of A seen from C, along a line, when A moves in B.",
    v_AC="m/s signed: velocity of A seen from C", v_AB="m/s signed: velocity of A seen from B",
    v_BC="m/s signed: velocity of B seen from C")
add("speed_from_components", "v = sqrt(v_x**2 + v_y**2)", "The length of a velocity vector.",
    v="m/s: speed", v_x="m/s signed: horizontal velocity", v_y="m/s signed: vertical velocity")
add("centripetal_acceleration", "a_c = v**2/r", "The acceleration toward the center of a circle.",
    a_c="m/s^2: centripetal acceleration", v="m/s: speed")
add("centripetal_acceleration_from_angular_speed", "a_c = omega**2*r",
    "The acceleration toward the center of a circle, from the angular speed.",
    a_c="m/s^2: centripetal acceleration")
add("circular_motion_speed", "v = 2*pi*r/T", "The speed of something that goes around a circle.",
    v="m/s: speed")
add("velocity_definition", "v = derivative(x)(t)", "Velocity is how fast the position changes.",
    law=True)
add("acceleration_definition", "a = derivative(v)(t)",
    "Acceleration is how fast the velocity changes.", law=True)

# ---- forces ----

add = topic("forces", {
    "F": "N: force", "F_net": "N signed: total force", "m": "kg: mass",
    "a": "m/s^2 signed: acceleration", "N": "N: normal force", "v": "m/s: speed", "r": "m: radius",
    "theta": "deg 0 to 90: angle of the slope", "mu_s": ": coefficient of static friction",
    "mu_k": ": coefficient of kinetic friction", "m_1": "kg: first mass", "m_2": "kg: second mass"})

add("newtons_second_law", "F_net = m*a", "The total force gives a mass its acceleration.")
add("newtons_third_law", "F_AB = -F_BA", "Every force has an equal and opposite one.",
    F_AB="N signed: force of A on B", F_BA="N signed: force of B on A")
add("weight", "W = m*g", "The force of gravity on a mass near the ground.", W="N: weight")
add("apparent_weight", "N = m*(g + a)", "What a scale shows in an elevator.",
    N="N: force of the floor", a="m/s^2 signed: upward acceleration")
add("kinetic_friction", "f_k = mu_k*N", "The friction between things that slide.",
    f_k="N: friction")
add("maximum_static_friction", "f_s = mu_s*N", "The largest friction before something slides.",
    f_s="N: largest static friction")
add("normal_force_on_a_slope", "N = m*g*cos(theta)", "How hard a slope pushes back.")
add("gravity_along_a_slope", "F = m*g*sin(theta)", "The part of the weight that pulls down a slope.",
    F="N: force down the slope")
add("sliding_down_a_slope", "a = g*(sin(theta) - mu_k*cos(theta))",
    "The acceleration of something that slides down a slope with friction.",
    a="m/s^2 signed: acceleration down the slope")
add("angle_of_repose", "mu_s = tan(theta)", "The steepest slope where things don't slide yet.",
    theta="deg 0 to 90: steepest angle")
add("centripetal_force", "F_c = m*v**2/r", "The force that keeps something on a circle.",
    F_c="N: force toward the center")
add("banked_curve", "tan(theta) = v**2/(r*g)", "How a road leans so that no friction is needed.",
    theta="deg 0 to 90: angle of the road")
add("flat_curve_top_speed", "v = sqrt(mu_s*r*g)", "The fastest a car can go around a flat curve.")
add("atwood_machine_acceleration", "a = g*(m_2 - m_1)/(m_1 + m_2)",
    "Two masses on a string over a pulley.", a="m/s^2 signed: acceleration of m_2 downward")
add("atwood_machine_tension", "T = 2*m_1*m_2*g/(m_1 + m_2)",
    "The tension of the string over a pulley with two masses.", T="N: tension")
add("force_component_x", "F_x = F*cos(theta)", "The horizontal part of a force.",
    F_x="N signed: horizontal part", theta="deg 0 to 360: angle from the x axis")
add("force_component_y", "F_y = F*sin(theta)", "The vertical part of a force.",
    F_y="N signed: vertical part", theta="deg 0 to 360: angle from the x axis")
add("drag_force", "F_D = C_D*rho*A*v**2/2", "The resistance of air or water at high speeds.",
    F_D="N: drag", C_D=": drag coefficient", rho="kg/m^3: density of the fluid",
    A="m^2: cross-sectional area")
add("terminal_speed", "v_t = sqrt(2*m*g/(C_D*rho*A))",
    "The speed where drag holds the weight of a falling object.", v_t="m/s: terminal speed",
    C_D=": drag coefficient", rho="kg/m^3: density of the fluid", A="m^2: cross-sectional area")

# ---- energy ----

add = topic("energy", {
    "K": "J: kinetic energy", "U": "J signed: potential energy", "W": "J signed: work",
    "m": "kg: mass", "v": "m/s: speed", "F": "N: force", "d": "m: distance", "P": "W: power",
    "h": "m signed: height", "t": "s: time", "k": "N/m: spring constant",
    "x": "m signed: how far the spring is stretched or pressed"})

add("work", "W = F*d*cos(theta)", "What a constant force does along a path.",
    theta="deg: angle between force and path")
add("work_of_a_changing_force", "W = integral(x_1, x_2, F)", "The area under the force.", law=True,
    F="N signed: force as a function of the position", x_1="m signed: start", x_2="m signed: end")
add("kinetic_energy", "K = m*v**2/2", "The energy of something because it moves.")
add("kinetic_energy_from_momentum", "K = p**2/(2*m)", "Kinetic energy without the speed.",
    p="kg m/s: momentum")
add("work_energy_theorem", "W = m*v**2/2 - m*v_0**2/2",
    "The total work is the change of the kinetic energy.", W="J signed: total work",
    v="m/s: speed at the end", v_0="m/s: speed at the start")
add("gravitational_potential_energy", "U = m*g*h", "The energy of height, near the ground.")
add("spring_force", "F = -k*x", "Hooke's law: a spring pulls back.", F="N signed: force")
add("spring_energy", "U = k*x**2/2", "The energy in a stretched or pressed spring.",
    U="J: energy in the spring")
add("mechanical_energy", "E = K + U", "Kinetic and potential energy together.",
    E="J signed: mechanical energy")
add("conservation_of_energy", "K_1 + U_1 + W = K_2 + U_2",
    "Energy before and after. W is the work of other forces, negative for friction.",
    K_1="J: kinetic energy before", U_1="J signed: potential energy before",
    K_2="J: kinetic energy after", U_2="J signed: potential energy after",
    W="J signed: work of other forces")
add("speed_after_descending", "v = sqrt(v_0**2 + 2*g*h)",
    "The speed at the bottom of a slope without friction, whatever its shape.",
    v_0="m/s: speed at the top", h="m signed: how far down")
add("work_of_friction", "W = -mu_k*N*d", "The energy that friction takes away.",
    mu_k=": coefficient of kinetic friction", N="N: normal force")
add("power", "P = W/t", "Work divided by time.", W="J: work")
add("power_from_force", "P = F*v*cos(theta)", "The power of a force on something that moves.",
    P="W signed: power", theta="deg: angle between force and velocity")
add("efficiency", "eta = W_out/W_in", "The part of the energy that ends up useful.",
    eta="%: efficiency", W_out="J: useful energy", W_in="J: energy put in")
add("force_from_potential_energy", "F = -derivative(U)(x)",
    "A force points to where the potential energy gets lower.", law=True, F="N signed: force",
    x="m signed: position")

# ---- momentum ----

add = topic("momentum", {
    "p": "kg m/s signed: momentum", "m": "kg: mass", "v": "m/s signed: velocity",
    "J": "N s signed: impulse", "m_1": "kg: first mass", "m_2": "kg: second mass",
    "v_1": "m/s signed: velocity of m_1 before", "v_2": "m/s signed: velocity of m_2 before",
    "u_1": "m/s signed: velocity of m_1 after", "u_2": "m/s signed: velocity of m_2 after"})

add("momentum", "p = m*v", "Mass times velocity.")
add("impulse", "J = F_avg*Delta_t", "Force times the time it acts.",
    F_avg="N signed: average force", Delta_t="s: how long")
add("impulse_momentum_theorem", "J = m*v - m*v_0", "An impulse changes the momentum.",
    v="m/s signed: velocity after", v_0="m/s signed: velocity before")
add("momentum_form_of_newtons_second_law", "F = derivative(p)(t)",
    "A force is how fast the momentum changes.", law=True, F="N signed: total force", t="s: time")
add("conservation_of_momentum", "m_1*v_1 + m_2*v_2 = m_1*u_1 + m_2*u_2",
    "The total momentum is the same before and after a collision.")
add("perfectly_inelastic_collision", "m_1*v_1 + m_2*v_2 = (m_1 + m_2)*u",
    "Two objects that stick together.", u="m/s signed: velocity after")
add("elastic_collision_first_velocity", "u_1 = ((m_1 - m_2)*v_1 + 2*m_2*v_2)/(m_1 + m_2)",
    "The velocity of the first object after a head-on collision that keeps the kinetic energy.")
add("elastic_collision_second_velocity", "u_2 = ((m_2 - m_1)*v_2 + 2*m_1*v_1)/(m_1 + m_2)",
    "The velocity of the second object after a head-on collision that keeps the kinetic energy.")
add("coefficient_of_restitution", "epsilon = (u_2 - u_1)/(v_1 - v_2)",
    "How bouncy a collision is: 1 if elastic, 0 if they stick together.",
    epsilon=": coefficient of restitution")
add("ballistic_pendulum", "v = (m + M)/m*sqrt(2*g*h)",
    "The speed of a bullet from how high a block swings with it.", m="kg: mass of the bullet",
    M="kg: mass of the block", h="m: height it swings up", v="m/s: speed of the bullet")
add("center_of_mass", "x_cm = (m_1*x_1 + m_2*x_2)/(m_1 + m_2)",
    "The balance point of two masses on a line.", x_cm="m signed: center of mass",
    x_1="m signed: position of m_1", x_2="m signed: position of m_2")
add("rocket_equation", "Delta_v = v_ex*ln(m_0/m_f)",
    "How much faster a rocket gets by burning its fuel.", Delta_v="m/s: change of speed",
    v_ex="m/s: speed of the exhaust", m_0="kg: mass at the start", m_f="kg: mass at the end")
add("rocket_thrust", "F = v_ex*R_m", "The force of a rocket engine.", F="N: thrust",
    v_ex="m/s: speed of the exhaust", R_m="kg/s: fuel burned per second")

# ---- rotation ----

add = topic("rotation", {
    "theta": "rad signed: angle turned", "omega": "rad/s signed: angular velocity",
    "omega_0": "rad/s signed: angular velocity at the start", "t": "s: time",
    "alpha": "rad/s^2 signed: angular acceleration", "r": "m: distance from the axis",
    "tau": "N m signed: torque", "I": "kg m^2: moment of inertia", "M": "kg: mass", "m": "kg: mass",
    "R": "m: radius", "L": "kg m^2/s signed: angular momentum"})

add("arc_length", "s = r*theta", "How far a point on a wheel moves.", s="m signed: arc length")
add("average_angular_velocity", "omega = Delta_theta/Delta_t", "The angle divided by the time.",
    Delta_theta="rad signed: angle turned", Delta_t="s: time that passes")
add("average_angular_acceleration", "alpha = Delta_omega/Delta_t",
    "The change of angular velocity divided by the time.",
    Delta_omega="rad/s signed: change of angular velocity", Delta_t="s: time that passes")
add("rolling_speed", "v = r*omega", "The speed at the rim of a wheel, or of one that rolls.",
    v="m/s signed: speed", r="m: radius")
add("tangential_acceleration", "a_t = r*alpha", "The acceleration along the circle.",
    a_t="m/s^2 signed: tangential acceleration")
add("angular_velocity_from_frequency", "omega = 2*pi*f", "One turn is 2 pi radians.",
    omega="rad/s: angular speed", f="Hz: turns per second")
add("angular_velocity_with_constant_acceleration", "omega = omega_0 + alpha*t",
    "The angular velocity when the angular acceleration stays the same.")
add("angle_with_constant_acceleration", "theta = omega_0*t + alpha*t**2/2",
    "The angle turned when the angular acceleration stays the same.")
add("angular_velocity_from_angle", "omega**2 = omega_0**2 + 2*alpha*theta",
    "Angular velocity and angle without the time.")
add("torque", "tau = r*F*sin(theta)", "How strongly a force turns something.", tau="N m: torque",
    F="N: force", theta="deg: angle between the force and the line to the axis")
add("newtons_second_law_for_rotation", "tau = I*alpha", "Torque gives an angular acceleration.",
    tau="N m signed: total torque")
add("lever_balance", "F_1*d_1 = F_2*d_2", "When a seesaw is in balance.", F_1="N: first force",
    d_1="m: its distance from the pivot", F_2="N: second force", d_2="m: its distance from the pivot")
add("moment_of_inertia_point", "I = m*r**2", "A small mass on a circle.")
add("moment_of_inertia_hoop", "I = M*R**2", "A thin ring around its center.")
add("moment_of_inertia_disk", "I = M*R**2/2", "A solid disk or cylinder around its axis.")
add("moment_of_inertia_thick_ring", "I = M*(R_1**2 + R_2**2)/2",
    "A cylinder with a hole, around its axis.", R_1="m: inner radius", R_2="m: outer radius")
add("moment_of_inertia_solid_sphere", "I = 2*M*R**2/5", "A solid ball around its center.")
add("moment_of_inertia_hollow_sphere", "I = 2*M*R**2/3", "A thin hollow ball around its center.")
add("moment_of_inertia_rod_center", "I = M*L**2/12", "A thin rod around its middle.",
    L="m: length")
add("moment_of_inertia_rod_end", "I = M*L**2/3", "A thin rod around one end.", L="m: length")
add("moment_of_inertia_plate", "I = M*(a**2 + b**2)/12",
    "A rectangular plate around the axis through its middle, straight up.", a="m: one side",
    b="m: other side")
add("parallel_axis_theorem", "I = I_cm + M*d**2", "The moment of inertia around another axis.",
    I_cm="kg m^2: moment of inertia around the center of mass", d="m: distance between the axes")
add("rotational_kinetic_energy", "K = I*omega**2/2", "The energy of something that spins.",
    K="J: kinetic energy")
add("rolling_kinetic_energy", "K = M*v**2/2 + I*omega**2/2",
    "The energy of something that moves and spins.", K="J: kinetic energy", v="m/s signed: velocity")
add("rolling_down_a_slope", "a = g*sin(theta)/(1 + I/(M*R**2))",
    "The acceleration of a ball, disk or ring that rolls down a slope without slipping.",
    a="m/s^2: acceleration", theta="deg 0 to 90: angle of the slope")
add("work_of_a_torque", "W = tau*theta", "Torque times the angle.", W="J signed: work")
add("rotational_power", "P = tau*omega", "The power of a motor.", P="W signed: power")
add("angular_momentum", "L = I*omega", "The angular momentum of something that spins.")
add("angular_momentum_of_a_particle", "L = m*v*r*sin(theta)",
    "The angular momentum of a small mass around a point.", L="kg m^2/s: angular momentum",
    v="m/s: speed", theta="deg: angle between velocity and the line to the point")
add("torque_from_angular_momentum", "tau = derivative(L)(t)",
    "A torque is how fast the angular momentum changes.", law=True)
add("conservation_of_angular_momentum", "I_1*omega_1 = I_2*omega_2",
    "A skater who pulls in their arms spins faster.", I_1="kg m^2: moment of inertia before",
    omega_1="rad/s signed: angular velocity before", I_2="kg m^2: moment of inertia after",
    omega_2="rad/s signed: angular velocity after")
add("gyroscope_precession", "omega_p = m*g*r/(I*omega)", "How fast a spinning top goes around.",
    omega_p="rad/s signed: angular velocity of the precession",
    r="m: distance from the tip to the center of mass")

# ---- gravity ----

add = topic("gravity", {
    "F": "N: force", "M": "kg: mass of the planet or star", "m": "kg: mass", "r": "m: distance",
    "R": "m: radius of the planet or star", "v": "m/s: speed", "T": "s: time for one orbit",
    "U": "J signed: potential energy", "a": "m: half the long axis of the orbit"})

add("law_of_gravitation", "F = G*m_1*m_2/r**2", "Every two masses attract each other.",
    m_1="kg: first mass", m_2="kg: second mass", r="m: distance between their centers")
add("surface_gravity", "g = G*M/R**2", "The acceleration of falling things on a planet.",
    g="m/s^2: acceleration of gravity")
add("gravity_at_a_height", "g_h = g*(R/(R + h))**2", "How gravity gets weaker higher up.",
    g_h="m/s^2: acceleration of gravity at that height", h="m: height above the ground")
add("gravitational_energy", "U = -G*M*m/r", "The energy of two masses, which is 0 far apart.")
add("orbital_speed", "v = sqrt(G*M/r)", "The speed on a round orbit.",
    r="m: distance from the center")
add("orbital_period", "T = 2*pi*sqrt(r**3/(G*M))", "The time for one round orbit.",
    r="m: distance from the center")
add("escape_speed", "v = sqrt(2*G*M/R)", "The speed that is enough to never fall back.")
add("orbital_energy", "E = -G*M*m/(2*a)", "The energy of something in orbit.",
    E="J signed: total energy")
add("keplers_third_law", "T**2 = 4*pi**2*a**3/(G*M)",
    "The square of the time for one orbit goes with the cube of its size.")
add("vis_viva", "v**2 = G*M*(2/r - 1/a)", "The speed anywhere on an orbit.",
    r="m: distance from the center")
