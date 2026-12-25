"""Equations of electricity, circuits and magnetism."""

from .equations import topic

__all__ = []

# ---- electricity ----

add = topic("electricity", {
    "F": "N signed: force, negative if it attracts", "q": "C signed: charge",
    "q_1": "C signed: first charge", "q_2": "C signed: second charge", "r": "m: distance",
    "E": "N/C signed: electric field", "V": "V signed: voltage", "U": "J signed: potential energy",
    "d": "m: distance", "Q": "C: charge", "C": "F: capacitance", "A": "m^2: area",
    "C_1": "F: first capacitance", "C_2": "F: second capacitance",
    "Phi": "V m signed: electric flux"})

add("coulombs_law", "F = k_e*q_1*q_2/r**2", "The force between two charges.")
add("electric_field", "E = F/q", "The force for each coulomb.", F="N signed: force on the charge")
add("electric_field_of_a_point_charge", "E = k_e*q/r**2", "It points away from a positive charge.")
add("electric_field_of_a_line", "E = lambda_q/(2*pi*epsilon_0*r)", "Near a long charged wire.",
    lambda_q="C/m signed: charge per length")
add("electric_field_of_a_plane", "E = sigma_q/(2*epsilon_0)", "Near a large charged sheet.",
    sigma_q="C/m^2 signed: charge per area")
add("electric_field_of_a_conductor", "E = sigma_q/epsilon_0",
    "Just outside a conductor, or between the plates of a capacitor.",
    sigma_q="C/m^2 signed: charge per area")
add("electric_field_of_a_ring", "E = k_e*q*x/(x**2 + R**2)**(3/2)", "On the axis of a charged ring.",
    x="m signed: distance along the axis", R="m: radius of the ring")
add("electric_field_inside_a_ball", "E = k_e*q*r/R**3", "In a ball that is charged everywhere.",
    r="m: distance from the center", R="m: radius of the ball")
add("electric_flux", "Phi = E*A*cos(theta)", "How much field goes through a surface.",
    theta="deg: angle between the field and the normal")
add("gausss_law", "Phi = q/epsilon_0", "The flux out of a closed surface tells the charge inside.",
    q="C signed: charge inside")
add("electric_potential_of_a_point_charge", "V = k_e*q/r", "The potential, which is 0 far away.",
    V="V signed: potential")
add("electric_potential_energy", "U = k_e*q_1*q_2/r", "The energy of two charges.")
add("work_on_a_charge", "W = q*V", "The energy a charge gains from a voltage.", W="J signed: work")
add("voltage_in_a_uniform_field", "V = E*d", "Between two plates.", d="m: distance along the field")
add("field_from_potential", "E = -derivative(V)(x)", "The field points to the lower potential.",
    law=True, x="m signed: position")
add("acceleration_through_a_voltage", "q*V = m*v**2/2", "How fast a charge gets, from rest.",
    q="C: size of the charge", V="V: voltage", m="kg: mass", v="m/s: speed")
add("dipole_moment", "p = q*d", "Two opposite charges.", p="C m: dipole moment",
    q="C: size of each charge")
add("torque_on_an_electric_dipole", "tau = p*E*sin(theta)", "A field turns a dipole.",
    tau="N m: torque", p="C m: dipole moment", E="N/C: electric field",
    theta="deg: angle between them")
add("capacitance", "C = Q/V", "The charge for each volt.", V="V: voltage")
add("parallel_plate_capacitor", "C = kappa*epsilon_0*A/d", "Two plates with something between them.",
    kappa=": dielectric constant, 1 for empty space", d="m: distance of the plates")
add("spherical_capacitor", "C = 4*pi*epsilon_0*a*b/(b - a)", "A ball inside a hollow ball.",
    a="m: inner radius", b="m: outer radius")
add("cylindrical_capacitor", "C = 2*pi*epsilon_0*L/ln(b/a)", "A cable.", L="m: length",
    a="m: inner radius", b="m: outer radius")
add("capacitor_energy", "U = C*V**2/2", "The energy in a capacitor.", U="J: energy", V="V: voltage")
add("capacitor_energy_from_charge", "U = Q**2/(2*C)", "The same from the charge.", U="J: energy")
add("electric_energy_density", "u = epsilon_0*E**2/2", "The energy of the field itself.",
    u="J/m^3: energy density")
add("capacitors_in_series", "1/C = 1/C_1 + 1/C_2", "One after the other.")
add("capacitors_in_parallel", "C = C_1 + C_2", "Side by side.")

# ---- circuits ----

add = topic("circuits", {
    "V": "V: voltage", "I": "A: current", "R": "ohm: resistance", "P": "W: power", "t": "s: time",
    "R_1": "ohm: first resistance", "R_2": "ohm: second resistance", "C": "F: capacitance",
    "L": "H: inductance", "tau": "s: time constant", "f": "Hz: frequency",
    "X_L": "ohm: reactance of the inductor", "X_C": "ohm: reactance of the capacitor",
    "Z": "ohm: impedance", "A": "m^2: cross-sectional area", "rho": "ohm m: resistivity",
    "emf": "V: voltage of the battery"})

add("current", "I = Delta_Q/Delta_t", "The charge that passes each second.",
    Delta_Q="C: charge", Delta_t="s: time")
add("drift_velocity", "I = n*q*v_d*A", "How fast the electrons in a wire move.",
    n="1/m^3: electrons per volume", q="C: charge of each", v_d="m/s: drift speed")
add("current_density", "J = I/A", "Current divided by area.", J="A/m^2: current density")
add("ohms_law", "V = I*R", "Voltage, current and resistance.")
add("resistance_of_a_wire", "R = rho*length/A", "Long thin wires resist more.", length="m: length")
add("resistance_and_temperature", "R = R_0*(1 + alpha*(T - T_0))", "Warm metal resists more.",
    R_0="ohm: resistance at T_0", alpha="1/K signed: temperature coefficient", T="K: temperature",
    T_0="K: reference temperature")
add("electric_power", "P = I*V", "Current times voltage.")
add("power_in_a_resistor", "P = I**2*R", "What becomes heat.")
add("power_from_voltage", "P = V**2/R", "The same from the voltage.")
add("electric_energy", "E = P*t", "Power times time, as on the electricity bill.", E="J: energy")
add("resistors_in_series", "R = R_1 + R_2", "One after the other.")
add("resistors_in_parallel", "1/R = 1/R_1 + 1/R_2", "Side by side.")
add("voltage_divider", "V_out = V*R_2/(R_1 + R_2)", "The voltage at the second of two resistors.",
    V_out="V: voltage at R_2")
add("battery_with_internal_resistance", "V = emf - I*r",
    "A battery gives less voltage when much current flows.", r="ohm: internal resistance")
add("junction_rule", "I_1 = I_2 + I_3", "Kirchhoff: what flows into a point flows out of it.",
    I_1="A signed: current in", I_2="A signed: first current out", I_3="A signed: second current out")
add("loop_rule", "emf = I*R_1 + I*R_2", "Kirchhoff: around a loop, the voltages of the parts add up to that of the battery.")
add("rc_time_constant", "tau = R*C", "How long a capacitor takes to fill to 63%.")
add("charging_capacitor", "V_C = V*(1 - exp(-t/(R*C)))", "A capacitor that fills up.",
    V_C="V: voltage of the capacitor")
add("discharging_capacitor", "V_C = V_0*exp(-t/(R*C))", "A capacitor that empties.",
    V_C="V: voltage of the capacitor", V_0="V: voltage at the start")
add("rl_time_constant", "tau = L/R", "How long an inductor delays the current.")
add("rl_current", "I = V/R*(1 - exp(-R*t/L))", "The current after switching on an inductor.")
add("lc_frequency", "f = 1/(2*pi*sqrt(L*C))", "The frequency of a coil with a capacitor.")
add("rms_voltage", "V_rms = V_max/sqrt(2)", "The effective voltage of alternating current.",
    V_rms="V: effective voltage", V_max="V: peak voltage")
add("rms_current", "I_rms = I_max/sqrt(2)", "The effective alternating current.",
    I_rms="A: effective current", I_max="A: peak current")
add("inductive_reactance", "X_L = 2*pi*f*L", "An inductor resists fast changes.")
add("capacitive_reactance", "X_C = 1/(2*pi*f*C)", "A capacitor resists slow changes.")
add("impedance", "Z = sqrt(R**2 + (X_L - X_C)**2)",
    "The resistance of an RLC circuit to alternating current.")
add("phase_angle", "tan(phi) = (X_L - X_C)/R", "How far the voltage is ahead of the current.",
    phi="deg -90 to 90: phase")
add("average_ac_power", "P = V_rms*I_rms*cos(phi)", "The power of alternating current.",
    V_rms="V: effective voltage", I_rms="A: effective current", phi="deg 0 to 90: phase")

# ---- magnetism ----

add = topic("magnetism", {
    "F": "N: force", "q": "C: size of the charge", "v": "m/s: speed", "B": "T: magnetic field",
    "I": "A: current", "L": "m: length", "r": "m: distance", "m": "kg: mass", "A": "m^2: area",
    "N": ": number of turns", "R": "m: radius", "n": "1/m: turns per length",
    "Phi": "Wb signed: magnetic flux", "emf": "V signed: voltage", "l": "m: length",
    "L_ind": "H: inductance"})

add("magnetic_force_on_a_charge", "F = q*v*B*sin(theta)", "The force on a charge that moves.",
    theta="deg: angle between velocity and field")
add("lorentz_force", "F = q*(E + v*B)",
    "Electric and magnetic force together, where they point the same way and v is across B.",
    F="N signed: force", q="C signed: charge", E="N/C signed: electric field",
    v="m/s signed: velocity")
add("magnetic_force_on_a_wire", "F = I*L*B*sin(theta)", "The force on a current.",
    theta="deg: angle between current and field")
add("cyclotron_radius", "r = m*v/(q*B)", "The circle of a charge in a magnetic field.",
    r="m: radius of the circle")
add("cyclotron_frequency", "f = q*B/(2*pi*m)", "How often it goes around each second.",
    f="Hz: frequency")
add("velocity_selector", "v = E/B", "The speed that goes straight through crossed fields.",
    E="N/C: electric field")
add("hall_voltage", "V_H = I*B/(n_q*q*d)", "The voltage across a current in a magnetic field.",
    V_H="V: Hall voltage", n_q="1/m^3: charges per volume", d="m: thickness along the field")
add("magnetic_field_of_a_wire", "B = mu_0*I/(2*pi*r)", "Around a long straight wire.")
add("magnetic_field_of_a_loop", "B = mu_0*N*I/(2*R)", "In the center of a round coil.")
add("magnetic_field_of_a_solenoid", "B = mu_0*n*I", "Inside a long coil.")
add("magnetic_field_of_a_toroid", "B = mu_0*N*I/(2*pi*r)", "Inside a coil that is bent to a ring.")
add("force_between_wires", "F/L = mu_0*I_1*I_2/(2*pi*r)", "Two long wires side by side.",
    I_1="A: first current", I_2="A: second current")
add("magnetic_moment", "mu = N*I*A", "A coil is a magnet.", mu="A m^2: magnetic moment")
add("torque_on_a_loop", "tau = N*I*A*B*sin(theta)", "Why electric motors turn.", tau="N m: torque",
    theta="deg: angle between the field and the axis of the loop")
add("magnetic_flux", "Phi = B*A*cos(theta)", "How much magnetic field goes through a loop.",
    theta="deg: angle between the field and the axis of the loop")
add("faradays_law", "emf = -N*Delta_Phi/Delta_t", "A flux that changes makes a voltage.",
    Delta_Phi="Wb signed: change of the flux", Delta_t="s: time")
add("motional_emf", "emf = B*l*v", "The voltage of a rod that moves across a field.",
    emf="V: voltage")
add("generator_emf", "emf = N*B*A*omega*sin(omega*t)", "The voltage of a coil that turns.",
    omega="rad/s: angular speed", t="s: time")
add("inductor_emf", "emf = -L_ind*Delta_I/Delta_t", "An inductor works against changes.",
    Delta_I="A signed: change of the current", Delta_t="s: time")
add("solenoid_inductance", "L_ind = mu_0*N**2*A/l", "The inductance of a long coil.")
add("inductor_energy", "U = L_ind*I**2/2", "The energy in an inductor.", U="J: energy")
add("magnetic_energy_density", "u = B**2/(2*mu_0)", "The energy of the field itself.",
    u="J/m^3: energy density")
add("transformer_voltage", "V_2/V_1 = N_2/N_1", "More turns give a higher voltage.",
    V_1="V: voltage of the first coil", V_2="V: voltage of the second coil",
    N_1=": turns of the first coil", N_2=": turns of the second coil")
add("transformer_current", "I_1*N_1 = I_2*N_2", "And less current.", I_1="A: current in the first coil",
    I_2="A: current in the second coil", N_1=": turns of the first coil",
    N_2=": turns of the second coil")
add("displacement_current", "I_d = epsilon_0*Delta_Phi_E/Delta_t",
    "An electric flux that changes acts like a current.", I_d="A signed: displacement current",
    Delta_Phi_E="V m signed: change of the electric flux", Delta_t="s: time")

add("biot_savart_law", "dB = mu_0/(4*pi)*I*cross(dL, r)/abs(r)**3",
    "The magnetic field of a short piece of wire. Add up all the pieces.", law=True,
    r="m: vector from the piece to the point", dB="T: its part of the field",
    dL="m: the piece, as a vector")
add("maxwell_gauss_law", "divergence(E) = rho/epsilon_0",
    "The first of Maxwell's equations: electric fields start at charges. "
    "Give E as a function to get rho.", law=True,
    E="N/C: electric field, as a VectorField", rho="C/m^3 signed: charge per volume")
add("maxwell_gauss_law_for_magnetism", "divergence(B) = 0",
    "The second of Maxwell's equations: there are no single magnetic poles. "
    "Give B as a function to get its divergence.", law=True,
    B="T: magnetic field, as a VectorField")
add("maxwell_faraday_law", "curl(E) = -partial(B, t)",
    "The third of Maxwell's equations: a magnetic field that changes makes an electric one. "
    "Give E as a function to get partial(B, t).",
    law=True, E="N/C: electric field, as a VectorField", B="T: magnetic field, as a VectorField",
    t="s: time")
add("maxwell_ampere_law", "curl(B) = mu_0*(J + epsilon_0*partial(E, t))",
    "The fourth of Maxwell's equations: currents and changing electric fields make magnetic ones. "
    "Give B and E as functions to get J.",
    law=True, B="T: magnetic field, as a VectorField", E="N/C: electric field, as a VectorField",
    J="A/m^2: current per area, as a VectorField", t="s: time")
