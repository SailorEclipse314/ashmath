"""Equations of materials, fluids, oscillations, waves and sound."""

from .equations import topic

__all__ = []

# ---- materials ----

add = topic("materials", {
    "F": "N signed: force", "A": "m^2: area", "L_0": "m: length at the start",
    "Delta_L": "m signed: change of length", "Y": "Pa: Young's modulus", "V": "m^3: volume"})

add("density", "rho = m/V", "Mass divided by volume.", rho="kg/m^3: density", m="kg: mass")
add("stress", "stress = F/A", "Force divided by area.", stress="Pa signed: stress")
add("strain", "strain = Delta_L/L_0", "How much longer something gets, as a part of its length.",
    strain="signed: strain")
add("youngs_modulus", "F/A = Y*Delta_L/L_0", "How far a force stretches a rod.")
add("shear_modulus", "F/A = S*Delta_x/h", "How far a sideways force bends a block.",
    S="Pa: shear modulus", Delta_x="m signed: how far the top moves", h="m: height")
add("bulk_modulus", "Delta_p = -B*Delta_V/V_0", "How much pressure makes something smaller.",
    Delta_p="Pa signed: change of pressure", B="Pa: bulk modulus",
    Delta_V="m^3 signed: change of volume", V_0="m^3: volume at the start")
add("elastic_energy", "U = F*Delta_L/2", "The energy in a stretched rod.", U="J: energy")

# ---- fluids ----

add = topic("fluids", {
    "p": "Pa: pressure", "p_0": "Pa: pressure at the surface", "rho": "kg/m^3: density of the fluid",
    "h": "m signed: depth", "A": "m^2: area", "V": "m^3: volume", "v": "m/s: speed", "r": "m: radius",
    "eta": "Pa s: viscosity", "L": "m: length", "Q": "m^3/s: volume per second",
    "F_1": "N: first force", "F_2": "N: second force", "A_1": "m^2: first area",
    "A_2": "m^2: second area", "p_1": "Pa: first pressure", "p_2": "Pa: second pressure",
    "v_1": "m/s: first speed", "v_2": "m/s: second speed", "gamma": "N/m: surface tension"})

add("pressure", "p = F/A", "Force divided by area.", F="N: force")
add("pressure_at_a_depth", "p = p_0 + rho*g*h", "The pressure under water.")
add("gauge_pressure", "p_gauge = p - p_atm", "The pressure above that of the air.",
    p_gauge="Pa signed: gauge pressure", p_atm="Pa: pressure of the air")
add("pascals_principle", "F_1/A_1 = F_2/A_2", "How a hydraulic press makes a force larger.")
add("buoyant_force", "F_B = rho*V*g", "Archimedes: as much as the weight of the fluid pushed away.",
    F_B="N: buoyant force", V="m^3: volume under the surface")
add("floating_fraction", "f = rho_object/rho", "The part of a floating object that is under water.",
    f=": part under the surface", rho_object="kg/m^3: density of the object")
add("flow_rate", "Q = A*v", "The volume that flows through a pipe each second.")
add("continuity_equation", "A_1*v_1 = A_2*v_2", "Water flows faster where the pipe is narrow.")
add("mass_continuity", "rho_1*A_1*v_1 = rho_2*A_2*v_2",
    "The same for a gas, whose density can change.", rho_1="kg/m^3: first density",
    rho_2="kg/m^3: second density")
add("bernoullis_equation",
    "p_1 + rho*v_1**2/2 + rho*g*h_1 = p_2 + rho*v_2**2/2 + rho*g*h_2",
    "Pressure, speed and height of a fluid at two places.", h_1="m signed: first height",
    h_2="m signed: second height")
add("torricellis_law", "v = sqrt(2*g*h)", "How fast water leaves a hole in a tank.",
    h="m: depth of the hole")
add("newtonian_viscosity", "F = eta*A*v/L", "The force to slide a plate over a layer of fluid.",
    F="N: force", L="m: thickness of the layer")
add("poiseuilles_law", "Q = pi*r**4*Delta_p/(8*eta*L)", "The flow through a thin pipe.",
    Delta_p="Pa: difference of the pressures")
add("stokes_drag", "F = 6*pi*eta*r*v", "The drag on a small ball that moves slowly.", F="N: drag")
add("reynolds_number", "Re = rho*v*D/eta", "A flow in a pipe is smooth below about 2000.",
    Re=": Reynolds number", D="m: diameter")
add("capillary_rise", "h = 2*gamma*cos(theta)/(rho*g*r)", "How high water climbs in a thin tube.",
    h="m signed: height", theta="deg: contact angle", r="m: radius of the tube")
add("droplet_pressure", "Delta_p = 2*gamma/r", "The extra pressure in a drop.",
    Delta_p="Pa: extra pressure")
add("bubble_pressure", "Delta_p = 4*gamma/r", "The extra pressure in a soap bubble.",
    Delta_p="Pa: extra pressure")

# ---- oscillations ----

add = topic("oscillations", {
    "T": "s: period", "f": "Hz: frequency", "omega": "rad/s: angular frequency",
    "k": "N/m: spring constant", "m": "kg: mass", "A": "m: amplitude", "t": "s: time",
    "x": "m signed: position", "phi": "rad signed: phase", "L": "m: length",
    "b": "kg/s: damping constant"})

add("period_and_frequency", "f = 1/T", "The frequency is 1 divided by the period.")
add("angular_frequency", "omega = 2*pi*f", "One swing is 2 pi radians.")
add("harmonic_position", "x = A*cos(omega*t + phi)", "The position of something that swings.")
add("harmonic_velocity", "v = -A*omega*sin(omega*t + phi)", "Its velocity.",
    v="m/s signed: velocity")
add("harmonic_acceleration", "a = -omega**2*x", "It is always pulled back to the middle.",
    a="m/s^2 signed: acceleration")
add("harmonic_speed_at_a_position", "v = omega*sqrt(A**2 - x**2)", "The speed at a position.",
    v="m/s: speed")
add("harmonic_maximum_speed", "v_max = A*omega", "The speed in the middle.",
    v_max="m/s: greatest speed")
add("harmonic_maximum_acceleration", "a_max = A*omega**2", "The acceleration at the ends.",
    a_max="m/s^2: greatest acceleration")
add("spring_angular_frequency", "omega = sqrt(k/m)", "A mass on a spring.")
add("spring_period", "T = 2*pi*sqrt(m/k)", "The period of a mass on a spring.")
add("harmonic_energy", "E = k*A**2/2", "The energy of a mass on a spring.", E="J: total energy")
add("springs_in_series", "1/k = 1/k_1 + 1/k_2", "Two springs, one after the other.",
    k_1="N/m: first spring", k_2="N/m: second spring")
add("springs_in_parallel", "k = k_1 + k_2", "Two springs side by side.",
    k_1="N/m: first spring", k_2="N/m: second spring")
add("pendulum_period", "T = 2*pi*sqrt(L/g)", "The period of a pendulum with small swings.")
add("physical_pendulum_period", "T = 2*pi*sqrt(I/(m*g*d))",
    "The period of any object that swings, if the swings are small.",
    I="kg m^2: moment of inertia around the pivot", d="m: distance from the pivot to the center of mass")
add("torsion_pendulum_period", "T = 2*pi*sqrt(I/kappa)", "A disk on a wire that twists.",
    I="kg m^2: moment of inertia", kappa="N m/rad: torsion constant")
add("damped_amplitude", "A = A_0*exp(-b*t/(2*m))", "How the swings get smaller with friction.",
    A_0="m: amplitude at the start")
add("damped_angular_frequency", "omega = sqrt(k/m - (b/(2*m))**2)", "Friction makes swings slower.")
add("quality_factor", "Q = sqrt(k*m)/b", "How long something keeps swinging.", Q=": quality factor")
add("driven_amplitude",
    "A = F_0/sqrt((k - m*omega**2)**2 + (b*omega)**2)",
    "Resonance: how far something swings when it is pushed again and again.",
    F_0="N: greatest force", omega="rad/s: angular frequency of the pushes")

# ---- waves ----

add = topic("waves", {
    "v": "m/s: speed of the wave", "f": "Hz: frequency", "T": "s: period",
    "wavelength": "m: wavelength", "A": "m: amplitude", "k": "rad/m: wave number",
    "omega": "rad/s: angular frequency", "mu": "kg/m: mass per length", "F_T": "N: tension",
    "L": "m: length", "n": ": 1, 2, 3, ..."})

add("wave_speed", "v = f*wavelength", "Frequency times wavelength, for every kind of wave.")
add("wave_speed_from_period", "v = wavelength/T", "One wavelength in each period.")
add("wave_number", "k = 2*pi/wavelength", "How many radians the wave has per meter.")
add("wave_speed_from_wave_number", "v = omega/k", "The speed from the two angular numbers.")
add("traveling_wave", "y = A*sin(k*x - omega*t + phi)", "A wave that moves to the right.",
    y="m signed: height of the wave", x="m signed: position", t="s: time", phi="rad signed: phase")
add("wave_equation", "partial(y, x, 2) = partial(y, t, 2)/v**2",
    "What every wave with the speed v obeys.", law=True, y="m signed: height of the wave",
    x="m signed: position", t="s: time")
add("string_wave_speed", "v = sqrt(F_T/mu)", "The speed of waves on a string.")
add("string_wave_power", "P = mu*omega**2*A**2*v/2", "The power that a wave on a string carries.",
    P="W: average power")
add("standing_wave_on_a_string", "f = n*v/(2*L)", "The notes of a string with both ends fixed.")
add("string_fundamental_frequency", "f = sqrt(F_T/mu)/(2*L)", "The lowest note of a string.")
add("beat_frequency", "f_beat = abs(f_1 - f_2)", "How often two notes together get loud and soft.",
    f_beat="Hz: beats per second", f_1="Hz: first frequency", f_2="Hz: second frequency")

# ---- sound ----

add = topic("sound", {
    "v": "m/s: speed of sound", "f": "Hz: frequency", "I": "W/m^2: intensity", "L": "m: length",
    "rho": "kg/m^3: density", "n": ": 1, 2, 3, ...", "P": "W: power", "r": "m: distance"})

add("speed_of_sound_in_air", "v = v_0*sqrt(T/T_0)",
    "The speed of sound at a temperature, from the one at another. In air it is 331 m/s at 0 degC.",
    v_0="m/s: speed at T_0", T="K: temperature", T_0="K: temperature where the speed is v_0")
add("speed_of_sound_in_an_ideal_gas", "v = sqrt(gamma*R*T/M)", "For any gas.",
    gamma=": heat capacity ratio, 1.4 for air", T="K: temperature",
    M="kg/mol: molar mass, 0.02896 for air")
add("speed_of_sound_in_a_fluid", "v = sqrt(B/rho)", "For liquids and gases.",
    B="Pa: bulk modulus")
add("speed_of_sound_in_a_rod", "v = sqrt(Y/rho)", "For solids.", Y="Pa: Young's modulus")
add("intensity", "I = P/A", "Power divided by area.", A="m^2: area")
add("intensity_at_a_distance", "I = P/(4*pi*r**2)", "Sound or light that goes out in all directions.")
add("sound_level", "beta = 10*log(I/I_0)", "How loud a sound is, in decibels.",
    beta="dB signed: sound level", I_0="W/m^2: quietest sound, 1e-12 W/m^2")
add("doppler_effect", "f_o = f_s*(v + v_o)/(v - v_s)",
    "A sound is higher when it comes closer. The speeds are positive toward each other.",
    f_o="Hz: frequency that is heard", f_s="Hz: frequency of the source",
    v_o="m/s signed: speed of the listener toward the source",
    v_s="m/s signed: speed of the source toward the listener")
add("open_pipe", "f = n*v/(2*L)", "The notes of a pipe that is open at both ends, like a flute.")
add("closed_pipe", "f = n*v/(4*L)", "The notes of a pipe that is closed at one end.",
    n=": 1, 3, 5, ...")
add("mach_number", "Ma = v_object/v", "How many times faster than sound.", Ma=": Mach number",
    v_object="m/s: speed of the object")
add("shock_wave_angle", "sin(theta) = v/v_object", "The cone behind something faster than sound.",
    v_object="m/s: speed of the object", theta="deg 0 to 90: angle of the cone")
