"""Equations of electromagnetic waves, optics, nonlinear optics, wave motion and acoustics."""

from .equations import topic

__all__ = []

# ---- electromagnetic waves and fields ----

add = topic("electromagnetic waves", {
    "f": "Hz: frequency", "omega": "rad/s: angular frequency", "E": "V/m: electric field",
    "B": "T: magnetic field", "P": "W: power", "sigma_c": "S/m: conductivity",
    "mu_r": ": relative permeability", "epsilon_r": ": relative permittivity", "wavelength": "m: wavelength",
    "L": "H/m: inductance per length", "C": "F/m: capacitance per length", "Z_0": "ohm: impedance of the line",
    "Z_L": "ohm: impedance at its end", "a": "m: inner radius", "b": "m: outer radius",
    "q": "C: size of the charge", "r": "m: distance"})

add("electric_displacement", "D = epsilon_r*epsilon_0*E", "The field that only free charges make.",
    D="C/m^2: electric displacement")
add("magnetic_field_strength", "B = mu_r*mu_0*H", "The field that only free currents make.",
    H="A/m: magnetic field strength")
add("electric_polarization", "P_e = (epsilon_r - 1)*epsilon_0*E", "How far a field pulls the charges in a material apart.",
    P_e="C/m^2 signed: polarization")
add("magnetization", "M = (mu_r - 1)*H", "How strongly a material becomes a magnet.",
    M="A/m signed: magnetization", H="A/m: magnetic field strength")
add("clausius_mossotti", "(epsilon_r - 1)/(epsilon_r + 2) = n*alpha/(3*epsilon_0)",
    "The dielectric constant from the atoms.", n="1/m^3: atoms per volume",
    alpha="C m^2/V: polarizability of one atom")
add("speed_of_light_in_a_medium", "v = c/sqrt(epsilon_r*mu_r)", "Waves in any material that doesn't conduct.",
    v="m/s: speed")
add("impedance_of_a_medium", "Z = sqrt(mu_0*mu_r/(epsilon_0*epsilon_r))", "E divided by H in a wave, 377 ohms in empty space.",
    Z="ohm: impedance")
add("conduction_in_a_material", "J = sigma_c*E", "The current in each part of a conductor.", J="A/m^2: current density")
add("charge_relaxation_time", "tau = epsilon_r*epsilon_0/sigma_c", "How fast charge leaves the inside of a conductor.",
    tau="s: time until 1/e is left")
add("skin_depth", "delta = 1/sqrt(pi*f*mu_r*mu_0*sigma_c)", "How deep fast currents go into a good conductor.",
    delta="m: depth")
add("larmor_formula", "P = q**2*a**2/(6*pi*epsilon_0*c**3)", "A charge that is accelerated sends out light.",
    a="m/s^2: acceleration")
add("relativistic_larmor_formula", "P = q**2*a**2*gamma**4/(6*pi*epsilon_0*c**3)",
    "The same for a fast charge that goes around in a circle, as in a synchrotron.", a="m/s^2: acceleration",
    gamma=": Lorentz factor")
add("electric_dipole_radiation", "P = p**2*omega**4/(12*pi*epsilon_0*c**3)", "The power of a small antenna. The fourth power makes the sky blue.",
    p="C m: largest dipole moment")
add("magnetic_dipole_radiation", "P = mu_0*m**2*omega**4/(12*pi*c**3)", "The power of a small loop, or of a pulsar.",
    m="A m^2: largest magnetic moment")
add("radiation_resistance_of_a_short_antenna", "R = 2*pi/3*sqrt(mu_0/epsilon_0)*(l/wavelength)**2",
    "What a short antenna with the same current everywhere looks like to its wire.", R="ohm: resistance", l="m: length")
add("friis_equation", "P_r = P*G_t*G_r*(wavelength/(4*pi*r))**2", "The power that one antenna gets from another.",
    P="W: power sent", P_r="W: power received", G_t=": gain of the sender", G_r=": gain of the receiver")
add("antenna_gain", "G = 4*pi*A/wavelength**2", "A dish collects more at short wavelengths.", G=": gain",
    A="m^2: effective area")
add("radar_equation", "P_r = P*G**2*wavelength**2*sigma_r/((4*pi)**3*r**4)", "The echo of a radar.",
    P="W: power sent", P_r="W: power received", G=": gain", sigma_r="m^2: radar cross-section")
add("field_of_an_electric_dipole_on_its_axis", "E = p/(2*pi*epsilon_0*r**3)", "It falls faster than that of a charge.",
    p="C m: dipole moment")
add("energy_of_an_electric_dipole", "U = -p*E*cos(theta)", "It is lowest along the field.", U="J signed: energy",
    p="C m: dipole moment", theta="deg: angle between them")
add("energy_of_a_magnetic_dipole", "U = -m*B*cos(theta)", "A compass needle points along the field.",
    U="J signed: energy", m="A m^2: magnetic moment", theta="deg: angle between them")
add("mirror_charge_force", "F = q**2/(16*pi*epsilon_0*d**2)", "A charge is pulled to a metal wall.", F="N: force",
    d="m: distance to the wall")
add("plasma_frequency", "omega = sqrt(n_e*e**2/(epsilon_0*m_e))", "Slower waves can't get into a plasma or metal.",
    n_e="1/m^3: electrons per volume")
add("debye_length", "l_D = sqrt(epsilon_0*k_B*T/(n_e*e**2))", "How far a charge is felt in a plasma.",
    l_D="m: Debye length", T="K: temperature of the electrons", n_e="1/m^3: electrons per volume")
add("alfven_speed", "v = B/sqrt(mu_0*rho)", "Waves along magnetic field lines in a plasma.", v="m/s: speed",
    rho="kg/m^3: density")
add("magnetic_pressure", "p = B**2/(2*mu_0)", "Magnetic fields push.", p="Pa: pressure")
add("waveguide_cutoff", "f = c/2*sqrt((m/a)**2 + (n/b)**2)", "The lowest frequency of a mode in a metal pipe. See Waveguide.",
    m=": half waves along the width", n=": half waves along the height", a="m: width", b="m: height")
add("transmission_line_impedance", "Z_0 = sqrt(L/C)", "The impedance of a cable without losses.")
add("transmission_line_speed", "v = 1/sqrt(L*C)", "The speed of signals in a cable.", v="m/s: speed")
add("coaxial_cable_impedance", "Z_0 = sqrt(mu_0/(epsilon_0*epsilon_r))*ln(b/a)/(2*pi)", "50 or 75 ohms for most cables.")
add("reflection_at_the_end_of_a_line", "Gamma = (Z_L - Z_0)/(Z_L + Z_0)", "A cable without the right end gives an echo.",
    Gamma="-1 to 1: reflected voltage, as a part")
add("standing_wave_ratio", "S = (1 + Gamma)/(1 - Gamma)", "The highest voltage on a line divided by the lowest.",
    S=": standing wave ratio", Gamma="0 to 1: size of the reflection")
add("quarter_wave_transformer", "Z_0 = sqrt(Z_1*Z_L)", "A piece of line that joins two others without an echo.",
    Z_1="ohm: impedance of the other line")
add("vector_potential_momentum", "p = m*v + q*A", "The momentum of a charge in a magnetic field.", p="kg m/s signed: canonical momentum",
    m="kg: mass", v="m/s signed: velocity", q="C signed: charge", A="T m signed: vector potential")

# ---- optics ----

add = topic("optics", {
    "wavelength": "m: wavelength", "n": ": index of refraction", "n_1": ": index in front",
    "n_2": ": index behind", "d": "m: thickness", "D": "m: diameter", "f": "m: focal length",
    "I": "W/m^2: intensity", "I_0": "W/m^2: intensity at the start", "w_0": "m: waist radius",
    "z_R": "m: Rayleigh range", "R": "0 to 1: reflected part", "N": ": number of lines",
    "m": ": number of the bright line", "NA": ": numerical aperture"})

add("normal_reflectance", "R = ((n_1 - n_2)/(n_1 + n_2))**2", "How much light a surface reflects, straight on.")
add("optical_path_length", "l = n*d", "How long the way seems to the phase of light.", l="m: optical path length")
add("cauchys_equation", "n = A + B/wavelength**2", "The index of glass for visible light.", A=": first constant",
    B="m^2: second constant")
add("prism_minimum_deviation", "n*sin(alpha/2) = sin((alpha + delta)/2)", "Measures the index of a prism.",
    alpha="deg: angle of the prism", delta="deg: smallest deviation")
add("numerical_aperture", "NA = n*sin(theta)", "How wide a cone of light a lens takes in.", theta="deg 0 to 90: half the angle of the cone")
add("fiber_numerical_aperture", "NA = sqrt(n_1**2 - n_2**2)", "The light that a fiber holds.", n_1=": index of the core",
    n_2=": index around it")
add("fiber_v_number", "V = 2*pi*a/wavelength*NA", "Below 2.405 a fiber has only one mode.", V=": V number", a="m: radius of the core")
add("f_number", "N_f = f/D", "Small numbers give bright pictures.", N_f=": f-number")
add("abbe_resolution", "d = wavelength/(2*NA)", "The smallest thing that a microscope shows.", d="m: distance of two points")
add("hyperfocal_distance", "H = f**2/(N_f*c_s) + f", "Focus here and all far things look sharp.", H="m: distance",
    N_f=": f-number", c_s="m: size of a spot that still looks sharp")
add("grating_resolving_power", "wavelength/Delta_wavelength = m*N", "The smallest difference in color a grating shows.",
    Delta_wavelength="m: difference of the wavelengths")
add("grating_at_an_angle", "d*(sin(theta_i) + sin(theta_m)) = m*wavelength", "A grating with light from the side.",
    d="m: distance of the lines", theta_i="deg -90 to 90: angle of the light", theta_m="deg -90 to 90: angle of the bright line")
add("fresnel_number", "F = a**2/(L*wavelength)", "Far below 1 the pattern is that of a screen far away.", F=": Fresnel number",
    a="m: radius of the opening", L="m: distance of the screen")
add("fabry_perot_transmission", "T = 1/(1 + 4*R/(1 - R)**2*sin(delta/2)**2)", "Light between two mirrors.",
    T="0 to 1: part that gets through", delta="deg: phase of one way there and back")
add("finesse", "F = pi*sqrt(R)/(1 - R)", "How sharp the lines between two mirrors are.", F=": finesse")
add("free_spectral_range", "Delta_f = c/(2*n*d)", "The distance of the frequencies between two mirrors.",
    Delta_f="Hz: distance of two lines", d="m: distance of the mirrors")
add("michelson_fringes", "2*d = N*wavelength", "Counts wavelengths while a mirror moves.", d="m: how far the mirror moved")
add("coherence_length", "l_c = wavelength**2/Delta_wavelength", "How far light stays in step with itself.",
    l_c="m: coherence length", Delta_wavelength="m: width of the spectrum")
add("quarter_wave_coating", "n*d = wavelength/4", "A layer that stops reflections.", n=": index of the layer")
add("quarter_wave_coating_index", "n = sqrt(n_1*n_2)", "The best index for that layer.", n=": index of the layer")
add("wave_plate_delay", "delta = 2*pi*Delta_n*d/wavelength", "How far one polarization falls behind.",
    delta="rad: delay", Delta_n=": difference of the two indices")
add("optical_rotation", "alpha = alpha_s*l*c_m", "Sugar water turns polarized light.", alpha="deg: angle",
    alpha_s="deg m^2/kg: specific rotation", l="m: length", c_m="kg/m^3: concentration")
add("faraday_effect", "beta = V*B*d", "A magnetic field turns polarized light.", beta="rad: angle",
    V="rad/(T m): Verdet constant", B="T: magnetic field")
add("degree_of_polarization", "P = (I_max - I_min)/(I_max + I_min)", "From the brightest and darkest a filter shows.",
    P="0 to 1: degree of polarization", I_max="W/m^2: brightest", I_min="W/m^2: darkest")
add("beer_lambert_law", "I = I_0*exp(-alpha*d)", "Light gets weaker in what absorbs it.", alpha="1/m: absorption coefficient")
add("absorption_and_extinction", "alpha = 4*pi*k/wavelength", "Absorption from the imaginary part of the index.",
    alpha="1/m: absorption coefficient", k=": imaginary part of the index")
add("rayleigh_range", "z_R = pi*w_0**2*n/wavelength", "How far a laser beam stays thin.")
add("beam_radius", "w = w_0*sqrt(1 + (z/z_R)**2)", "The radius of a laser beam. See GaussianBeam.", w="m: radius", z="m signed: distance from the waist")
add("beam_divergence", "theta = wavelength/(pi*w_0*n)", "Thin beams spread fast.", theta="rad: half the angle")
add("focused_spot", "w_1 = wavelength*f/(pi*w)", "The waist behind a lens.", w_1="m: radius of the spot", w="m: radius at the lens")
add("laser_threshold_gain", "g = alpha - ln(R_1*R_2)/(2*L)", "The gain at which a laser starts.", g="1/m: gain", alpha="1/m: loss",
    R_1="0 to 1: reflected by the first mirror", R_2="0 to 1: reflected by the second mirror", L="m: length")
add("group_velocity_from_index", "v_g = c/n_g", "The speed of a pulse.", v_g="m/s: group velocity", n_g=": group index")
add("rayleigh_scattering", "sigma_s = 2*pi**5/3*D**6/wavelength**4*((n**2 - 1)/(n**2 + 2))**2",
    "Small balls scatter blue light the most.", sigma_s="m^2: cross-section", D="m: diameter of the ball")

# ---- nonlinear optics ----

add = topic("nonlinear optics", {
    "wavelength": "m: wavelength", "I": "W/m^2: intensity", "E": "V/m: electric field", "n": ": index of refraction",
    "n_2": "m^2/W: nonlinear index", "L": "m: length", "P": "W: power", "Delta_k": "1/m signed: mismatch of the wave numbers",
    "gamma": "1/(W m): nonlinear coefficient", "beta_2": "s^2/m: size of the dispersion",
    "tau": "s: length of the pulse", "g": "m/W: gain coefficient", "A_eff": "m^2: area of the light in the fiber"})

add("second_order_polarization", "P_2 = 2*epsilon_0*d*E**2", "What a strong field does in a crystal without a center.",
    P_2="C/m^2 signed: polarization", d="m/V signed: nonlinear coefficient")
add("third_order_polarization", "P_3 = epsilon_0*chi_3*E**3", "What it does in every material.",
    P_3="C/m^2 signed: polarization", chi_3="m^2/V^2 signed: third-order susceptibility")
add("sum_frequency", "1/wavelength_3 = 1/wavelength_1 + 1/wavelength_2", "Two colors make a third one.",
    wavelength_1="m: first wavelength", wavelength_2="m: second wavelength", wavelength_3="m: new wavelength")
add("difference_frequency", "1/wavelength_3 = 1/wavelength_1 - 1/wavelength_2", "The difference of two colors.",
    wavelength_1="m: shorter wavelength", wavelength_2="m: longer wavelength", wavelength_3="m: new wavelength")
add("second_harmonic_efficiency", "eta = 8*pi**2*d**2*L**2*I/(epsilon_0*c*n**3*wavelength**2)",
    "How much light is doubled, while that is little. See second_harmonic.", eta=": doubled part", d="m/V: nonlinear coefficient")
add("second_harmonic_coherence_length", "L_c = wavelength/(4*(n_b - n_a))", "How far old and new light stay in step.",
    L_c="m: coherence length", n_a=": index for the old light", n_b=": index for the new light")
add("quasi_phase_matching", "Lambda = 2*pi/Delta_k", "How often to flip a crystal so that the light stays in step.",
    Lambda="m: period", Delta_k="1/m: mismatch of the wave numbers")
add("kerr_effect", "n = n_0 + n_2*I", "Bright light makes glass slower.", n_0=": index in weak light")
add("nonlinear_index_from_susceptibility", "n_2 = 3*chi_3/(4*n**2*epsilon_0*c)", "The nonlinear index from chi 3.",
    chi_3="m^2/V^2: third-order susceptibility")
add("kerr_electro_optic_effect", "Delta_n = wavelength*K_e*E**2", "A field makes a liquid split light in two.",
    Delta_n=": difference of the indices", K_e="m/V^2: Kerr constant")
add("pockels_effect", "Delta_n = n**3*r_p*E/2", "A field changes the index of a crystal.", Delta_n=": change of the index",
    r_p="m/V: electro-optic coefficient")
add("half_wave_voltage", "V_pi = wavelength*d/(n**3*r_p*L)", "The voltage that switches a light modulator.", V_pi="V: voltage",
    d="m: distance of the plates", r_p="m/V: electro-optic coefficient")
add("nonlinear_phase", "phi = 2*pi*n_2*I*L/wavelength", "How far bright light falls behind, also called the B integral.", phi="rad: phase")
add("critical_power_of_self_focusing", "P = 0.148*wavelength**2/(n*n_2)", "Beams with more power than this collapse.")
add("fiber_nonlinear_coefficient", "gamma = 2*pi*n_2/(wavelength*A_eff)", "How strongly a fiber changes light.")
add("dispersion_length", "L_D = tau**2/beta_2", "How far a pulse goes before it gets much longer.", L_D="m: dispersion length")
add("nonlinear_length", "L_N = 1/(gamma*P)", "How far a pulse goes before it gets new colors.", L_N="m: nonlinear length")
add("gaussian_pulse_spreading", "tau_1 = tau*sqrt(1 + (beta_2*L/tau**2)**2)", "How a pulse gets longer.", tau_1="s: length at the end")
add("soliton_peak_power", "P = N**2*beta_2/(gamma*tau**2)", "A pulse in a fiber that keeps its shape, for N = 1. See fiber_pulse.",
    N=": order of the soliton")
add("soliton_period", "z_0 = pi/2*tau**2/beta_2", "After this way a higher soliton looks as at the start.", z_0="m: period")
add("two_photon_absorption", "I = I_0/(1 + beta*L*I_0)", "Only bright light is absorbed.", I="W/m^2: intensity at the end",
    I_0="W/m^2: intensity at the start", beta="m/W: two-photon coefficient")
add("saturable_absorption", "alpha = alpha_0/(1 + I/I_s)", "Bright light makes some things clear.", alpha="1/m: absorption",
    alpha_0="1/m: absorption of weak light", I_s="W/m^2: saturation intensity")
add("raman_gain", "P_s = P_0*exp(g*P*L/A_eff)", "A pump beam makes a redder beam stronger.", P_s="W: signal at the end",
    P_0="W: signal at the start", P="W: power of the pump")
add("raman_shift", "1/wavelength_s = 1/wavelength - nu", "Molecules take some energy from light.",
    wavelength_s="m: new wavelength", nu="1/m: Raman shift")
add("brillouin_shift", "f_B = 2*n*v/wavelength", "Light that comes back from sound waves.", f_B="Hz: shift", v="m/s: speed of sound")

# ---- waves of every kind ----

add = topic("wave motion", {
    "k": "rad/m: wave number", "omega": "rad/s: angular frequency", "wavelength": "m: wavelength", "v": "m/s: speed",
    "h": "m: depth", "gamma": "N/m: surface tension", "rho": "kg/m^3: density", "f": "Hz: frequency",
    "A": "m: amplitude", "v_g": "m/s signed: group velocity"})

add("phase_velocity", "v = omega/k", "The speed of the crests.", v="m/s: phase velocity")
add("group_velocity", "v_g = derivative(omega)(k)", "The speed of a packet of waves. See DispersionRelation.", law=True)
add("deep_water_wave_speed", "v = sqrt(g*wavelength/(2*pi))", "Long waves on the sea are faster.")
add("shallow_water_wave_speed", "v = sqrt(g*h)", "Waves that are much longer than the depth, like a tsunami.")
add("water_wave_dispersion", "omega**2 = (g*k + gamma*k**3/rho)*tanh(k*h)", "Waves on water of any depth, down to ripples.")
add("capillary_wave_speed", "v = sqrt(2*pi*gamma/(rho*wavelength))", "Tiny ripples, which are faster if they are shorter.")
add("water_wave_energy", "E_A = rho*g*a_w**2/2", "The energy on each square meter of the sea.", E_A="J/m^2: energy per area",
    a_w="m: amplitude")
add("bar_bending_wave_speed", "v = sqrt(omega)*(Y*I_A/(rho*A_c))**(1/4)", "High notes are faster in a bar that bends.",
    Y="Pa: Young's modulus", I_A="m^4: second moment of area", A_c="m^2: cross-sectional area")
add("elastic_p_wave_speed", "v = sqrt((K + 4*G_s/3)/rho)", "The first waves of an earthquake.", K="Pa: bulk modulus", G_s="Pa: shear modulus")
add("elastic_s_wave_speed", "v = sqrt(G_s/rho)", "The second waves of an earthquake.", G_s="Pa: shear modulus")
add("lattice_wave", "omega = 2*sqrt(k_s/m)*abs(sin(k*a/2))", "Waves in a row of atoms.", k_s="N/m: stiffness between two atoms",
    m="kg: mass of an atom", a="m: distance of the atoms", k="rad/m signed: wave number")
add("circular_drum_frequency", "f = 2.404825557695773*sqrt(T_l/sigma_m)/(2*pi*r)", "The lowest note of a drum. See Drum.",
    T_l="N/m: tension", sigma_m="kg/m^2: mass per area", r="m: radius")
add("rectangular_membrane_frequency", "f = sqrt(T_l/sigma_m)/2*sqrt((m/a)**2 + (n/b)**2)", "The notes of a skin with four corners.",
    T_l="N/m: tension", sigma_m="kg/m^2: mass per area", m=": half waves along the first side", n=": half waves along the second side",
    a="m: first side", b="m: second side")
add("stiff_string_frequency", "f_n = n*f*sqrt(1 + B_s*n**2)", "Why pianos are tuned a little wide.", f_n="Hz: frequency of the overtone",
    n=": number of the overtone", B_s=": stiffness of the string")
add("reflection_of_a_string_wave", "A_r = A*(v_2 - v_1)/(v_2 + v_1)", "Where two strings are joined, a part comes back.",
    A_r="m signed: reflected amplitude", v_1="m/s: speed in the first string", v_2="m/s: speed in the second string")
add("two_wave_interference", "I = I_1 + I_2 + 2*sqrt(I_1*I_2)*cos(phi)", "Two waves can add up or cancel.", I="W/m^2: intensity",
    I_1="W/m^2: first intensity", I_2="W/m^2: second intensity", phi="deg: phase between them")
add("bandwidth_theorem", "Delta_omega*Delta_t = 1/2", "The best possible: short pulses need many frequencies.",
    Delta_omega="rad/s: spread of the frequency", Delta_t="s: spread in time")

# ---- acoustics ----

add = topic("acoustics", {
    "p": "Pa: sound pressure", "rho": "kg/m^3: density", "v": "m/s: speed of sound", "f": "Hz: frequency",
    "I": "W/m^2: intensity", "V": "m^3: volume", "A": "m^2: area", "L": "m: length", "r": "m: distance",
    "Z": "Pa s/m: impedance", "Z_1": "Pa s/m: impedance in front", "Z_2": "Pa s/m: impedance behind",
    "u": "m/s: speed of the air's swing", "omega": "rad/s: angular frequency", "T_60": "s: reverberation time"})

add("acoustic_impedance", "Z = rho*v", "Pressure divided by the speed of the swing.")
add("sound_pressure_and_velocity", "p = rho*v*u", "Loud sound moves the air faster.")
add("sound_pressure_and_displacement", "p = rho*v*omega*s", "How far the air swings.", s="m: how far the air swings")
add("sound_intensity_from_pressure", "I = p**2/(rho*v)", "The power that sound carries, from its effective pressure.",
    p="Pa: effective sound pressure")
add("sound_pressure_level", "L_p = 20*log(p/p_0)", "In decibels, where p_0 is 20 uPa.", L_p="signed: level in dB",
    p="Pa: effective sound pressure", p_0="Pa: reference pressure")
add("sound_level_at_a_distance", "L_2 = L_1 - 20*log(r_2/r_1)", "6 decibels less for twice the distance.", L_1="signed: level in dB at r_1",
    L_2="signed: level in dB at r_2", r_1="m: first distance", r_2="m: second distance")
add("sound_power_level", "L_W = 10*log(P/P_0)", "The loudness of a machine itself, where P_0 is 1 pW.", L_W="signed: level in dB",
    P="W: power", P_0="W: reference power")
add("sound_reflection", "R = ((Z_2 - Z_1)/(Z_2 + Z_1))**2", "The part that comes back from a surface, as in ultrasound pictures.",
    R="0 to 1: reflected part")
add("sound_transmission", "T = 4*Z_1*Z_2/(Z_1 + Z_2)**2", "The part that goes through a surface.", T="0 to 1: part that goes through")
add("sabines_formula", "T_60 = 24*ln(10)*V/(v*A)", "How long a room echoes, until 60 dB less.", A="m^2: area that absorbs")
add("eyrings_formula", "T_60 = -24*ln(10)*V/(v*S*ln(1 - alpha))", "The same for a room that absorbs a lot.", S="m^2: area of all walls",
    alpha="0 to 1: part that the walls absorb")
add("schroeder_frequency", "f = 2000*sqrt(T_60*V_n)", "Above it a room has so many notes that they blend.",
    f=": frequency in Hz", T_60=": reverberation time in s", V_n=": 1 divided by the volume in m^3")
add("room_mode", "f = v/2*sqrt((l/L_x)**2 + (m/L_y)**2 + (n/L_z)**2)", "The notes of a room. See Room.", l=": half waves along the length",
    m=": half waves along the width", n=": half waves along the height", L_x="m: length", L_y="m: width", L_z="m: height")
add("helmholtz_resonator", "f = v/(2*pi)*sqrt(A/(V*L))", "The note of a bottle.", A="m^2: area of the neck", L="m: length of the neck, with a bit more at its ends")
add("open_pipe_end_correction", "L_e = L + 0.6133*a", "An open pipe seems longer than it is.", L_e="m: length to calculate with", a="m: radius")
add("doppler_effect_of_an_echo", "Delta_f = 2*f*u*cos(theta)/v", "Measures how fast blood flows or cars go.", Delta_f="Hz signed: change of the frequency",
    u="m/s signed: speed towards you", theta="deg: angle between them")
add("mass_law_of_walls", "D_s = 20*log(pi*f*m_A/(rho*v))", "Heavy walls stop more sound.", D_s="signed: loss in dB", m_A="kg/m^2: mass per area")
add("equal_tempered_note", "f = f_0*2**(n/12)", "12 equal steps make an octave.", f_0="Hz: first note", n="signed: number of half steps")
add("cents", "c_t = 1200*ln(f_2/f_1)/ln(2)", "100 cents are a half step.", c_t="signed: interval in cents", f_1="Hz: first frequency", f_2="Hz: second frequency")
add("piston_near_field", "N = D**2*f/(4*v)", "Up to here an ultrasound beam stays narrow.", N="m: length of the near field", D="m: diameter")
add("acoustic_radiation_of_a_small_ball", "P = 2*pi*rho*v*u**2*r**4*omega**2/v**2", "Small loudspeakers are bad at low notes.", P="W: power",
    u="m/s: largest speed of its surface", r="m: its radius")
