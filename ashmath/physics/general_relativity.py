"""Equations of general relativity: curved spacetime, black holes, bent light, the universe and gravitational waves."""

from .equations import topic

__all__ = []

_HEAVY = {
    "M": "kg: mass", "r": "m: distance from the middle", "r_s": "m: Schwarzschild radius, 2*G*M/c**2",
    "m": "kg: mass of the small body", "rho": "kg/m^3: density", "p": "Pa: pressure", "z": ": redshift",
    "J": "kg m^2/s: angular momentum", "a": "m: spin parameter, J/(M*c)", "b": "m: distance at which light would pass",
    "theta": "deg: angle"}

# ---- curved spacetime ----

add = topic("curved spacetime", _HEAVY)

add("einstein_field_equation", "G_ab + Lambda*g_ab = 8*pi*G/c**4*T_ab",
    "Energy bends spacetime, for each pair of directions a and b.", G_ab="1/m^2 signed: Einstein tensor",
    Lambda="1/m^2 signed: cosmological constant", g_ab="signed: metric", T_ab="J/m^3 signed: energy-momentum tensor")
add("trace_of_the_field_equations", "R_s = 4*Lambda - 8*pi*G/c**4*T", "Light has no trace, so it makes no R.",
    R_s="1/m^2 signed: scalar curvature", Lambda="1/m^2 signed: cosmological constant",
    T="J/m^3 signed: trace of the energy-momentum tensor")
add("newtonian_limit", "g_tt = -(1 + 2*Phi/c**2)", "What Newton's gravity is in the metric.",
    g_tt="signed: part of the metric for the time", Phi="J/kg signed: gravitational potential")
add("gravitational_time_dilation", "t = t_0*sqrt(1 - 2*G*M/(r*c**2))", "Clocks go slower deep down.",
    t="s: time on a clock at r", t_0="s: time far away")
add("time_dilation_at_a_height", "Delta_t = t*g*h/c**2", "How much a clock on a tower gets ahead.",
    Delta_t="s: difference", t="s: time", g="m/s^2: gravity", h="m: height")
add("time_dilation_in_an_orbit", "t = t_0*sqrt(1 - 3*G*M/(r*c**2))", "Both gravity and the speed slow it down.",
    t="s: time on board", t_0="s: time far away")
add("gravitational_redshift", "1 + z = 1/sqrt(1 - 2*G*M/(r*c**2))", "Light loses energy on its way up.")
add("gravitational_redshift_at_a_height", "z = g*h/c**2", "Pound and Rebka measured it in a tower.",
    g="m/s^2: gravity", h="m: height")
add("geodetic_precession", "Delta_phi = 2*pi*(1 - sqrt(1 - 3*G*M/(r*c**2)))",
    "How far a gyroscope turns on each orbit.", Delta_phi="rad: angle", r="m: radius of the orbit")
add("lense_thirring_precession", "omega = 2*G*J/(c**2*r**3)", "Something heavy that spins drags space along.",
    omega="rad/s: angular velocity of the orbit's plane")
add("tidal_stretching", "a_t = 2*G*M*L/r**3", "How hard gravity pulls head and feet apart.",
    a_t="m/s^2: difference of the acceleration", L="m: length")
add("proper_distance_near_a_mass", "L = Delta_r/sqrt(1 - 2*G*M/(r*c**2))", "There is more space than it seems.",
    L="m: distance with a ruler", Delta_r="m: difference of r")
add("tolman_law", "T = T_0/sqrt(1 - 2*G*M/(r*c**2))", "Heat in balance is hotter deep down.",
    T="K: temperature at r", T_0="K: temperature far away")
add("tolman_oppenheimer_volkoff", "p_r = G*(rho + p/c**2)*(m_r + 4*pi*r**3*p/c**2)/(r**2*(1 - 2*G*m_r/(r*c**2)))",
    "How fast the pressure must fall in a heavy star.", p_r="Pa/m: how fast the pressure falls",
    m_r="kg: mass inside of r")
add("buchdahl_limit", "R_min = 9*G*M/(4*c**2)", "No star at rest can be smaller.", R_min="m: radius")
add("central_pressure_of_a_heavy_star",
    "p = rho*c**2*(1 - sqrt(1 - r_s/R_star))/(3*sqrt(1 - r_s/R_star) - 1)",
    "For the same density everywhere.", R_star="m: radius of the star")

# ---- black holes ----

add = topic("black holes", _HEAVY)

add("schwarzschild_radius", "r_s = 2*G*M/c**2", "The size of a black hole that doesn't spin.")
add("photon_sphere", "r = 3*G*M/c**2", "Where light goes in circles.")
add("innermost_stable_orbit", "r = 6*G*M/c**2", "Closer in, everything falls into the hole.")
add("black_hole_shadow", "b = 3*sqrt(3)*G*M/c**2", "The radius of its shadow, as seen from far away.")
add("spin_parameter", "a = J/(M*c)", "The spin as a length.")
add("kerr_horizon", "r = G*M/c**2 + sqrt((G*M/c**2)**2 - a**2)", "The horizon of a hole that spins.")
add("kerr_ergosphere", "r = G*M/c**2 + sqrt((G*M/c**2)**2 - a**2*cos(theta)**2)",
    "Closer in, everything turns with the hole.", theta="deg 0 to 90: angle from the axis")
add("reissner_nordstrom_horizon", "r = G*M/c**2 + sqrt((G*M/c**2)**2 - k_e*G*Q**2/c**4)",
    "The horizon of a hole with a charge.", Q="C: charge")
add("angular_velocity_of_a_horizon", "omega = a*c/(r**2 + a**2)", "How fast it drags everything around.",
    omega="rad/s: angular velocity", r="m: radius of the horizon")
add("orbital_frequency_around_a_spinning_hole", "omega = sqrt(G*M)/(r**(3/2) + a*sqrt(G*M)/c)",
    "For circles the way the hole spins.", omega="rad/s: angular velocity seen from far away")
add("energy_of_a_circle", "E = m*c**2*(1 - 2*G*M/(r*c**2))/sqrt(1 - 3*G*M/(r*c**2))",
    "The energy on a circle around a hole that doesn't spin.", E="J: energy with the one of the mass")
add("effective_potential_of_a_black_hole", "V = (1 - r_s/r)*(1 + L**2/(c*r)**2)",
    "Its bumps say where orbits can be.", V="signed: square of the energy, divided by (m*c**2)**2",
    L="m^2/s: angular momentum for each kilogram")
add("hawking_temperature", "T = hbar*c**3/(8*pi*G*M*k_B)", "Black holes aren't quite black.", T="K: temperature")
add("bekenstein_hawking_entropy", "S = k_B*c**3*A/(4*G*hbar)", "The entropy is a quarter of the area.",
    S="J/K: entropy", A="m^2: area of the horizon")
add("hawking_luminosity", "P = hbar*c**6/(15360*pi*G**2*M**2)", "The power, if only light comes out.", P="W: power")
add("evaporation_time", "t = 5120*pi*G**2*M**3/(hbar*c**4)", "How long a black hole lasts if it swallows no more matter.",
    t="s: time")
add("fall_time_to_the_singularity", "tau = pi*G*M/c**3", "The longest that you can live behind the horizon.",
    tau="s: time on your clock")
add("eddington_luminosity", "P = 4*pi*G*M*m_p*c/sigma_T", "Brighter, and the light blows the gas away.",
    P="W: power", sigma_T="m^2: Thomson cross section, 6.652e-29 m^2")
add("accretion_power", "P = eta*rate*c**2", "The light of matter that falls in.", P="W: power",
    eta="0 to 1: part of the mass that becomes light, 0.057 without spin", rate="kg/s: mass that falls in for each second")

# ---- bent light ----

add = topic("light in curved space", {**_HEAVY, "D_l": "m: distance to the lens", "D_s": "m: distance to the source",
                                      "D_ls": "m: distance from the lens to the source"})

add("light_deflection", "alpha = 4*G*M/(c**2*b)", "How far a mass bends light that passes at some distance.",
    alpha="rad: angle")
add("shapiro_delay", "Delta_t = 2*G*M/c**3*ln(4*r_1*r_2/b**2)", "Light needs longer past a mass.",
    Delta_t="s: delay", r_1="m: distance from the mass to one end", r_2="m: distance from the mass to the other end")
add("lens_equation", "theta_i = beta + theta_E**2/theta_i", "Where a mass in front makes the images of a star.",
    theta_i="rad signed: angle of an image", beta="rad: angle of the star without the lens",
    theta_E="rad: Einstein radius")
add("einstein_radius", "theta_E = sqrt(4*G*M/c**2*D_ls/(D_l*D_s))", "The ring that a star right behind a mass makes.",
    theta_E="rad: angle")
add("magnification_by_a_lens", "A = (u**2 + 2)/(u*sqrt(u**2 + 4))", "How much brighter a star gets behind a mass.",
    A=": times as bright", u=": angle to the lens, divided by the Einstein radius")
add("deflection_by_a_galaxy", "alpha = 4*pi*sigma_v**2/c**2", "The same for all distances from a round galaxy.",
    alpha="rad: angle", sigma_v="m/s: how much the speeds of its stars differ")

# ---- the universe ----

add = topic("cosmology", {
    "H": "1/s: Hubble parameter", "H_0": "1/s: Hubble constant", "rho": "kg/m^3: density", "p": "Pa signed: pressure",
    "a": ": scale factor, 1 today", "z": ": redshift", "k": "1/m^2 signed: curvature of space, for a = 1",
    "Lambda": "1/m^2 signed: cosmological constant", "Omega_m": ": part of matter", "Omega_L": ": part of dark energy",
    "Omega_r": ": part of radiation", "d": "m: distance", "t": "s: time"})

add("hubble_law", "v = H_0*d", "Galaxies that are further away move away faster.", v="m/s: speed")
add("friedmann_equation", "H**2 = 8*pi*G*rho/3 - k*c**2/a**2 + Lambda*c**2/3", "How fast the universe expands.")
add("friedmann_acceleration", "a_2/a = -4*pi*G/3*(rho + 3*p/c**2) + Lambda*c**2/3",
    "Matter slows the expansion down, and dark energy speeds it up.",
    a_2="1/s^2 signed: second derivative of the scale factor")
add("fluid_equation", "rho_t = -3*H*(rho + p/c**2)", "How everything thins out.",
    rho_t="kg/(m^3 s) signed: change of the density")
add("critical_density_of_the_universe", "rho = 3*H**2/(8*pi*G)", "With this density, space is flat.")
add("density_parameter", "Omega = 8*pi*G*rho/(3*H**2)", "The density as a part of the critical one.", Omega=": part")
add("scale_factor_and_redshift", "a = 1/(1 + z)", "How large the universe was when the light left.")
add("expansion_rate", "H = H_0*sqrt(Omega_m*(1 + z)**3 + Omega_r*(1 + z)**4 + Omega_L)",
    "For flat space.")
add("equation_of_state", "p = w*rho*c**2", "0 for matter, 1/3 for light and -1 for dark energy.",
    w="signed: equation of state")
add("density_and_scale_factor", "rho = rho_0*a**(-3*(1 + w))", "How the density changes as the universe grows.",
    rho_0="kg/m^3: density today", w="signed: equation of state")
add("scale_factor_with_matter", "a = (3*H_0*t/2)**(2/3)", "For flat space with nothing but matter.")
add("scale_factor_with_radiation", "a = sqrt(2*H_0*t)", "For flat space with nothing but light.")
add("scale_factor_with_dark_energy", "a = a_0*exp(H*t)", "For empty space with a cosmological constant.",
    a_0=": scale factor at the start")
add("age_of_a_flat_universe", "t = 2/(3*H_0*sqrt(Omega_L))*asinh(sqrt(Omega_L/Omega_m))",
    "With matter and a cosmological constant.")
add("deceleration_parameter", "q = Omega_m/2 + Omega_r - Omega_L", "Below 0 if the expansion speeds up.",
    q="signed: deceleration")
add("dark_energy_density", "rho = Lambda*c**2/(8*pi*G)", "The density of a cosmological constant.",
    Lambda="1/m^2: cosmological constant")
add("de_sitter_horizon", "r = sqrt(3/Lambda)", "The distance beyond which nothing can reach us.", r="m: distance",
    Lambda="1/m^2: cosmological constant")
add("cosmic_background_temperature", "T = T_0*(1 + z)", "The universe was hotter.", T="K: temperature then",
    T_0="K: temperature today, 2.7255 K")
add("luminosity_distance", "F = L/(4*pi*d**2)", "The distance by how bright something looks.",
    F="W/m^2: brightness", L="W: power of the light", d="m: luminosity distance")
add("distance_duality", "d = (1 + z)**2*d_A", "The two ways to measure a distance.", d="m: luminosity distance",
    d_A="m: angular diameter distance")
add("angular_size_in_the_universe", "theta = D/d_A", "How large something looks.", theta="rad: angle", D="m: size",
    d_A="m: angular diameter distance")

# ---- gravitational waves ----

add = topic("gravitational waves", {
    "m_1": "kg: first mass", "m_2": "kg: second mass", "M_c": "kg: chirp mass", "f": "Hz: frequency of the waves",
    "d": "m: distance to them", "r": "m: distance between the two", "P": "W: power", "h": ": strain"})

add("chirp_mass", "M_c = (m_1*m_2)**(3/5)/(m_1 + m_2)**(1/5)", "The mass that the waves of two stars show.")
add("power_of_gravitational_waves", "P = 32*G**4*(m_1*m_2)**2*(m_1 + m_2)/(5*c**5*r**5)",
    "What two stars on a circle lose.")
add("power_with_an_eccentricity",
    "P = P_0*(1 + 73*e_o**2/24 + 37*e_o**4/96)/(1 - e_o**2)**(7/2)", "Stretched orbits lose much more.",
    P_0="W: power for a circle", e_o="0 to 1: eccentricity")
add("time_to_merge", "t = 5*c**5*r**4/(256*G**3*m_1*m_2*(m_1 + m_2))", "How long two stars on a circle still have.",
    t="s: time")
add("strain_of_a_binary", "h = 4/d*(G*M_c/c**2)**(5/3)*(pi*f/c)**(2/3)", "How much the waves stretch space.")
add("chirp", "f_t = 96/5*pi**(8/3)*(G*M_c/c**3)**(5/3)*f**(11/3)", "How fast the tone goes up.",
    f_t="Hz/s: change of the frequency")
add("frequency_before_the_merger", "f = 1/pi*(5/(256*t))**(3/8)*(G*M_c/c**3)**(-5/8)",
    "The tone at some time before they meet.", t="s: time that is left")
add("frequency_at_the_last_orbit", "f = c**3/(6*sqrt(6)*pi*G*M)", "Then they fall together.", M="kg: both masses together")
add("change_of_a_detector", "Delta_L = h*L", "How much longer an arm gets, from its middle to the ends.",
    Delta_L="m: change of the length", L="m: length")
add("energy_flux_of_a_gravitational_wave", "S = pi*c**3*f**2*h**2/(4*G)", "Even weak waves carry much energy.",
    S="W/m^2: power per area")
add("energy_lost_in_a_merger", "E = (m_1 + m_2 - M)*c**2", "The mass that is missing went away as waves.",
    E="J: energy", M="kg: mass of what is left")
