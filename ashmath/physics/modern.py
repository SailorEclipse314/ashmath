"""Equations of light, relativity, quantum physics and nuclei."""

from .equations import topic

__all__ = []

# ---- light ----

add = topic("light", {
    "f": "m signed: focal length, negative for a diverging lens or mirror",
    "d_o": "m signed: distance of the object",
    "d_i": "m signed: distance of the image, negative for a virtual one",
    "n": ": refractive index", "n_1": ": refractive index of the first material",
    "n_2": ": refractive index of the second material", "wavelength": "m: wavelength",
    "m": ": 0, 1, 2, ...", "I": "W/m^2: intensity", "d": "m: distance of the slits",
    "theta": "deg 0 to 90: angle from the middle", "L": "m: distance to the screen",
    "M": "signed: magnification, negative if it is upside down"})

add("light_wavelength_and_frequency", "c = wavelength*f", "For light in empty space.",
    f="Hz: frequency")
add("light_wave_fields", "E = c*B", "The two fields of a light wave.", E="N/C: electric field",
    B="T: magnetic field")
add("light_speed_from_fields", "c = 1/sqrt(epsilon_0*mu_0)",
    "Light is a wave of electric and magnetic fields.")
add("light_wave_intensity", "I = epsilon_0*c*E_max**2/2", "How bright a light wave is.",
    E_max="N/C: greatest electric field")
add("poynting_vector", "S = E*B/mu_0", "The power that light carries through each square meter.",
    S="W/m^2: power per area", E="N/C: electric field", B="T: magnetic field")
add("radiation_pressure", "p = I/c", "Light pushes on what absorbs it, and twice as much on a mirror.",
    p="Pa: pressure")
add("law_of_reflection", "theta_r = theta_i", "Light leaves a mirror at the angle it came.",
    theta_i="deg 0 to 90: angle in", theta_r="deg 0 to 90: angle out")
add("index_of_refraction", "n = c/v", "Light is slower in glass and water.",
    v="m/s: speed of light in the material")
add("snells_law", "n_1*sin(theta_1) = n_2*sin(theta_2)", "How light bends when it goes into glass.",
    theta_1="deg 0 to 90: angle in the first material",
    theta_2="deg 0 to 90: angle in the second material")
add("critical_angle", "sin(theta_c) = n_2/n_1", "Beyond this angle all light stays inside.",
    theta_c="deg 0 to 90: critical angle")
add("wavelength_in_a_material", "wavelength_n = wavelength/n", "It is shorter than in empty space.",
    wavelength_n="m: wavelength in the material")
add("brewsters_angle", "tan(theta_B) = n_2/n_1", "Reflected light is polarized at this angle.",
    theta_B="deg 0 to 90: Brewster's angle")
add("maluss_law", "I = I_0*cos(theta)**2", "Polarized light through a second filter.",
    I_0="W/m^2: intensity before", theta="deg 0 to 90: angle between the filters")
add("thin_lens_equation", "1/f = 1/d_o + 1/d_i", "Where a lens makes the image.")
add("mirror_equation", "1/f = 1/d_o + 1/d_i", "Where a curved mirror makes the image.")
add("mirror_focal_length", "f = R/2", "Half the radius of a curved mirror.",
    R="m signed: radius, negative for a convex mirror")
add("magnification", "M = -d_i/d_o", "How large the image is.")
add("image_height", "h_i = M*h_o", "The size of the image.", h_i="m signed: height of the image",
    h_o="m signed: height of the object")
add("lensmakers_equation", "1/f = (n - 1)*(1/R_1 - 1/R_2)", "The focal length from the shape.",
    R_1="m signed: radius of the first side",
    R_2="m signed: radius of the second side, negative if it bulges out")
add("lens_power", "P = 1/f", "In diopters, as for glasses.", P="dpt signed: power")
add("lenses_in_contact", "1/f = 1/f_1 + 1/f_2", "Two thin lenses together.",
    f_1="m signed: first focal length", f_2="m signed: second focal length")
add("magnifying_glass", "M = near/f", "For an eye that is relaxed.", M=": magnification",
    f="m: focal length", near="m: nearest distance the eye sees sharply, about 25 cm")
add("telescope_magnification", "M = -f_o/f_e", "How much larger things look.",
    f_o="m: focal length of the objective", f_e="m: focal length of the eyepiece")
add("microscope_magnification", "M = -L*near/(f_o*f_e)", "How much larger things look.",
    L="m: length of the tube", near="m: nearest distance the eye sees sharply, about 25 cm",
    f_o="m: focal length of the objective", f_e="m: focal length of the eyepiece")
add("double_slit_bright", "d*sin(theta) = m*wavelength", "Where two slits give bright lines.")
add("double_slit_dark", "d*sin(theta) = (m + 1/2)*wavelength", "Where two slits give dark lines.")
add("double_slit_position", "y = m*wavelength*L/d", "Where the bright lines are on a screen far away.",
    y="m: distance from the middle")
add("diffraction_grating", "d*sin(theta) = m*wavelength", "Where many slits give bright lines.",
    d="m: distance between the lines of the grating")
add("single_slit_dark", "a*sin(theta) = m*wavelength", "Where one slit gives dark lines.",
    a="m: width of the slit", m=": 1, 2, 3, ...")
add("thin_film_bright", "2*n*t = (m + 1/2)*wavelength",
    "The colors of a soap bubble: a thin film with air on both sides.",
    t="m: thickness of the film")
add("rayleigh_criterion", "sin(theta) = 1.22*wavelength/D",
    "The closest two stars that a telescope can tell apart.", theta="deg 0 to 90: smallest angle",
    D="m: diameter of the opening")
add("braggs_law", "2*d*sin(theta) = m*wavelength", "X-rays that a crystal reflects.",
    d="m: distance between the layers", m=": 1, 2, 3, ...",
    theta="deg 0 to 90: angle from the layers")

# ---- relativity ----

add = topic("relativity", {
    "v": "m/s: speed", "gamma": ": Lorentz factor", "m": "kg: mass", "E": "J: total energy",
    "p": "kg m/s: momentum", "K": "J: kinetic energy"})

add("lorentz_factor", "gamma = 1/sqrt(1 - v**2/c**2)", "How strong the effects of relativity are.")
add("time_dilation", "t = t_0/sqrt(1 - v**2/c**2)", "Moving clocks run slow.",
    t="s: time that we measure", t_0="s: time on the moving clock")
add("length_contraction", "L = L_0*sqrt(1 - v**2/c**2)", "Moving things are shorter.",
    L="m: length that we measure", L_0="m: length at rest")
add("velocity_addition", "u = (u_1 + v)/(1 + u_1*v/c**2)", "Velocities never add up to more than c.",
    u="m/s signed: velocity that we see", u_1="m/s signed: velocity seen from the ship",
    v="m/s signed: velocity of the ship")
add("lorentz_transformation_of_position", "x_1 = (x - v*t)/sqrt(1 - v**2/c**2)",
    "Where something is for someone who moves.", x_1="m signed: position for them",
    x="m signed: position for us", t="s signed: time for us", v="m/s signed: their velocity")
add("lorentz_transformation_of_time", "t_1 = (t - v*x/c**2)/sqrt(1 - v**2/c**2)",
    "When something is for someone who moves.", t_1="s signed: time for them",
    t="s signed: time for us", x="m signed: position for us", v="m/s signed: their velocity")
add("rest_energy", "E_0 = m*c**2", "Mass is energy.", E_0="J: energy at rest")
add("relativistic_energy", "E = m*c**2/sqrt(1 - v**2/c**2)", "The total energy.")
add("relativistic_kinetic_energy", "K = m*c**2*(1/sqrt(1 - v**2/c**2) - 1)",
    "The total energy without the energy at rest.")
add("relativistic_momentum", "p = m*v/sqrt(1 - v**2/c**2)", "It has no limit, although v has.")
add("energy_momentum_relation", "E**2 = (p*c)**2 + (m*c**2)**2", "Also for light, where m is 0.")
add("relativistic_doppler_effect", "f_o = f_s*sqrt((1 + v/c)/(1 - v/c))",
    "Light from something that comes closer is bluer.", f_o="Hz: frequency that is seen",
    f_s="Hz: frequency of the source", v="m/s signed: speed toward us")

# ---- quantum physics ----

add = topic("quantum", {
    "E": "J: energy", "f": "Hz: frequency", "wavelength": "m: wavelength", "m": "kg: mass",
    "p": "kg m/s: momentum", "T": "K: temperature", "v": "m/s: speed", "phi": "J: work function",
    "n": ": 1, 2, 3, ...", "Z": ": number of protons"})

add("photon_energy", "E = h*f", "The energy of one particle of light.")
add("photon_energy_from_wavelength", "E = h*c/wavelength", "The same from the wavelength.")
add("photon_momentum", "p = h/wavelength", "Light has momentum without mass.")
add("photoelectric_effect", "K_max = h*f - phi", "The energy of electrons that light knocks out.",
    K_max="J: greatest kinetic energy")
add("stopping_potential", "e*V_s = h*f - phi", "The voltage that stops them.",
    V_s="V: stopping potential")
add("threshold_frequency", "f_0 = phi/h", "Light below this frequency knocks out nothing.",
    f_0="Hz: threshold frequency")
add("wiens_law", "wavelength_max = b_wien/T", "Hot things shine at shorter wavelengths.",
    wavelength_max="m: brightest wavelength")
add("plancks_law", "B = 2*h*c**2/wavelength**5/(exp(h*c/(wavelength*k_B*T)) - 1)",
    "The light of a black body at each wavelength.", B="W/m^3: radiance per wavelength")
add("compton_scattering", "Delta_wavelength = h/(m_e*c)*(1 - cos(theta))",
    "X-rays get longer when they hit an electron.", Delta_wavelength="m: change of the wavelength",
    theta="deg: angle of the X-ray")
add("de_broglie_wavelength", "wavelength = h/p", "Particles are waves too.")
add("de_broglie_wavelength_from_speed", "wavelength = h/(m*v)", "The same from mass and speed.")
add("heisenberg_position_momentum", "Delta_x*Delta_p = hbar/2",
    "The least uncertainty: the product can't be smaller.", Delta_x="m: uncertainty of the position",
    Delta_p="kg m/s: uncertainty of the momentum")
add("heisenberg_energy_time", "Delta_E*Delta_t = hbar/2", "The same for energy and time.",
    Delta_E="J: uncertainty of the energy", Delta_t="s: how long it lasts")
add("particle_in_a_box", "E = n**2*h**2/(8*m*L**2)", "The energies of a particle between two walls.",
    L="m: width of the box")
add("quantum_harmonic_oscillator", "E = (n + 1/2)*hbar*omega", "The energies of a quantum spring.",
    n=": 0, 1, 2, ...", omega="rad/s: angular frequency")
add("tunneling_probability", "P = exp(-2*L*sqrt(2*m*(U - E))/hbar)",
    "About how likely a particle goes through a wall that it can't climb.", P=": probability",
    L="m: thickness of the wall", U="J: height of the wall")
add("schrodinger_equation", "-hbar**2/(2*m)*derivative(psi, 2)(x) + U(x)*psi(x) = E*psi(x)",
    "The wave function of a particle on a line.", law=True, psi="1/m^(1/2): wave function",
    U="J: potential energy as a function of the position", x="m signed: position")
add("hydrogen_energy_levels", "E_n = -m_e*k_e**2*e**4/(2*hbar**2)*Z**2/n**2",
    "The energies of an atom with one electron.", E_n="J signed: energy")
add("bohr_orbit_radius", "r = n**2*a_0/Z", "The size of an atom with one electron.", r="m: radius")
add("rydberg_formula", "1/wavelength = R_inf*Z**2*(1/n_1**2 - 1/n_2**2)",
    "The colors of an atom with one electron.", n_1=": lower level", n_2=": upper level")
add("bohr_angular_momentum", "L = n*hbar", "Angular momentum comes in steps.",
    L="J s: angular momentum")
add("moseleys_law", "E = 3/4*h*c*R_inf*(Z - 1)**2", "The X-rays (K alpha) of an element.")

# ---- nuclei ----

add = topic("nuclear", {
    "N": ": number of nuclei left", "N_0": ": number at the start", "t": "s: time",
    "decay_constant": "1/s: decay constant", "half_life": "s: half-life",
    "activity": "Bq: decays per second", "Z": ": number of protons", "N_n": ": number of neutrons",
    "A": ": number of protons and neutrons"})

add("nuclear_radius", "r = r_0*A**(1/3)", "The size of a nucleus.", r="m: radius",
    r_0="m: about 1.2 fm")
add("mass_number", "A = Z + N_n", "Protons and neutrons together.")
add("mass_defect", "Delta_m = Z*m_p + N_n*m_n - M", "A nucleus is lighter than its parts.",
    Delta_m="kg: mass defect", M="kg: mass of the nucleus")
add("binding_energy", "E_b = Delta_m*c**2", "The energy that holds a nucleus together.",
    E_b="J: binding energy", Delta_m="kg: mass defect")
add("reaction_energy", "Q = (m_before - m_after)*c**2", "The energy a nuclear reaction gives.",
    Q="J signed: energy", m_before="kg: mass before", m_after="kg: mass after")
add("radioactive_decay", "N = N_0*exp(-decay_constant*t)", "How many nuclei are left.")
add("decay_with_half_life", "N = N_0*(1/2)**(t/half_life)", "The same with the half-life.")
add("half_life", "half_life = ln(2)/decay_constant", "When half of the nuclei are left.")
add("mean_lifetime", "lifetime = 1/decay_constant", "How long a nucleus lasts on average.",
    lifetime="s: mean lifetime")
add("activity", "activity = decay_constant*N", "How many nuclei decay each second.")
add("activity_after_a_time", "activity = activity_0*exp(-decay_constant*t)", "It gets less too.",
    activity_0="Bq: activity at the start")
add("absorbed_dose", "D = E/m", "Radiation energy for each kilogram.", D="Gy: dose", E="J: energy",
    m="kg: mass")
add("equivalent_dose", "H = w_R*D", "The dose with how harmful the radiation is.",
    H="Sv: equivalent dose", w_R=": 1 for X-rays and electrons, 20 for alpha particles", D="Gy: dose")
