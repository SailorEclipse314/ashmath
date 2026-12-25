"""Equations of plasma physics: waves, collisions, drifting particles and fusion."""

from .equations import topic

__all__ = []

_PLASMA = {
    "n": "1/m^3: electrons per volume", "n_i": "1/m^3: ions per volume", "T": "K: temperature of the electrons",
    "T_i": "K: temperature of the ions", "Z": ": charge number of the ions", "m_i": "kg: mass of an ion",
    "l_D": "m: Debye length", "omega": "rad/s: angular frequency", "omega_p": "rad/s: plasma frequency",
    "omega_c": "rad/s: cyclotron frequency of the electrons, e*B/m_e", "k": "rad/m: wave number",
    "B": "T: magnetic field", "ln_L": ": Coulomb logarithm, 10 to 20", "V": "V signed: voltage",
    "v": "m/s: speed", "m": "kg: mass", "q": "C: charge"}

# ---- what a plasma is like ----

add = topic("plasmas", {**_PLASMA, "v_t": "m/s: thermal speed, sqrt(k_B*T/m_e)", "D": "m^2/s: diffusion coefficient",
                        "E": "V/m: electric field", "J": "A/m^2: current density", "d": "m: distance"})

add("particles_in_a_debye_ball", "N_D = 4*pi*n*l_D**3/3", "A plasma acts as a whole if this is much more than 1.",
    N_D=": number of electrons")
add("screened_potential", "V = q/(4*pi*epsilon_0*r)*exp(-r/l_D)", "The plasma hides a charge that is further away.",
    r="m: distance", q="C signed: charge")
add("boltzmann_relation", "n = n_0*exp(e*V/(k_B*T))", "Electrons gather where the voltage is high.",
    n_0="1/m^3: electrons per volume where V is 0")
add("saha_equation", "n*n_i/n_0 = 2*g*(2*pi*m_e*k_B*T/h**2)**(3/2)*exp(-E_i/(k_B*T))",
    "How much of a hot gas is ionized.", n_0="1/m^3: atoms per volume", E_i="eV: energy to ionize an atom",
    g=": states of the ion divided by those of the atom, 1/2 for hydrogen")
add("thermal_speed_of_electrons", "v_t = sqrt(k_B*T/m_e)", "How fast they are in one direction.")
add("ion_sound_speed", "c_s = sqrt(k_B*(Z*T + 3*T_i)/m_i)", "Sound in a plasma, which the electrons push.",
    c_s="m/s: speed")
add("coulomb_logarithm", "ln_L = ln(12*pi*n*l_D**3)", "How much weak collisions count, for ions with Z = 1.")
add("electron_collision_frequency",
    "f = sqrt(2)*n_i*Z**2*e**4*ln_L/(12*pi**(3/2)*epsilon_0**2*sqrt(m_e)*(k_B*T)**(3/2))",
    "How often electrons are turned by ions.", f="1/s: collisions per time")
add("spitzer_resistivity",
    "eta = 4*sqrt(2*pi)*Z*e**2*sqrt(m_e)*ln_L/(3*(4*pi*epsilon_0)**2*(k_B*T)**(3/2))",
    "Hot plasmas conduct well. Along the magnetic field it is about half of this.", eta="ohm m: resistivity")
add("dreicer_field", "E = n*e**3*ln_L/(4*pi*epsilon_0**2*k_B*T)", "A stronger field lets electrons run away.")
add("bohm_diffusion", "D = k_B*T/(16*e*B)", "How fast many plasmas leave their magnetic field.")
add("floating_potential", "V = -k_B*T/(2*e)*ln(m_i/(2*pi*m_e))", "The voltage of something in a cold-ion plasma.")
add("child_langmuir_law", "J = 4*epsilon_0/9*sqrt(2*e/m_e)*V**(3/2)/d**2",
    "The most current that electrons can carry through empty space.", V="V: voltage")
add("paschens_law", "V = B_g*p*d/(ln(A_g*p*d) - ln(ln(1 + 1/gamma)))", "The voltage at which a gas gives a spark.",
    V="V: voltage", p="Pa: pressure", A_g="1/(Pa m): 11.25 1/(Pa m) for air", B_g="V/(Pa m): 273.8 V/(Pa m) for air",
    gamma=": electrons that each ion frees at the plate, about 0.01")

# ---- waves ----

add = topic("plasma waves", {**_PLASMA, "v_t": "m/s: thermal speed, sqrt(k_B*T/m_e)", "N": ": refractive index",
                             "omega_i": "rad/s: cyclotron frequency of the ions", "wavelength": "m: wavelength"})

add("light_in_a_plasma", "omega**2 = omega_p**2 + c**2*k**2", "Light only goes through above the plasma frequency.")
add("refractive_index_of_a_plasma", "N = sqrt(1 - (omega_p/omega)**2)", "Below 1, so its waves are faster than c.",
    N="0 to 1: refractive index")
add("critical_density", "n = epsilon_0*m_e*omega**2/e**2", "Denser plasmas reflect light.")
add("bohm_gross_dispersion", "omega**2 = omega_p**2 + 3*k**2*v_t**2", "Waves of the electrons, for long waves.")
add("landau_damping", "rate = sqrt(pi/8)*omega_p/(k*l_D)**3*exp(-1/(2*(k*l_D)**2) - 3/2)",
    "Waves fade without collisions, if k*l_D is small.", rate="1/s: how fast the wave fades")
add("ion_acoustic_wave", "omega = k*c_s/sqrt(1 + (k*l_D)**2)", "Sound of the ions, if they are cold.",
    c_s="m/s: ion sound speed")
add("upper_hybrid_frequency", "omega = sqrt(omega_p**2 + omega_c**2)", "Electrons that swing across the field.")
add("lower_hybrid_frequency", "1/omega**2 = 1/(omega_i**2 + omega_pi**2) + 1/(omega_c*omega_i)",
    "Ions and electrons that swing across the field together.", omega_pi="rad/s: plasma frequency of the ions")
add("right_hand_cutoff", "omega = (omega_c + sqrt(omega_c**2 + 4*omega_p**2))/2",
    "Below it, right-handed waves don't go along the field.")
add("left_hand_cutoff", "omega = (sqrt(omega_c**2 + 4*omega_p**2) - omega_c)/2",
    "Below it, left-handed waves don't go along the field.")
add("whistler_dispersion", "omega = c**2*k**2*omega_c/omega_p**2", "Radio waves of lightning, whose high notes come first.")
add("faraday_rotation_in_a_plasma", "theta = e**3*wavelength**2*n*B*L/(8*pi**2*epsilon_0*m_e**2*c**3)",
    "How far a plasma turns the polarization of radio waves.", theta="rad: angle", L="m: length", B="T: field along the way")

# ---- single particles ----

add = topic("particle drifts", {**_PLASMA, "E": "V/m: electric field across the magnetic one", "v": "m/s signed: speed of the drift",
                                "q": "C signed: charge", "v_across": "m/s: speed around the field",
                                "v_along": "m/s: speed along the field", "mu": "J/T: magnetic moment"})

add("e_cross_b_drift", "v = E/B", "All charges drift together, at a right angle to both fields.", v="m/s: speed of the drift")
add("force_drift", "v = F/(q*B)", "Any force across the field makes a drift to the side.", F="N: force")
add("gradient_drift", "v = m*v_across**2/(2*q*B*L)", "The drift where the field gets stronger to the side.",
    L="m: length over which the field changes, B/gradient(B)")
add("curvature_drift", "v = m*v_along**2/(q*B*R_c)", "The drift where the field lines are bent.", R_c="m: radius of the bend")
add("polarization_drift", "v = m*slope/(q*B**2)", "The drift when the electric field changes.",
    slope="V/(m s) signed: how fast the electric field changes")
add("magnetic_moment_of_a_gyration", "mu = m*v_across**2/(2*B)", "It stays the same where the field changes slowly.")
add("mirror_force", "F = -mu*slope", "Strong fields push charges back.", F="N signed: force along the field",
    slope="T/m signed: how fast the field grows along itself")
add("loss_cone", "sin(theta)**2 = B/B_m", "Charges that are closer to the field's direction leave a magnetic bottle.",
    theta="deg 0 to 90: angle to the field, in the middle", B="T: field in the middle", B_m="T: field at the ends")
add("trapped_fraction", "part = sqrt(1 - B/B_m)", "How many charges stay in a magnetic bottle.", part="0 to 1: part of them",
    B="T: field in the middle", B_m="T: field at the ends")

# ---- fusion ----

add = topic("fusion", {**_PLASMA, "rate": "m^3/s: reactivity, from fusion_reactivity", "tau": "s: how long the energy stays",
                       "P": "W/m^3: power per volume", "E_f": "MeV: energy of one reaction, 17.6 MeV for D-T"})

add("fusion_power_density", "P = n_1*n_2*rate*E_f", "The power from two kinds of nuclei.", n_1="1/m^3: first nuclei per volume",
    n_2="1/m^3: second nuclei per volume")
add("lawson_criterion", "n*tau = 12*k_B*T/(rate*E_a)", "Half deuterium and half tritium that keep themselves hot.",
    E_a="MeV: energy that stays in the plasma, 3.52 MeV for D-T")
add("energy_of_a_plasma", "u = 3*n*k_B*T", "Electrons and ions together, for Z = 1.", u="J/m^3: energy per volume")
add("energy_confinement_time", "tau = W/P", "How long the energy stays.", W="J: energy in the plasma", P="W: power that heats it")
add("fusion_gain", "Q = P_f/P", "Above 1, more comes out than goes in.", Q=": gain", P_f="W: power of the fusion",
    P="W: power that heats the plasma")
add("bremsstrahlung", "P = C*Z*n**2*sqrt(T)", "The power that a hot plasma shines out.",
    C="W m^3/K^(1/2): 1.42e-40 W m^3/K^(1/2)", Z=": effective charge number, 1 for hydrogen")
add("greenwald_limit", "n = C*I/(pi*a**2)", "The densest plasma that a tokamak can hold.", I="A: current",
    a="m: small radius", C="1/(A m): 1e14 1/(A m)")
