"""Equations of statistical mechanics."""

from .equations import topic

__all__ = []

# ---- statistical mechanics ----

add = topic("statistical mechanics", {
    "T": "K: temperature", "E": "meV signed: energy of the state", "mu": "meV signed: chemical potential",
    "beta": "1/meV: inverse temperature", "Z": ": partition function", "N": ": number of particles",
    "m": "kg: mass of a particle", "V": "m^3: volume", "S": "J/K signed: entropy", "f": ": average number in the state",
    "F": "meV signed: free energy", "U": "meV signed: average energy", "Delta": "meV: gap between the levels",
    "C": "J/K: heat capacity", "Lambda": "m: thermal wavelength", "p": "Pa: pressure"})

add("inverse_temperature", "beta = 1/(k_B*T)", "It often makes formulas shorter.")
add("boltzmann_factor", "ratio = exp(-(E_2 - E_1)/(k_B*T))", "How much rarer a state with more energy is.",
    ratio=": chance of the second state over that of the first", E_1="meV signed: energy of the first state",
    E_2="meV signed: energy of the second state")
add("boltzmann_probability", "P = exp(-E/(k_B*T))/Z", "The chance of one state.", P=": chance")
add("population_ratio", "N_2/N_1 = g_2/g_1*exp(-Delta/(k_B*T))", "How many are in two levels.",
    N_1=": number in the lower level", N_2=": number in the upper level", g_1=": states in the lower level",
    g_2=": states in the upper level")
add("free_energy_from_partition_function", "F = -k_B*T*ln(Z)", "The bridge from states to thermodynamics.")
add("entropy_from_partition_function", "S = U/T + k_B*ln(Z)", "The same for the entropy.")
add("two_level_partition_function", "Z = 1 + exp(-Delta/(k_B*T))", "One state with energy 0 and one above it.")
add("two_level_energy", "U = Delta/(exp(Delta/(k_B*T)) + 1)", "Its average energy.")
add("schottky_heat_capacity", "C = k_B*(Delta/(k_B*T))**2*exp(Delta/(k_B*T))/(exp(Delta/(k_B*T)) + 1)**2",
    "The bump in the heat capacity that two levels give.")
add("oscillator_partition_function", "Z = 1/(2*sinh(Delta/(2*k_B*T)))", "All levels of a quantum oscillator.",
    Delta="meV: gap between the levels, hbar*omega")
add("oscillator_average_energy", "U = Delta/(2*tanh(Delta/(2*k_B*T)))", "With its energy at absolute zero.",
    Delta="meV: gap between the levels, hbar*omega")
add("rotational_partition_function", "Z = T/(sigma_r*T_rot)", "A molecule with two atoms that isn't very cold.",
    sigma_r=": 2 if both atoms are the same, 1 if not", T_rot="K: rotational temperature")
add("thermal_wavelength", "Lambda = h/sqrt(2*pi*m*k_B*T)", "The size of a particle's wave because of heat.")
add("translational_partition_function", "Z = V/Lambda**3", "One particle in a box.")
add("sackur_tetrode_equation", "S = N*k_B*(ln(V/(N*Lambda**3)) + 5/2)", "The full entropy of a gas of single atoms.")
add("chemical_potential_from_density", "mu = k_B*T*ln(rho*Lambda**3)", "For a thin gas.", rho="1/m^3: particles in a volume")
add("equipartition_theorem", "U = f_d*k_B*T/2", "Each way to move has the same share of the energy.",
    f_d=": number of ways to move, for all particles")
add("energy_fluctuations", "sigma_E**2 = k_B*T**2*C", "The heat capacity says how much the energy jumps around.",
    sigma_E="meV: standard deviation of the energy")
add("number_fluctuations", "sigma_N**2 = N**2*k_B*T*kappa_T/V", "The same for the number of particles.",
    sigma_N=": standard deviation of the number", kappa_T="1/Pa: compressibility at constant temperature")
add("gibbs_entropy", "S = -k_B*nsum(lambda i: p(i)*ln(p(i)), 1, n)", "The entropy of any set of chances.", law=True)
add("partition_function", "Z = nsum(lambda i: exp(-E(i)/(k_B*T)), 1, n)", "The sum over all states.", law=True)
add("average_energy", "U = -derivative(lambda beta: ln(Z(beta)))(beta)", "The energy from the partition function.", law=True)
add("curies_law", "M = C_c*B/T", "Magnets in a weak field.", M="A/m signed: magnetization", C_c="A K/(m T): Curie constant",
    B="T signed: magnetic field")
add("curie_weiss_law", "chi = C_c/(T - T_c)", "Above the Curie temperature of a magnet.", chi="signed: susceptibility",
    C_c="K: Curie constant", T_c="K: Curie temperature")
add("spin_half_magnetization", "M = mu_m*tanh(mu_m*B/(k_B*T))", "The average of a small magnet with two directions.",
    M="J/T signed: average magnetic moment", mu_m="J/T: magnetic moment", B="T signed: magnetic field")
add("mean_field_magnetization", "M = tanh(T_c*M/T)", "The magnetization of an Ising magnet in mean-field theory.",
    M="-1 to 1: magnetization", T_c="K: Curie temperature")
add("ising_critical_temperature", "T_c = 2*J/(k_B*ln(1 + sqrt(2)))", "Onsager's answer for a square lattice.",
    T_c="K: critical temperature", J="meV: coupling of neighbors")
add("ising_magnetization", "M = (1 - 1/sinh(2*J/(k_B*T))**4)**(1/8)", "The square lattice below its critical temperature.",
    M="0 to 1: magnetization", J="meV: coupling of neighbors")
add("ising_chain_free_energy", "F = -k_B*T*ln(2*cosh(J/(k_B*T)))", "For each spin of a long chain. It is never a magnet by itself.",
    J="meV signed: coupling of neighbors")
add("ising_chain_correlation_length", "xi = -1/ln(tanh(J/(k_B*T)))", "How far the spins of a chain know of each other.",
    xi=": length in steps of the chain", J="meV: coupling of neighbors")

# ---- quantum gases ----

add = topic("quantum gases", {
    "T": "K: temperature", "E": "meV signed: energy of the state", "mu": "meV signed: chemical potential",
    "f": ": average number in the state", "m": "kg: mass of a particle", "rho": "1/m^3: particles in a volume",
    "E_F": "J: Fermi energy", "T_F": "K: Fermi temperature", "T_c": "K: critical temperature", "V": "m^3: volume",
    "u": "J/m^3: energy density", "p": "Pa: pressure", "N": ": number of particles"})

add("fermi_dirac_distribution", "f = 1/(exp((E - mu)/(k_B*T)) + 1)", "Electrons and other fermions: at most one in a state.")
add("bose_einstein_distribution", "f = 1/(exp((E - mu)/(k_B*T)) - 1)", "Photons, helium-4 and other bosons.")
add("maxwell_boltzmann_occupation", "f = exp(-(E - mu)/(k_B*T))", "Both, if the states are mostly empty.")
add("fermi_energy", "E_F = hbar**2/(2*m)*(3*pi**2*rho)**(2/3)", "The highest full state at absolute zero, for spin 1/2.")
add("fermi_temperature", "T_F = E_F/k_B", "Far below it, fermions behave as at absolute zero.")
add("fermi_speed", "v_F = sqrt(2*E_F/m)", "The speed of the fastest at absolute zero.", v_F="m/s: Fermi speed")
add("fermi_wave_number", "k_F = (3*pi**2*rho)**(1/3)", "The radius of the ball of full states.", k_F="1/m: Fermi wave number")
add("fermi_gas_energy", "U = 3*N*E_F/5", "All fermions together at absolute zero.", U="J: energy")
add("degeneracy_pressure", "p = 2*rho*E_F/5", "What holds up a white dwarf.")
add("electron_heat_capacity", "C = pi**2*N*k_B*T/(2*T_F)", "The electrons of a cold metal.", C="J/K: heat capacity")
add("free_particle_density_of_states", "g_E = V/(4*pi**2)*(2*m/hbar**2)**(3/2)*sqrt(E_k)", "How many states there are, without spin.",
    g_E="1/J: states for each joule", E_k="J: energy")
add("bose_einstein_condensation_temperature", "T_c = 2*pi*hbar**2/(m*k_B)*(rho/2.6123753486854883)**(2/3)",
    "Below it, many bosons share the lowest state.")
add("condensate_fraction", "f_0 = 1 - (T/T_c)**(3/2)", "The part of the bosons in the lowest state.", f_0="0 to 1: part")
add("photon_gas_energy_density", "u = 4*sigma*T**4/c", "The energy of the light in a warm box.")
add("photon_gas_pressure", "p = u/3", "How hard light pushes.")
add("photon_gas_entropy", "S = 16*sigma*V*T**3/(3*c)", "The entropy of the light in a warm box.", S="J/K: entropy")
add("photon_number_density", "rho = 16*pi*1.2020569031595942*(k_B*T/(h*c))**3", "How many photons are in a warm box.")

# ---- heat capacity of solids ----

add = topic("solids", {
    "C": "J/K: heat capacity", "n": "mol: amount of atoms", "T": "K: temperature", "T_E": "K: Einstein temperature",
    "T_D": "K: Debye temperature"})

add("dulong_petit_law", "C = 3*n*R", "All solids that are warm enough.")
add("einstein_heat_capacity", "C = 3*n*R*(T_E/T)**2*exp(T_E/T)/(exp(T_E/T) - 1)**2", "Atoms that all swing with one frequency.")
add("einstein_temperature", "T_E = hbar*omega/k_B", "From the frequency of the atoms.", omega="rad/s: angular frequency")
add("debye_t3_law", "C = 12*pi**4*n*R/5*(T/T_D)**3", "A cold solid, far below its Debye temperature.")
add("debye_temperature", "T_D = hbar*v_s/k_B*(6*pi**2*rho)**(1/3)", "From the speed of sound.", v_s="m/s: speed of sound",
    rho="1/m^3: atoms in a volume")
add("heat_capacity_of_a_cold_metal", "C = gamma_e*T + A_l*T**3", "The part of the electrons and that of the atoms.",
    gamma_e="J/K^2: electron part", A_l="J/K^4: atom part")
