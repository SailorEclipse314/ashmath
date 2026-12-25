"""Equations of heat, gases and thermodynamics."""

from .equations import topic

__all__ = []

# ---- heat ----

add = topic("heat", {
    "Q": "J signed: heat", "m": "kg: mass", "c": "J/(kg K): specific heat",
    "Delta_T": "K signed: change of temperature", "L_0": "m: length at the start",
    "alpha": "1/K: coefficient of linear expansion", "T": "K: temperature", "P": "W: power",
    "A": "m^2: area", "k": "W/(m K): thermal conductivity", "L": "m: thickness",
    "epsilon": ": emissivity, 1 for black and 0 for a mirror",
    "T_f": "K: temperature at the end"})

add("celsius_to_kelvin", "T_K = T_C + 273.15", "The two scales as plain numbers.",
    T_K=": number of kelvins", T_C="signed: number of degrees Celsius")
add("fahrenheit_to_celsius", "T_C = 5*(T_F - 32)/9", "The two scales as plain numbers.",
    T_F="signed: number of degrees Fahrenheit", T_C="signed: number of degrees Celsius")
add("linear_expansion", "Delta_L = alpha*L_0*Delta_T", "Things get longer when they get warm.",
    Delta_L="m signed: change of length")
add("area_expansion", "Delta_A = 2*alpha*A_0*Delta_T", "The same for an area.",
    Delta_A="m^2 signed: change of area", A_0="m^2: area at the start")
add("volume_expansion", "Delta_V = beta*V_0*Delta_T", "The same for a volume.",
    Delta_V="m^3 signed: change of volume", V_0="m^3: volume at the start",
    beta="1/K: coefficient of volume expansion, 3*alpha for solids")
add("thermal_stress", "stress = Y*alpha*Delta_T", "The stress in a rod that has no room to expand.",
    stress="Pa signed: stress", Y="Pa: Young's modulus")
add("specific_heat", "Q = m*c*Delta_T", "The heat that changes a temperature.")
add("heat_capacity", "Q = C*Delta_T", "The same for a whole object.", C="J/K: heat capacity")
add("molar_heat", "Q = n*C_m*Delta_T", "The same for an amount in moles.", n="mol: amount",
    C_m="J/(mol K): molar heat capacity")
add("latent_heat", "Q = m*L", "The heat that melts or boils something.", Q="J: heat",
    L="J/kg: latent heat")
add("mixing_temperature", "m_1*c_1*(T_f - T_1) = m_2*c_2*(T_2 - T_f)",
    "Two things that reach the same temperature: one gains the heat that the other loses.", m_1="kg: first mass",
    c_1="J/(kg K): its specific heat", T_1="K: its temperature before", m_2="kg: second mass",
    c_2="J/(kg K): its specific heat", T_2="K: its temperature before")
add("heat_conduction", "P = k*A*(T_hot - T_cold)/L", "The heat that goes through a wall each second.",
    T_hot="K: warm side", T_cold="K: cold side", P="W signed: heat per second")
add("thermal_resistance", "R_th = L/(k*A)", "How well a wall keeps the heat in.",
    R_th="K/W: thermal resistance")
add("heat_convection", "P = h*A*(T_s - T)", "The heat that moving air takes away.",
    h="W/(m^2 K): heat transfer coefficient", T_s="K: temperature of the surface",
    T="K: temperature of the air", P="W signed: heat per second")
add("stefan_boltzmann_law", "P = epsilon*sigma*A*T**4", "The power that a warm object shines out.",
    P="W: power")
add("net_radiation", "P = epsilon*sigma*A*(T**4 - T_env**4)",
    "The same, minus what it gets from around it.", T_env="K: temperature around it",
    P="W signed: power")
add("newtons_law_of_cooling", "T = T_env + (T_0 - T_env)*exp(-k*t)",
    "How something warm gets as cold as the room.", T_env="K: temperature around it",
    T_0="K: temperature at the start", k="1/s: cooling constant", t="s: time")

# ---- gases ----

add = topic("gases", {
    "p": "Pa: pressure", "V": "m^3: volume", "n": "mol: amount", "T": "K: temperature",
    "N": ": number of molecules", "m": "kg: mass of one molecule", "M": "kg/mol: molar mass",
    "p_1": "Pa: pressure before", "V_1": "m^3: volume before", "T_1": "K: temperature before",
    "p_2": "Pa: pressure after", "V_2": "m^3: volume after", "T_2": "K: temperature after"})

add("ideal_gas_law", "p*V = n*R*T", "Pressure, volume, amount and temperature of a gas.")
add("ideal_gas_law_with_molecules", "p*V = N*k_B*T", "The same with the number of molecules.")
add("combined_gas_law", "p_1*V_1/T_1 = p_2*V_2/T_2", "A gas before and after.")
add("boyles_law", "p_1*V_1 = p_2*V_2", "At the same temperature.")
add("charless_law", "V_1/T_1 = V_2/T_2", "At the same pressure.")
add("gay_lussacs_law", "p_1/T_1 = p_2/T_2", "At the same volume.")
add("amount_from_mass", "n = m/M", "How many moles a mass is.", m="kg: mass")
add("amount_from_number", "n = N/N_A", "How many moles a number of molecules is.")
add("gas_density", "rho = p*M/(R*T)", "The density of a gas.", rho="kg/m^3: density")
add("daltons_law", "p = p_1 + p_2", "The pressures of two gases that are mixed add up.",
    p_1="Pa: pressure of the first gas", p_2="Pa: pressure of the second gas")
add("van_der_waals_equation", "(p + a*n**2/V**2)*(V - n*b) = n*R*T",
    "A better law for real gases.", a="Pa m^6/mol^2: attraction of the molecules",
    b="m^3/mol: volume of the molecules")
add("molecule_kinetic_energy", "K = 3*k_B*T/2", "The average energy of a molecule that moves.",
    K="J: average kinetic energy")
add("kinetic_pressure", "p = N*m*v_rms**2/(3*V)", "Pressure comes from molecules that hit the wall.",
    v_rms="m/s: rms speed")
add("rms_speed", "v_rms = sqrt(3*k_B*T/m)", "The root mean square speed of the molecules.",
    v_rms="m/s: rms speed")
add("rms_speed_from_molar_mass", "v_rms = sqrt(3*R*T/M)", "The same with the molar mass.",
    v_rms="m/s: rms speed")
add("average_molecular_speed", "v_avg = sqrt(8*k_B*T/(pi*m))", "The average speed of the molecules.",
    v_avg="m/s: average speed")
add("most_probable_speed", "v_p = sqrt(2*k_B*T/m)", "The speed that most molecules have.",
    v_p="m/s: most probable speed")
add("maxwell_boltzmann_distribution",
    "f = 4*pi*(m/(2*pi*k_B*T))**(3/2)*v**2*exp(-m*v**2/(2*k_B*T))",
    "How many of the molecules have about this speed.", f="s/m: part of them for each m/s",
    v="m/s: speed")
add("mean_free_path", "path = k_B*T/(sqrt(2)*pi*d**2*p)",
    "How far a molecule goes until it hits another.", path="m: mean free path",
    d="m: diameter of a molecule")

# ---- thermodynamics ----

add = topic("thermodynamics", {
    "Q": "J signed: heat put in", "W": "J signed: work done by the gas",
    "Delta_U": "J signed: change of the internal energy", "p": "Pa: pressure", "n": "mol: amount",
    "T": "K: temperature", "Delta_T": "K signed: change of temperature",
    "Delta_V": "m^3 signed: change of volume", "V_1": "m^3: volume before",
    "V_2": "m^3: volume after", "p_1": "Pa: pressure before", "p_2": "Pa: pressure after",
    "T_1": "K: temperature before", "T_2": "K: temperature after", "gamma": ": heat capacity ratio",
    "C_V": "J/(mol K): molar heat capacity at constant volume",
    "C_p": "J/(mol K): molar heat capacity at constant pressure",
    "Q_hot": "J: heat from the hot side", "Q_cold": "J: heat to the cold side",
    "T_hot": "K: temperature of the hot side", "T_cold": "K: temperature of the cold side",
    "Delta_S": "J/K signed: change of entropy", "eta": "%: efficiency",
    "COP": ": coefficient of performance", "f": ": degrees of freedom, 3 for one atom and 5 for two"})

add("first_law_of_thermodynamics", "Delta_U = Q - W",
    "Heat that goes in either stays as internal energy or does work.")
add("internal_energy_of_an_ideal_gas", "U = f*n*R*T/2", "The energy in a gas.",
    U="J: internal energy")
add("internal_energy_change", "Delta_U = n*C_V*Delta_T", "For an ideal gas in any process.")
add("work_at_constant_pressure", "W = p*Delta_V", "An isobaric process.")
add("work_of_a_gas", "W = integral(V_1, V_2, p)", "The area under the curve of the pressure.",
    law=True)
add("work_at_constant_temperature", "W = n*R*T*ln(V_2/V_1)", "An isothermal process.")
add("adiabatic_pressure", "p_1*V_1**gamma = p_2*V_2**gamma", "A process without heat.")
add("adiabatic_temperature", "T_1*V_1**(gamma - 1) = T_2*V_2**(gamma - 1)",
    "The temperature in a process without heat.")
add("adiabatic_work", "W = (p_1*V_1 - p_2*V_2)/(gamma - 1)", "The work in a process without heat.")
add("heat_capacity_at_constant_volume", "C_V = f*R/2", "For an ideal gas.")
add("mayers_relation", "C_p = C_V + R", "For an ideal gas.")
add("heat_capacity_ratio", "gamma = C_p/C_V", "It is 5/3 for one atom and 7/5 for two.")
add("heat_engine_work", "W = Q_hot - Q_cold", "An engine turns only a part of the heat into work.",
    W="J: work")
add("heat_engine_efficiency", "eta = W/Q_hot", "The useful part of the heat.", W="J: work")
add("carnot_efficiency", "eta = 1 - T_cold/T_hot", "The best that any heat engine can do.")
add("otto_efficiency", "eta = 1 - 1/r**(gamma - 1)", "An ideal gasoline engine.",
    r=": compression ratio")
add("refrigerator_performance", "COP = Q_cold/W", "The heat a refrigerator moves for its work.",
    W="J: work", Q_cold="J: heat from the cold side")
add("heat_pump_performance", "COP = Q_hot/W", "The heat a heat pump gives for its work.",
    W="J: work", Q_hot="J: heat to the hot side")
add("carnot_refrigerator", "COP = T_cold/(T_hot - T_cold)", "The best that any refrigerator can do.")
add("carnot_heat_pump", "COP = T_hot/(T_hot - T_cold)", "The best that any heat pump can do.")
add("entropy_change", "Delta_S = Q/T", "Heat at a constant temperature.")
add("entropy_of_heating", "Delta_S = m*c*ln(T_2/T_1)", "Something that gets warmer.", m="kg: mass",
    c="J/(kg K): specific heat")
add("entropy_of_an_ideal_gas", "Delta_S = n*C_V*ln(T_2/T_1) + n*R*ln(V_2/V_1)",
    "A gas before and after.")
add("boltzmann_entropy", "S = k_B*ln(Omega)", "Entropy counts the ways to arrange the molecules.",
    S="J/K: entropy", Omega=": number of ways")
