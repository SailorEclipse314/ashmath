"""More equations of thermodynamics: potentials, real gases, phase changes, engines and reactions."""

from .equations import topic

__all__ = []

# ---- potentials ----

add = topic("potentials", {
    "U": "J signed: internal energy", "H": "J signed: enthalpy", "F": "J signed: free energy",
    "G": "J signed: Gibbs energy", "S": "J/K signed: entropy", "T": "K: temperature",
    "p": "Pa: pressure", "V": "m^3: volume", "n": "mol: amount", "N": ": number of molecules",
    "mu": "J/mol signed: chemical potential", "Omega": "J signed: grand potential",
    "dU": "J signed: small change of the internal energy", "dH": "J signed: small change of the enthalpy",
    "dF": "J signed: small change of the free energy", "dG": "J signed: small change of the Gibbs energy",
    "dS": "J/K signed: small change of the entropy", "dV": "m^3 signed: small change of the volume",
    "dT": "K signed: small change of the temperature", "dp": "Pa signed: small change of the pressure",
    "dn": "mol signed: small change of the amount",
    "Delta_U": "J signed: change of the internal energy", "Delta_H": "J signed: change of the enthalpy",
    "Delta_F": "J signed: change of the free energy", "Delta_G": "J signed: change of the Gibbs energy",
    "Delta_S": "J/K signed: change of the entropy", "Delta_V": "m^3 signed: change of the volume",
    "C_p": "J/K: heat capacity at constant pressure", "C_V": "J/K: heat capacity at constant volume",
    "alpha": "1/K signed: coefficient of volume expansion",
    "kappa_T": "1/Pa: compressibility at constant temperature",
    "kappa_S": "1/Pa: compressibility without heat", "V_1": "m^3: volume before",
    "V_2": "m^3: volume after"})

add("enthalpy", "H = U + p*V", "The energy of something, and of the room it needs.")
add("helmholtz_free_energy", "F = U - T*S", "The energy that can become work at constant temperature.")
add("gibbs_energy", "G = H - T*S", "The potential that is lowest at constant temperature and pressure.")
add("gibbs_energy_from_internal_energy", "G = U - T*S + p*V", "The same from the internal energy.")
add("grand_potential", "Omega = U - T*S - mu*n", "The potential of something that trades energy and matter.")
add("grand_potential_from_pressure", "Omega = -p*V", "For anything that is the same all over.")
add("euler_relation", "U = T*S - p*V + mu*n", "The energy, put together from all its parts.")
add("gibbs_energy_from_chemical_potential", "G = mu*n", "The chemical potential is the Gibbs energy of a mole.")
add("change_of_internal_energy", "dU = T*dS - p*dV + mu*dn",
    "The fundamental relation of thermodynamics: the first and second law together.")
add("change_of_enthalpy", "dH = T*dS + V*dp + mu*dn", "The natural variables of H are S, p and n.")
add("change_of_free_energy", "dF = -S*dT - p*dV + mu*dn", "The natural variables of F are T, V and n.")
add("change_of_gibbs_energy", "dG = -S*dT + V*dp + mu*dn", "The natural variables of G are T, p and n.")
add("change_of_grand_potential", "dOmega = -S*dT - p*dV - n*dmu",
    "The natural variables of the grand potential are T, V and mu.",
    dOmega="J signed: small change of the grand potential",
    dmu="J/mol signed: small change of the chemical potential", S="J/K signed: entropy")
add("gibbs_duhem_equation", "S*dT - V*dp + n*dmu = 0", "T, p and mu can't all change freely.",
    dmu="J/mol signed: small change of the chemical potential")
add("change_of_enthalpy_at_constant_pressure", "Delta_H = Delta_U + p*Delta_V",
    "The heat at constant pressure.")
add("change_of_free_energy_at_constant_temperature", "Delta_F = Delta_U - T*Delta_S",
    "The most work that it can do is -Delta_F.")
add("change_of_gibbs_energy_at_constant_temperature", "Delta_G = Delta_H - T*Delta_S",
    "What happens by itself has a negative Delta_G.")
add("free_energy_of_expansion", "Delta_F = -n*R*T*ln(V_2/V_1)", "An ideal gas at constant temperature.")
add("chemical_potential_of_an_ideal_gas", "mu = mu_0 + R*T*ln(p/p_0)",
    "It grows with the logarithm of the pressure.", mu_0="J/mol signed: chemical potential at p_0",
    p_0="Pa: pressure to compare with, often 1 bar")
add("difference_of_heat_capacities", "C_p - C_V = T*V*alpha**2/kappa_T",
    "Mayer's relation for anything, not only ideal gases.")
add("ratio_of_compressibilities", "kappa_S/kappa_T = C_V/C_p", "It is the same ratio as that of the heat capacities.")
add("availability", "A_x = U + p_0*V - T_0*S", "The energy that can still become work in surroundings with p_0 and T_0.",
    A_x="J signed: availability", p_0="Pa: pressure around it", T_0="K: temperature around it")

add("temperature_from_internal_energy", 'T = partial(U, "S")(S, V)', "The slope of U(S, V).", law=True)
add("pressure_from_internal_energy", 'p = -partial(U, "V")(S, V)', "The other slope of U(S, V).", law=True)
add("temperature_from_enthalpy", 'T = partial(H, "S")(S, p)', "The slope of H(S, p).", law=True)
add("volume_from_enthalpy", 'V = partial(H, "p")(S, p)', "The other slope of H(S, p).", law=True)
add("entropy_from_free_energy", 'S = -partial(F, "T")(T, V)', "The slope of F(T, V).", law=True)
add("pressure_from_free_energy", 'p = -partial(F, "V")(T, V)', "The other slope of F(T, V).", law=True)
add("entropy_from_gibbs_energy", 'S = -partial(G, "T")(T, p)', "The slope of G(T, p).", law=True)
add("volume_from_gibbs_energy", 'V = partial(G, "p")(T, p)', "The other slope of G(T, p).", law=True)
add("chemical_potential", 'mu = partial(G, "n")(T, p, n)', "The energy that one more mole brings.", law=True)
add("maxwell_relation_of_internal_energy", 'partial(T, "V")(S, V) = -partial(p, "S")(S, V)',
    "Because the order of two derivatives of U doesn't matter.", law=True)
add("maxwell_relation_of_enthalpy", 'partial(T, "p")(S, p) = partial(V, "S")(S, p)',
    "Because the order of two derivatives of H doesn't matter.", law=True)
add("maxwell_relation_of_free_energy", 'partial(S, "V")(T, V) = partial(p, "T")(T, V)',
    "Because the order of two derivatives of F doesn't matter.", law=True)
add("maxwell_relation_of_gibbs_energy", 'partial(S, "p")(T, p) = -partial(V, "T")(T, p)',
    "Because the order of two derivatives of G doesn't matter.", law=True)
add("gibbs_helmholtz_equation", "H = -T**2*derivative(lambda T: G(T)/T)(T)",
    "The enthalpy from how G/T changes with the temperature.", law=True)
add("thermodynamic_equation_of_state", 'partial(U, "V")(T, V) = T*partial(p, "T")(T, V) - p(T, V)',
    "How the energy changes when something gets larger. It is 0 for an ideal gas.", law=True)
add("heat_capacity_from_entropy", 'C_V = T*partial(S, "T")(T, V)', "The same with p in place of V gives C_p.",
    law=True)

# ---- real gases ----

add = topic("real gases", {
    "p": "Pa: pressure", "V_m": "m^3/mol: volume of a mole", "T": "K: temperature",
    "a": "Pa m^6/mol^2: attraction of the molecules", "b": "m^3/mol: volume of the molecules",
    "T_c": "K: critical temperature", "p_c": "Pa: critical pressure",
    "Z": ": compressibility factor", "n": "mol: amount", "V": "m^3: volume"})

add("compressibility_factor", "Z = p*V_m/(R*T)", "It is 1 for an ideal gas.")
add("virial_equation", "Z = 1 + B/V_m + C/V_m**2", "The first steps away from an ideal gas.",
    B="m^3/mol signed: second virial coefficient", C="m^6/mol^2 signed: third virial coefficient")
add("van_der_waals_virial_coefficient", "B = b - a/(R*T)", "The first correction for a van der Waals gas.",
    B="m^3/mol signed: second virial coefficient")
add("van_der_waals_critical_temperature", "T_c = 8*a/(27*R*b)", "Above it there is no liquid.")
add("van_der_waals_critical_pressure", "p_c = a/(27*b**2)", "The pressure at the critical point.")
add("van_der_waals_critical_volume", "V_c = 3*b", "The volume of a mole at the critical point.",
    V_c="m^3/mol: critical volume")
add("reduced_van_der_waals_equation", "(p_r + 3/V_r**2)*(3*V_r - 1) = 8*T_r",
    "The same for all gases, if everything is compared with the critical point.",
    p_r="signed: pressure over critical pressure", V_r=": volume over critical volume",
    T_r=": temperature over critical temperature")
add("van_der_waals_energy", "U = n*C_V*T - a*n**2/V", "The molecules lose energy when they are close.",
    U="J signed: internal energy", C_V="J/(mol K): molar heat capacity at constant volume")
add("boyle_temperature", "T_B = a/(R*b)", "Where a van der Waals gas is most like an ideal gas.",
    T_B="K: Boyle temperature")
add("inversion_temperature", "T_inv = 2*a/(R*b)",
    "Below it, a thin van der Waals gas gets colder in a valve.", T_inv="K: inversion temperature")
add("joule_thomson_cooling", "Delta_T = mu_JT*Delta_p", "The change of temperature in a valve.",
    Delta_T="K signed: change of temperature", mu_JT="K/Pa signed: Joule-Thomson coefficient",
    Delta_p="Pa signed: change of pressure")
add("van_der_waals_joule_thomson_coefficient", "mu_JT = (2*a/(R*T) - b)/C_p", "For a thin gas.",
    mu_JT="K/Pa signed: Joule-Thomson coefficient",
    C_p="J/(mol K): molar heat capacity at constant pressure")
add("redlich_kwong_equation", "p = R*T/(V_m - b) - a_RK/(sqrt(T)*V_m*(V_m + b))",
    "Better than van der Waals above the critical temperature.", p="Pa signed: pressure",
    a_RK="Pa m^6 K^(1/2)/mol^2: attraction of the molecules")
add("dieterici_equation", "p = R*T/(V_m - b)*exp(-a/(R*T*V_m))", "Another equation for real gases.",
    p="Pa signed: pressure")
add("fugacity", "mu = mu_0 + R*T*ln(f/p_0)", "The pressure an ideal gas would need for the same chemical potential.",
    mu="J/mol signed: chemical potential", mu_0="J/mol signed: chemical potential at p_0",
    f="Pa: fugacity", p_0="Pa: pressure to compare with, often 1 bar")

# ---- phase changes ----

add = topic("phase changes", {
    "T": "K: temperature", "L": "J/mol: heat that boils a mole", "p_1": "Pa: vapor pressure at T_1",
    "p_2": "Pa: vapor pressure at T_2", "T_1": "K: first temperature", "T_2": "K: second temperature",
    "b_m": "mol/kg: moles dissolved in a kilogram",
    "i": ": pieces each molecule breaks into, 2 for table salt", "Delta_T": "K: change of temperature"})

add("clapeyron_equation", "slope = L/(T*Delta_V)", "How steep the line between two phases is.",
    slope="Pa/K signed: dp/dT along the line", Delta_V="m^3/mol signed: change of the volume of a mole")
add("clausius_clapeyron_equation", "ln(p_2/p_1) = L/R*(1/T_1 - 1/T_2)", "The vapor pressure at another temperature.")
add("entropy_of_a_phase_change", "Delta_S = L/T", "Melting and boiling happen at one temperature.",
    Delta_S="J/(mol K): change of entropy for a mole")
add("troutons_rule", "L = 10.5*R*T", "About right for the boiling point of many liquids.")
add("gibbs_phase_rule", "f = C - P + 2", "How many of T, p and so on can change freely.",
    f=": number that can change freely", C=": number of substances", P=": number of phases")
add("raoults_law", "p = (1 - x)*p_0", "Something dissolved makes the vapor pressure lower.",
    x="0 to 1: part of the dissolved substance, in moles", p="Pa: vapor pressure",
    p_0="Pa: vapor pressure of the pure liquid")
add("henrys_law", "c = k_H*p", "How much gas goes into a liquid.", c="mol/m^3: moles in the liquid",
    k_H="mol/(m^3 Pa): Henry's constant", p="Pa: pressure of the gas")
add("boiling_point_elevation", "Delta_T = i*K_b*b_m", "Salt water boils at a higher temperature.",
    K_b="K kg/mol: constant of the liquid, 0.512 for water")
add("freezing_point_depression", "Delta_T = i*K_f*b_m", "Salt water freezes at a lower temperature.",
    K_f="K kg/mol: constant of the liquid, 1.86 for water")
add("osmotic_pressure", "Pi = i*c*R*T", "What pulls water through a membrane to the salty side.",
    Pi="Pa: osmotic pressure", c="mol/m^3: moles dissolved")
add("kelvin_equation", "ln(p_r) = 2*gamma*V_m/(r*R*T)", "Small drops have a higher vapor pressure.",
    p_r=": vapor pressure over that of a flat surface", gamma="N/m: surface tension",
    V_m="m^3/mol: volume of a mole of the liquid", r="m: radius of the drop")
add("critical_magnetization", "M = M_0*(1 - T/T_c)**beta", "How order goes away just below a phase change.",
    M=": order that is left", M_0=": its size", T_c="K: critical temperature",
    beta=": critical exponent, 1/2 in mean-field theory")

# ---- engines ----

add = topic("engines", {
    "eta": "%: efficiency", "r": ": compression ratio", "gamma": ": heat capacity ratio",
    "T_hot": "K: temperature of the hot side", "T_cold": "K: temperature of the cold side",
    "h_1": "J/kg signed: enthalpy before the pump", "h_2": "J/kg signed: enthalpy after the pump",
    "h_3": "J/kg signed: enthalpy before the turbine", "h_4": "J/kg signed: enthalpy after the turbine",
    "T_0": "K: temperature around it"})

add("diesel_efficiency", "eta = 1 - (r_c**gamma - 1)/(r**(gamma - 1)*gamma*(r_c - 1))", "An ideal diesel engine.",
    r_c=": cutoff ratio, by which it grows while the fuel burns")
add("brayton_efficiency", "eta = 1 - 1/r_p**((gamma - 1)/gamma)", "An ideal gas turbine or jet engine.",
    r_p=": pressure ratio")
add("stirling_efficiency", "eta = 1 - T_cold/T_hot", "An ideal Stirling engine that keeps its heat between the steps.")
add("stirling_work", "W = n*R*(T_hot - T_cold)*ln(r)", "The work of one turn of a Stirling engine.",
    W="J signed: work", n="mol: amount")
add("curzon_ahlborn_efficiency", "eta = 1 - sqrt(T_cold/T_hot)", "An engine that gives the most power, not the most work.")
add("rankine_efficiency", "eta = (h_3 - h_4 - h_2 + h_1)/(h_3 - h_2)", "A steam power plant.",
    eta="% signed: efficiency")
add("lost_work", "W_lost = T_0*S_gen", "Entropy that is made costs work.", W_lost="J: lost work",
    S_gen="J/K: entropy that is made")
add("exergy_of_heat", "W_max = Q*(1 - T_0/T)", "The most work that some heat can give.", W_max="J signed: work",
    Q="J: heat", T="K: temperature of the heat")
add("clausius_inequality", "S_gen = Q_cold/T_cold - Q_hot/T_hot", "The entropy that an engine makes. It can't be negative.",
    S_gen="J/K: entropy that is made", Q_cold="J: heat to the cold side", Q_hot="J: heat from the hot side")
add("steady_flow_energy_equation", "Q/m = h_out - h_in + (v_out**2 - v_in**2)/2 + g*(z_out - z_in) + W/m",
    "The first law for something that flows through a machine.", Q="J signed: heat put in", m="kg: mass that goes through",
    h_in="J/kg signed: enthalpy at the start", h_out="J/kg signed: enthalpy at the end", v_in="m/s: speed at the start",
    v_out="m/s: speed at the end", z_in="m signed: height at the start", z_out="m signed: height at the end",
    W="J signed: work done by the machine")
add("polytropic_process", "p_1*V_1**k = p_2*V_2**k", "k is 0 at constant pressure, 1 at constant temperature and gamma without heat.",
    p_1="Pa: pressure before", V_1="m^3: volume before", p_2="Pa: pressure after", V_2="m^3: volume after",
    k="signed: exponent")
add("entropy_of_an_ideal_gas_from_pressure", "Delta_S = n*C_p*ln(T_2/T_1) - n*R*ln(p_2/p_1)", "A gas before and after.",
    Delta_S="J/K signed: change of entropy", n="mol: amount", C_p="J/(mol K): molar heat capacity at constant pressure",
    T_1="K: temperature before", T_2="K: temperature after", p_1="Pa: pressure before", p_2="Pa: pressure after")
add("entropy_of_mixing", "Delta_S = -(n_1 + n_2)*R*(x*ln(x) + (1 - x)*ln(1 - x))", "Two gases that mix.",
    Delta_S="J/K: change of entropy", n_1="mol: amount of the first", n_2="mol: amount of the second",
    x="0 to 1: part of the first, n_1/(n_1 + n_2)")

# ---- reactions ----

add = topic("reactions", {
    "T": "K: temperature", "Delta_G": "J/mol signed: change of the Gibbs energy",
    "Delta_G_0": "J/mol signed: change of the Gibbs energy at 1 bar", "Delta_H": "J/mol signed: heat of the reaction",
    "Delta_S": "J/(mol K) signed: change of the entropy", "K": ": equilibrium constant",
    "E": "V signed: voltage", "E_0": "V signed: voltage at 1 bar and 1 mol/L", "n": ": electrons for each reaction",
    "Q_r": ": reaction quotient, products over reactants"})

add("gibbs_energy_of_a_reaction", "Delta_G = Delta_H - T*Delta_S", "A reaction runs by itself if it is negative.")
add("gibbs_energy_and_equilibrium", "Delta_G_0 = -R*T*ln(K)", "Where a reaction stops.")
add("gibbs_energy_away_from_equilibrium", "Delta_G = Delta_G_0 + R*T*ln(Q_r)", "For any mixture.")
add("van_t_hoff_equation", "ln(K_2/K_1) = Delta_H/R*(1/T_1 - 1/T_2)", "How the equilibrium moves with the temperature.",
    K_1=": equilibrium constant at T_1", K_2=": equilibrium constant at T_2", T_1="K: first temperature",
    T_2="K: second temperature")
add("arrhenius_equation", "k = A*exp(-E_a/(R*T))", "Reactions are faster when it is warm.", k="1/s: rate",
    A="1/s: rate without a barrier", E_a="J/mol: activation energy")
add("electrochemical_gibbs_energy", "Delta_G = -n*N_A*e*E", "The energy a battery gives for each mole.")
add("nernst_equation", "E = E_0 - R*T/(n*N_A*e)*ln(Q_r)", "The voltage of a battery that is not fresh.")
add("kirchhoffs_law_of_reactions", "Delta_H_2 = Delta_H_1 + Delta_C_p*(T_2 - T_1)", "The heat of a reaction at another temperature.",
    Delta_H_1="J/mol signed: heat of the reaction at T_1", Delta_H_2="J/mol signed: heat of the reaction at T_2",
    Delta_C_p="J/(mol K) signed: heat capacity of the products minus that of the reactants", T_1="K: first temperature",
    T_2="K: second temperature")
