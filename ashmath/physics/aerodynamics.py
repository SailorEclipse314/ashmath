"""Equations of aerodynamics: wings, speeds near and above that of sound, airplanes and propellers."""

from .equations import topic

__all__ = []

_AIR = {
    "rho": "kg/m^3: density of the air", "v": "m/s: speed", "A": "m^2: area of the wing", "W": "N: weight",
    "C_L": "signed: lift coefficient", "C_D": ": drag coefficient", "C_D0": ": drag coefficient without lift",
    "AR": ": aspect ratio, span^2/area", "e_0": ": Oswald efficiency, about 0.8", "b": "m: span",
    "Ma": ": Mach number", "gamma": "1 to 2: heat capacity ratio, 1.4 for air"}

# ---- wings ----

add = topic("aerodynamics", {
    **_AIR, "c": "m: chord, the length from front to back", "C_p": "signed: pressure coefficient",
    "C_p0": "signed: pressure coefficient at low speed", "a_0": "1/rad: lift slope of the airfoil, about 2 pi",
    "a": "1/rad: lift slope of the wing", "alpha": "deg signed: angle of attack",
    "C_m": "signed: moment coefficient around the quarter chord", "taper": "0 to 1: chord at the tip divided by the root's",
    "Gamma": "m^2/s: circulation", "sweep": "deg 0 to 90: how far the wing points back",
    "thickness": ": thickness divided by the chord"})

add("aspect_ratio", "AR = b**2/A", "How long and thin a wing is.")
add("mean_aerodynamic_chord", "c = 2*c_r*(1 + taper + taper**2)/(3*(1 + taper))", "The chord that a tapered wing counts with.",
    c_r="m: chord at the root")
add("drag_polar", "C_D = C_D0 + C_L**2/(pi*e_0*AR)", "The drag of a whole airplane.")
add("induced_angle", "alpha = C_L/(pi*AR)", "How much the wing's own vortices turn the air down.",
    alpha="deg signed: angle that is lost")
add("lift_slope_of_a_wing", "a = a_0/(1 + a_0/(pi*e_0*AR))", "A short wing gets less lift for each degree.")
add("helmbold_equation", "a = 2*pi*AR/(2 + sqrt(AR**2 + 4))", "The same for very short wings.")
add("center_of_pressure_of_an_airfoil", "x_p = c*(1/4 - C_m/C_L)", "Where the lift acts.",
    x_p="m signed: distance from the front", C_L=": lift coefficient")
add("moment_around_the_front", "C_f = C_m - C_L/4", "The moment around the leading edge.",
    C_f="signed: moment coefficient around the front")
add("wake_vortex_strength", "Gamma = 4*W/(pi*rho*v*b)", "The vortices behind an airplane with an elliptical lift.")
add("wake_vortex_descent", "w = 2*Gamma/(pi**2*b)", "How fast these two vortices sink.", w="m/s: speed down")
add("ground_effect", "factor = (16*h/b)**2/(1 + (16*h/b)**2)", "Close to the ground, the induced drag is only this part.",
    factor="0 to 1: part of the induced drag", h="m: height of the wing")
add("karman_tsien_rule", "C_p = C_p0/(sqrt(1 - Ma**2) + Ma**2*C_p0/(2*(1 + sqrt(1 - Ma**2))))",
    "The pressure on a wing below the speed of sound, better than Prandtl and Glauert.", Ma="0 to 1: Mach number")
add("critical_pressure_coefficient",
    "C_p = 2/(gamma*Ma**2)*(((2 + (gamma - 1)*Ma**2)/(gamma + 1))**(gamma/(gamma - 1)) - 1)",
    "Where the pressure is this low, the air reaches the speed of sound.", Ma="0.01 to 1: Mach number")
add("mach_number_across_a_swept_wing", "Ma_n = Ma*cos(sweep)", "Only this part counts, so fast wings point back.",
    Ma_n=": Mach number across the wing")
add("korn_equation", "Ma_d = kappa/cos(sweep) - thickness/cos(sweep)**2 - C_L/(10*cos(sweep)**3)",
    "The Mach number where the drag starts to rise fast.", Ma_d=": drag divergence Mach number",
    kappa=": 0.87 for old airfoils, 0.95 for supercritical ones", C_L=": lift coefficient")
add("supersonic_wave_drag", "C_D = 4*(alpha**2 + thickness**2)/sqrt(Ma**2 - 1)",
    "The drag of a thin diamond without friction, faster than sound.", Ma="1 to 50: Mach number")
add("newtonian_flow", "C_p = 2*sin(theta)**2", "The pressure at very high Mach numbers.", C_p=": pressure coefficient",
    theta="deg 0 to 90: angle of the surface to the flow")
add("recovery_temperature", "T_r = T*(1 + r*(gamma - 1)*Ma**2/2)", "How hot the skin of a fast airplane gets.",
    T_r="K: temperature of the skin", T="K: temperature of the air", r="0 to 1: 0.85 for smooth flow, 0.89 for turbulent")
add("sutton_graves_equation", "q = k*sqrt(rho/r)*v**3", "The heating of a blunt nose at reentry.",
    q="W/m^2: heating", k="kg^(1/2)/m: 1.7415e-4 for the Earth", r="m: radius of the nose")
add("sutherlands_law", "eta = eta_0*(T/T_0)**(3/2)*(T_0 + S)/(T + S)", "The viscosity of a gas.",
    eta="Pa s: viscosity", eta_0="Pa s: viscosity at T_0, 1.716e-5 for air", T="K: temperature",
    T_0="K: 273.15 K for air", S="K: 110.4 K for air")

# ---- airplanes ----

add = topic("flight", {
    **_AIR, "F": "N: thrust", "L_D": ": lift divided by drag", "n": ": load factor, lift divided by weight",
    "bank": "deg 0 to 90: how far the airplane leans", "m_0": "kg: mass at the start", "m_1": "kg: mass at the end",
    "C_L": ": lift coefficient", "C_Lmax": ": largest lift coefficient, 1.2 to 3", "efficiency": "0 to 1: efficiency of the propeller"})

add("lift_equals_weight", "W = rho*v**2*A*C_L/2", "Level flight.")
add("stall_speed", "v = sqrt(2*W/(rho*A*C_Lmax))", "The slowest speed at which the wings carry the airplane.")
add("lift_to_drag_ratio", "L_D = C_L/C_D", "How far a glider gets for each meter of height.")
add("thrust_in_level_flight", "F = W/L_D", "The thrust that is as large as the drag.")
add("glide_angle", "tan(theta) = 1/L_D", "How steeply an airplane sinks without its engine.",
    theta="deg 0 to 90: angle down")
add("best_glide_lift_coefficient", "C_L = sqrt(pi*e_0*AR*C_D0)", "Where lift divided by drag is largest.")
add("best_lift_to_drag_ratio", "L_D = sqrt(pi*e_0*AR/C_D0)/2", "The largest lift divided by drag.")
add("best_glide_speed", "v = sqrt(2*W/(rho*A))*(1/(pi*e_0*AR*C_D0))**(1/4)", "The speed for the longest glide.")
add("rate_of_climb", "climb = (F - D)*v/W", "The power that is left lifts the airplane.",
    climb="m/s signed: speed up", D="N: drag")
add("load_factor_in_a_turn", "n = 1/cos(bank)", "How heavy everything feels in a level turn.")
add("turn_radius", "r = v**2/(g*tan(bank))", "The circle of a level turn.", r="m: radius")
add("rate_of_turn", "omega = g*tan(bank)/v", "How fast an airplane turns.", omega="rad/s: angular speed")
add("stall_speed_in_a_turn", "v = v_s*sqrt(n)", "An airplane stalls earlier in a turn.", v_s="m/s: stall speed in level flight")
add("pull_up_radius", "r = v**2/(g*(n - 1))", "The circle in which an airplane is pulled up.", r="m: radius",
    n="1 to 100: load factor")
add("gust_load_factor", "n = 1 + rho*v*a*w*A/(2*W)", "What a sudden wind from below does.", a="1/rad: lift slope",
    w="m/s: speed of the gust")
add("equivalent_airspeed", "v_e = v*sqrt(rho/rho_0)", "The speed at sea level with the same dynamic pressure.",
    v_e="m/s: equivalent airspeed", rho_0="kg/m^3: density at sea level, 1.225 kg/m^3")
add("breguet_range_of_a_jet", "s = v*L_D/(g*use)*ln(m_0/m_1)", "How far a jet gets with its fuel.", s="m: range",
    use="kg/(N s): fuel per thrust and time, about 1.6e-5 kg/(N s)")
add("breguet_endurance_of_a_jet", "t = L_D/(g*use)*ln(m_0/m_1)", "How long a jet can stay in the air.", t="s: time",
    use="kg/(N s): fuel per thrust and time, about 1.6e-5 kg/(N s)")
add("breguet_range_with_propellers", "s = efficiency*L_D/(g*use)*ln(m_0/m_1)", "How far an airplane with propellers gets.",
    s="m: range", use="kg/J: fuel per energy, about 8e-8 kg/J")
add("takeoff_distance", "s = 1.44*W**2/(g*rho*A*C_Lmax*F)", "The way on the ground, up to 1.2 times the stall speed.",
    s="m: distance")
add("static_margin", "margin = (x_n - x_c)/c", "An airplane is stable if this is positive.",
    margin="signed: static margin", x_n="m: place of the neutral point, from the front",
    x_c="m: place of the center of mass, from the front", c="m: chord of the wing")
add("phugoid_period", "T = pi*sqrt(2)*v/g", "Lanchester: an airplane that slowly goes up and down.", T="s: period")

# ---- propellers and engines ----

add = topic("propellers and jets", {
    "rho": "kg/m^3: density of the air", "v": "m/s: speed of flight", "D": "m: diameter", "n": "1/s: turns per second",
    "F": "N: thrust", "P": "W: power", "J": ": advance ratio", "C_T": ": thrust coefficient", "C_P": ": power coefficient",
    "efficiency": "0 to 1: efficiency", "A": "m^2: area that the blades sweep", "v_e": "m/s: speed of the jet"})

add("advance_ratio", "J = v/(n*D)", "How far a propeller goes in one turn, in diameters.")
add("thrust_coefficient", "C_T = F/(rho*n**2*D**4)", "The thrust of a propeller without units.")
add("power_coefficient", "C_P = P/(rho*n**3*D**5)", "The power of a propeller without units.")
add("propeller_efficiency", "efficiency = J*C_T/C_P", "The part of the power that pushes the airplane.")
add("froude_efficiency", "efficiency = 2/(1 + v_e/v)", "A slow wide jet wastes less than a fast thin one.")
add("jet_engine_thrust", "F = m_dot*(v_e - v)", "The thrust of a jet engine.", m_dot="kg/s: air per second")
add("speed_of_the_air_in_hover", "v_i = sqrt(F/(2*rho*A))", "How fast a rotor blows the air down.",
    v_i="m/s: speed at the rotor")
add("hover_power", "P = sqrt(F**3/(2*rho*A))", "The least power that a helicopter needs to hover.")
add("figure_of_merit", "M = sqrt(F**3/(2*rho*A))/P", "How good a rotor is, about 0.7.", M="0 to 1: figure of merit",
    P="W: power that the rotor needs")
add("tip_speed_ratio", "ratio = omega*r/v", "How fast the tips of a wind turbine are, compared with the wind.",
    ratio=": tip speed ratio", omega="rad/s: angular speed", r="m: length of a blade", v="m/s: speed of the wind")
