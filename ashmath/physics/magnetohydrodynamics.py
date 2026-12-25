"""Equations of magnetohydrodynamics: fluids that conduct, in magnetic fields."""

from .equations import topic

__all__ = []

_MHD = {
    "rho": "kg/m^3: density", "v": "m/s: speed", "B": "T: magnetic field", "L": "m: length", "p": "Pa: pressure",
    "sigma": "S/m: conductivity", "D_m": "m^2/s: magnetic diffusivity", "eta": "Pa s: viscosity",
    "v_A": "m/s: Alfven speed, B/sqrt(mu_0*rho)", "c_s": "m/s: speed of sound", "I": "A: current", "a": "m: radius",
    "S": ": Lundquist number"}

# ---- what kind of flow ----

add = topic("magnetohydrodynamics", _MHD)

add("magnetic_diffusivity", "D_m = 1/(mu_0*sigma)", "How fast a magnetic field spreads through a conductor.")
add("magnetic_diffusion_time", "tau = L**2/D_m", "How long a magnetic field takes to fade.", tau="s: time")
add("magnetic_reynolds_number", "Rm = v*L/D_m", "Far above 1, the magnetic field moves with the fluid.",
    Rm=": magnetic Reynolds number")
add("lundquist_number", "S = v_A*L/D_m", "The magnetic Reynolds number of an Alfven wave.")
add("magnetic_prandtl_number", "Pm = nu/D_m", "Friction next to magnetic diffusion.", Pm=": magnetic Prandtl number",
    nu="m^2/s: kinematic viscosity")
add("hartmann_number", "Ha = B*L*sqrt(sigma/eta)", "Magnetic force next to friction. L is half the distance of the walls.",
    Ha=": Hartmann number")
add("stuart_number", "N = sigma*B**2*L/(rho*v)", "Magnetic force next to inertia.", N=": Stuart number")
add("hartmann_layer", "d = sqrt(eta/sigma)/B", "The thickness of the layer at a wall across the field.", d="m: thickness")
add("magnetic_viscosity_of_a_channel", "slope = sigma*B**2*v",
    "The push that a strong field needs for a flow through it, if the current can flow back outside.",
    slope="Pa/m: how much the pressure falls per length")
add("frozen_flux", "B_1*A_1 = B_2*A_2", "In a good conductor, a field gets stronger when its tube gets thinner.",
    law=True, B_1="T: field before", A_1="m^2: area before", B_2="T: field after", A_2="m^2: area after")
add("mhd_pump", "p = J*B*L", "Current across a field pushes liquid metal along.", J="A/m^2: current density",
    p="Pa: pressure it makes", L="m: length of the pump")
add("mhd_generator", "P = K*(1 - K)*sigma*v**2*B**2", "The power that a flow through a field gives, at most for K = 1/2.",
    P="W/m^3: power per volume", K="0 to 1: voltage divided by v*B*L, 0 to 1")

# ---- waves and forces ----

add = topic("mhd waves", {**_MHD, "theta": "deg 0 to 90: angle between the wave and the field"})

add("total_pressure_in_a_field", "p_t = p + B**2/(2*mu_0)", "The gas and the field both push.", p_t="Pa: total pressure")
add("plasma_beta", "beta = 2*mu_0*p/B**2", "Below 1, the field is stronger than the gas.", beta=": plasma beta")
add("magnetic_tension", "f = B**2/(mu_0*R_c)", "Bent field lines pull like rubber bands.", f="N/m^3: force per volume",
    R_c="m: radius of the bend")
add("alfven_wave", "v = v_A*cos(theta)", "It bends the field lines, but doesn't squeeze anything.")
add("magnetosonic_waves", "v**4 - v**2*(c_s**2 + v_A**2) + c_s**2*v_A**2*cos(theta)**2 = 0",
    "The fast and the slow wave, which squeeze the gas.")
add("fast_wave_across_a_field", "v = sqrt(c_s**2 + v_A**2)", "The fast wave at a right angle to the field.")
add("alfven_mach_number", "M_A = v/v_A", "Above 1, a flow is stronger than the field in it.", M_A=": Alfven Mach number")
add("shock_across_a_field",
    "2*(2 - gamma)*X**2 + gamma*(2*beta + (gamma - 1)*beta*M**2 + 2)*X = gamma*(gamma + 1)*beta*M**2",
    "How much a shock squeezes a gas whose field lies in the shock. The field grows just as much.",
    X="1 to 100: density after, divided by the one before", gamma="1.01 to 1.99: heat capacity ratio, 5/3 for a plasma",
    beta=": plasma beta before the shock", M="1 to 1000000: Mach number before the shock")

# ---- instabilities and reconnection ----

add = topic("mhd in nature and machines", _MHD)

add("sweet_parker_reconnection", "v = v_A/sqrt(S)", "How fast field lines flow together, cut and join again.")
add("sweet_parker_layer", "d = L/sqrt(S)", "The layer where the field lines join.", d="m: thickness")
add("petschek_reconnection", "v = pi*v_A/(8*ln(S))", "A much faster way, with shocks.")
add("bennett_pinch", "mu_0*I**2 = 8*pi*N*k_B*(T + T_i)", "The current that holds a plasma together.",
    N="1/m: electrons per length", T="K: temperature of the electrons", T_i="K: temperature of the ions")
add("safety_factor_of_a_tokamak", "q = 2*pi*a**2*B/(mu_0*I*R)", "How often a field line goes the long way around for once the short way.",
    q=": safety factor", R="m: large radius of the ring", B="T: field the long way around")
add("kruskal_shafranov_limit", "I = 2*pi*a**2*B/(mu_0*R)", "With more current, a ring of plasma bends and breaks out.",
    R="m: large radius of the ring", B="T: field the long way around")
add("troyon_limit", "beta = C*I/(a*B)", "The most pressure that a tokamak can hold.", beta=": plasma beta",
    C="T m/A: 2.8e-8 T m/A")
add("magnetic_rayleigh_taylor", "k = mu_0*g*(rho_2 - rho_1)/(2*B**2)",
    "Shorter waves than this along the field don't grow, if a heavy fluid lies on a light one.",
    k="rad/m: wave number", rho_2="kg/m^3: density above", rho_1="kg/m^3: density below")
add("magnetorotational_growth", "rate = 3*omega/4", "How fast fields grow in a disk around a star.", rate="1/s: growth rate",
    omega="rad/s: angular speed of the disk")
add("parker_spiral", "tan(theta) = omega*r*sin(polar)/v", "The solar wind winds up the Sun's field.",
    theta="deg 0 to 90: angle between the field and the way out", omega="rad/s: angular speed of the Sun", r="m: distance",
    polar="deg 0 to 90: angle from the axis of the Sun")
add("magnetopause", "r = R_E*(2*B**2/(mu_0*rho*v**2))**(1/6)", "Where a planet's field stops the solar wind.",
    r="m: distance from the middle of the planet", R_E="m: radius of the planet", B="T: field at its equator",
    rho="kg/m^3: density of the solar wind", v="m/s: speed of the solar wind")
add("elsasser_number", "E_l = sigma*B**2/(rho*omega)", "Magnetic force next to the Coriolis force, about 1 in the Earth's core.",
    E_l=": Elsasser number", omega="rad/s: angular speed")
