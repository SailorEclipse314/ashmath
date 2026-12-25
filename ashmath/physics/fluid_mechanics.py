"""Equations of fluid mechanics, beyond those of a first course in matter.py."""

from .equations import topic

__all__ = []

_FLUID = {
    "p": "Pa: pressure", "rho": "kg/m^3: density of the fluid", "v": "m/s: speed", "A": "m^2: area",
    "Q": "m^3/s: volume per second", "eta": "Pa s: viscosity", "nu": "m^2/s: kinematic viscosity",
    "L": "m: length", "D": "m: diameter", "r": "m: radius", "h": "m: height",
    "Delta_p": "Pa: difference of the pressures", "Re": ": Reynolds number"}

# ---- fluids at rest ----

add = topic("fluids at rest", {**_FLUID, "p_0": "Pa: pressure at the bottom",
                               "M": "kg/mol: molar mass, 0.02896 for air",
                               "h": "m signed: height"})

add("specific_gravity", "SG = rho/rho_w", "The density compared with that of water.",
    SG=": specific gravity", rho_w="kg/m^3: density of water")
add("kinematic_viscosity", "nu = eta/rho", "The viscosity divided by the density.")
add("hydrostatic_law", "derivative(p)(z) = -rho*g", "How the pressure changes with the height z.",
    law=True)
add("hydrostatic_force_on_a_wall", "F = rho*g*h_c*A", "The force of water on a flat wall or gate.",
    F="N: force", h_c="m: depth of the center of the wall")
add("center_of_pressure", "y_p = y_c + I_c/(y_c*A)",
    "Where the force on a flat wall acts, measured along the wall from the surface.",
    y_p="m: distance to where the force acts", y_c="m: distance to the center of the wall",
    I_c="m^4: second moment of area about the center")
add("manometer", "p_1 - p_2 = (rho_m - rho)*g*h", "The pressure from the height of a liquid in a tube.",
    p_1="Pa: first pressure", p_2="Pa: second pressure", rho_m="kg/m^3: density of the liquid in the tube",
    h="m signed: difference of the heights")
add("barometric_formula", "p = p_0*exp(-M*g*h/(R*T))",
    "The pressure of the air at a height, if the temperature is the same everywhere.",
    T="K: temperature")
add("barometric_formula_with_a_lapse_rate", "p = p_0*(1 - lapse*h/T_0)**(M*g/(R*lapse))",
    "The pressure of the air at a height, if it gets colder steadily.",
    lapse="K/m: how fast it gets colder, 0.0065 K/m for air", T_0="K: temperature at the bottom")
add("metacentric_height", "h_m = I/V - h_bg", "A ship is stable if this is positive.",
    h_m="m signed: metacentric height", I="m^4: second moment of area at the waterline",
    V="m^3: volume under water", h_bg="m signed: center of mass above the center of buoyancy")
add("rotating_liquid_surface", "z = omega**2*r**2/(2*g)", "The surface of a liquid in a spinning bucket.",
    z="m: height above the middle", omega="rad/s: angular speed", r="m: distance from the middle")
add("accelerated_liquid_surface", "tan(theta) = a/g", "How far the surface tilts in a tank that speeds up.",
    theta="deg 0 to 90: angle of the surface", a="m/s^2: acceleration")
add("young_laplace_equation", "Delta_p = gamma*(1/R_1 + 1/R_2)", "The extra pressure in a curved surface.",
    gamma="N/m: surface tension", R_1="m: first radius of curvature", R_2="m: second radius of curvature",
    Delta_p="Pa: extra pressure")
add("youngs_contact_angle", "gamma*cos(theta) = gamma_sg - gamma_sl", "The angle of a drop on a surface.",
    gamma="N/m: surface tension of the liquid", theta="deg: contact angle",
    gamma_sg="N/m: surface energy between solid and gas",
    gamma_sl="N/m: surface energy between solid and liquid")

# ---- flows without friction ----

add = topic("ideal flow", {
    **_FLUID, "A_1": "m^2: area of the pipe", "A_2": "m^2: area of the narrow part",
    "C_p": "signed: pressure coefficient", "Gamma": "m^2/s signed: circulation", "F": "N: force",
    "theta": "deg: angle from the front"})

add("dynamic_pressure", "q = rho*v**2/2", "The pressure from the motion of a fluid.",
    q="Pa: dynamic pressure")
add("stagnation_pressure", "p_0 = p + rho*v**2/2", "The pressure where a flow is stopped.",
    p_0="Pa: stagnation pressure")
add("pitot_tube", "v = sqrt(2*Delta_p/rho)", "The speed from the difference of two pressures.",
    Delta_p="Pa: stagnation pressure minus pressure")
add("venturi_meter", "Q = A_2*sqrt(2*Delta_p/(rho*(1 - (A_2/A_1)**2)))",
    "The flow from how much the pressure falls in a narrow part.")
add("orifice_plate", "Q = C_d*pi*d**2/4*sqrt(2*Delta_p/(rho*(1 - beta**4)))",
    "The flow through a plate with a hole in a pipe.", C_d=": discharge coefficient, about 0.6",
    d="m: diameter of the hole", beta="0 to 1: diameter of the hole divided by that of the pipe")
add("pressure_coefficient", "C_p = (p - p_inf)/(rho*v**2/2)",
    "The pressure without units: 1 where the flow is stopped, 0 far away.",
    p_inf="Pa: pressure far away", v="m/s: speed far away")
add("cylinder_surface_pressure", "C_p = 1 - 4*sin(theta)**2",
    "The pressure on a cylinder in a flow without friction.")
add("sphere_surface_pressure", "C_p = 1 - 9*sin(theta)**2/4",
    "The pressure on a ball in a flow without friction.")
add("vortex_speed", "v = Gamma/(2*pi*r)", "The speed around a vortex.", v="m/s signed: speed",
    r="m: distance from the middle")
add("line_source_speed", "v = q/(2*pi*r)", "The speed out of a line source.", v="m/s signed: speed",
    q="m^2/s signed: volume per second and length", r="m: distance from the source")
add("circulation_definition", "Gamma = line_integral(u, path)", "The circulation along a closed path.",
    law=True, u="m/s: velocity")
add("vorticity_definition", "vorticity = curl(u)", "How fast a fluid turns at each place, times 2.",
    law=True, vorticity="1/s: vorticity", u="m/s: velocity")
add("laplace_equation_for_potential_flow", "laplacian(phi) = 0",
    "What the potential of a flow obeys, if it doesn't turn or get denser.", law=True,
    phi="m^2/s: potential, with u = gradient(phi)")
add("euler_equations", "rho*(partial(u, t) + dot(u, gradient)(u)) = -gradient(p) + f",
    "Newton's second law for a fluid without friction.", law=True, u="m/s: velocity",
    t="s: time", f="N/m^3: other forces per volume, such as rho*g")
add("kutta_joukowski_theorem", "F_L = rho*v*Gamma", "The lift of a wing for each meter of its length.",
    F_L="N/m signed: lift per length")
add("lift_force", "F_L = C_L*rho*v**2*A/2", "The lift of a wing.", F_L="N signed: lift",
    C_L="signed: lift coefficient", A="m^2: area of the wing")
add("thin_airfoil_lift", "C_L = 2*pi*(alpha - alpha_0)", "The lift of a long thin wing at small angles.",
    C_L="signed: lift coefficient", alpha="deg signed: angle of attack",
    alpha_0="deg signed: angle without lift")
add("induced_drag", "C_D = C_L**2/(pi*e_0*AR)", "The drag that comes with the lift of a wing.",
    C_D=": coefficient of the induced drag", C_L=": lift coefficient",
    e_0=": Oswald efficiency, 1 for an ellipse", AR=": aspect ratio, span^2/area")
add("force_from_a_flow", "F = rho*Q*(v_2 - v_1)", "The force to change the velocity of a flow.",
    F="N signed: force", v_1="m/s signed: velocity before", v_2="m/s signed: velocity after")
add("jet_on_a_wall", "F = rho*A*v**2", "The force of a jet of water that hits a wall.",
    A="m^2: area of the jet")
add("added_mass_of_a_sphere", "m = 2*pi*rho*r**3/3", "The fluid that a ball seems to carry along.",
    m="kg: added mass")
add("wind_turbine_power", "P = C_P*rho*A*v**3/2", "The power of a wind turbine.", P="W: power",
    C_P="0 to 1: power coefficient, 16/27 at most", A="m^2: area that the blades sweep")
add("propeller_thrust", "F = 2*rho*A*(v + v_i)*v_i", "The thrust of an ideal propeller or rotor.",
    F="N: thrust", A="m^2: area that the blades sweep", v="m/s: speed of flight",
    v_i="m/s: speed that the air gains at the propeller")

# ---- viscous flows ----

add = topic("viscous flow", {
    **_FLUID, "tau": "Pa: shear stress", "tau_w": "Pa: shear stress at the wall", "x": "m: distance from the front",
    "u": "m/s signed: velocity", "y": "m: distance from the wall",
    "Re_x": ": Reynolds number v*x/nu", "u_tau": "m/s: friction velocity",
    "epsilon": "W/kg: energy lost per second and mass"})

add("navier_stokes_equations",
    "rho*(partial(u, t) + dot(u, gradient)(u)) = -gradient(p) + eta*laplacian(u) + f",
    "Newton's second law for a fluid with a constant density.", law=True, u="m/s: velocity",
    t="s: time", f="N/m^3: other forces per volume, such as rho*g")
add("continuity_law", "partial(rho, t) + divergence(rho*u) = 0", "No fluid is made or lost.", law=True,
    u="m/s: velocity", t="s: time")
add("incompressible_flow", "divergence(u) = 0", "The same if the density is constant.", law=True,
    u="m/s: velocity")
add("stokes_equations", "gradient(p) = eta*laplacian(u) + f", "Very slow flows.", law=True,
    u="m/s: velocity", f="N/m^3: other forces per volume")
add("vorticity_equation", "partial(w, t) + dot(u, gradient)(w) = dot(w, gradient)(u) + nu*laplacian(w)",
    "How vorticity moves, stretches and spreads out.", law=True, w="1/s: vorticity, curl(u)",
    u="m/s: velocity", t="s: time")
add("couette_flow", "u = v*y/h + slope*y*(h - y)/(2*eta)",
    "The velocity between two plates, of which one moves.", v="m/s signed: speed of the other plate",
    h="m: distance of the plates", slope="Pa/m signed: how fast the pressure falls along the flow")
add("flow_between_plates", "q = h**3*Delta_p/(12*eta*L)", "The flow through a narrow gap.",
    q="m^2/s: volume per second and width", h="m: distance of the plates")
add("pipe_velocity_profile", "u = Delta_p*(r_0**2 - r**2)/(4*eta*L)",
    "The velocity in a pipe if the flow is smooth.", u="m/s: velocity", r_0="m: radius of the pipe",
    r="m: distance from the middle")
add("wall_shear_in_a_pipe", "tau_w = Delta_p*D/(4*L)", "The friction at the wall of a pipe.")
add("film_flow", "u = rho*g*sin(theta)*h**2/(2*eta)", "The speed of a layer that runs down a slope.",
    u="m/s: speed at the surface", theta="deg 0 to 90: slope", h="m: thickness of the layer")
add("rotating_cylinder_viscometer",
    "M = 4*pi*eta*L*omega*r_1**2*r_2**2/(r_2**2 - r_1**2)",
    "The torque to turn a cylinder inside another one.", M="N m: torque", omega="rad/s: angular speed",
    r_1="m: radius of the inner cylinder", r_2="m: radius of the outer cylinder")
add("stokes_settling_speed", "v = 2*(rho_s - rho)*g*r**2/(9*eta)", "How fast a small ball sinks.",
    v="m/s signed: speed", rho_s="kg/m^3: density of the ball")
add("sphere_drag_at_low_reynolds_number", "C_D = 24/Re*(1 + 3*Re/16)",
    "The drag coefficient of a ball for a Reynolds number below about 1.", C_D=": drag coefficient")
add("darcys_law", "Q = k*A*Delta_p/(eta*L)", "The flow through sand or rock.", k="m^2: permeability")
add("ergun_equation",
    "Delta_p/L = 150*eta*(1 - epsilon)**2*v/(epsilon**3*D**2) + 1.75*rho*(1 - epsilon)*v**2/(epsilon**3*D)",
    "The pressure to push a fluid through a bed of grains.", epsilon="0 to 1: part that is empty",
    D="m: diameter of the grains", v="m/s: volume per second and area")
add("viscosity_of_a_suspension", "eta = eta_0*(1 + 5*phi/2)", "Einstein: a few small balls in a fluid.",
    eta_0="Pa s: viscosity of the fluid alone", phi="0 to 1: part of the volume that is balls")
add("power_law_fluid", "tau = tau_1*(rate/rate_1)**n", "Fluids such as paint (n < 1) and starch (n > 1).",
    tau_1="Pa: shear stress at rate_1", rate="1/s: shear rate", rate_1="1/s: shear rate for tau_1",
    n=": flow index, 1 for water")
add("bingham_fluid", "tau = tau_0 + eta*rate", "Toothpaste: it flows only above a stress.",
    tau_0="Pa: yield stress", rate="1/s: shear rate")
add("boundary_layer_thickness", "delta = 4.91*x/sqrt(Re_x)",
    "How thick the slow layer on a flat plate is, up to 99 % of the speed.", delta="m: thickness")
add("boundary_layer_friction", "C_f = 0.664/sqrt(Re_x)", "The friction at one place of a flat plate.",
    C_f=": friction coefficient, tau_w/(rho*v^2/2)")
add("friction_of_a_flat_plate", "C_f = 1.328/sqrt(Re)", "The friction on one side of a whole flat plate.",
    C_f=": friction coefficient", Re=": Reynolds number v*L/nu")
add("turbulent_boundary_layer_thickness", "delta = 0.37*x/Re_x**(1/5)",
    "The same for a turbulent layer, from about Re_x = 500000.", delta="m: thickness")
add("turbulent_boundary_layer_friction", "C_f = 0.0592/Re_x**(1/5)",
    "The friction at one place under a turbulent layer.", C_f=": friction coefficient")
add("oscillating_boundary_layer", "delta = sqrt(2*nu/omega)", "How far a wall that swings moves the fluid.",
    delta="m: thickness", omega="rad/s: angular frequency")
add("friction_velocity", "u_tau = sqrt(tau_w/rho)", "The friction at a wall, written as a speed.")
add("wall_units", "y_plus = y*u_tau/nu", "The distance from a wall without units.",
    y_plus=": distance in wall units")
add("law_of_the_wall", "u = u_tau*(ln(y*u_tau/nu)/kappa + B)", "The velocity in a turbulent flow near a wall.",
    kappa=": von Karman constant, 0.41", B=": 5.0 for a smooth wall")
add("kolmogorov_length", "l = (nu**3/epsilon)**(1/4)", "The size of the smallest swirls of turbulence.",
    l="m: length")
add("kolmogorov_time", "t = sqrt(nu/epsilon)", "How long the smallest swirls last.", t="s: time")
add("kolmogorov_spectrum", "E = C*epsilon**(2/3)*k**(-5/3)", "How the energy of turbulence is spread over sizes.",
    E="m^3/s^2: energy per mass and wave number", C=": Kolmogorov constant, about 1.5", k="rad/m: wave number")
add("eddy_viscosity", "tau = rho*nu_t*slope", "Turbulence acts like more viscosity.",
    nu_t="m^2/s: eddy viscosity", slope="1/s: derivative of the velocity")

# ---- pipes and pumps ----

add = topic("pipes and pumps", {
    **_FLUID, "f": ": Darcy friction factor", "h_f": "m: head that is lost", "roughness": "m: height of the bumps",
    "P": "W: power", "v": "m/s: average speed", "Q_1": "m^3/s: first flow", "Q_2": "m^3/s: second flow",
    "N_1": "rpm: first speed", "N_2": "rpm: second speed", "D_1": "m: first diameter",
    "D_2": "m: second diameter", "p_v": "Pa: vapor pressure"})

add("darcy_weisbach_equation", "h_f = f*L*v**2/(2*g*D)", "The head that a pipe loses to friction.")
add("pressure_loss_in_a_pipe", "Delta_p = f*L*rho*v**2/(2*D)", "The pressure that a pipe loses to friction.")
add("laminar_friction_factor", "f = 64/Re", "For smooth flow, below about Re = 2000.")
add("colebrook_equation", "1/sqrt(f) = -2*log(roughness/(3.7*D) + 2.51/(Re*sqrt(f)))",
    "The friction factor for turbulent flow, above about Re = 4000.")
add("haaland_equation", "1/sqrt(f) = -1.8*log((roughness/(3.7*D))**1.11 + 6.9/Re)",
    "Almost the same as Colebrook's, but quicker by hand.")
add("blasius_friction_factor", "f = 0.316/Re**(1/4)", "For smooth pipes, up to about Re = 100000.")
add("minor_loss", "h_f = K*v**2/(2*g)", "The head that a bend or a valve loses.", K=": loss coefficient")
add("sudden_expansion_loss", "h_f = (v_1 - v_2)**2/(2*g)", "The head lost where a pipe suddenly gets wider.",
    v_1="m/s: speed before", v_2="m/s: speed after")
add("hydraulic_diameter", "D = 4*A/P", "Lets the formulas for round pipes work for other shapes.",
    P="m: length of the edge that is wet", D="m: hydraulic diameter")
add("entrance_length", "L = 0.06*Re*D", "How far it takes until a smooth flow has its final shape.")
add("head_equation",
    "p_1/(rho*g) + v_1**2/(2*g) + z_1 + h_p = p_2/(rho*g) + v_2**2/(2*g) + z_2 + h_f",
    "Bernoulli's equation with a pump and with friction.", p_1="Pa: first pressure",
    p_2="Pa: second pressure", v_1="m/s: first speed", v_2="m/s: second speed",
    z_1="m signed: first height", z_2="m signed: second height",
    h_p="m signed: head from the pump, negative for a turbine")
add("pump_power", "P = rho*g*Q*h/efficiency", "The power that a pump needs.", h="m: head",
    efficiency="0 to 1: efficiency")
add("water_turbine_power", "P = efficiency*rho*g*Q*h", "The power that a water turbine gives.", h="m: head",
    efficiency="0 to 1: efficiency")
add("pump_affinity_flow", "Q_1/Q_2 = N_1/N_2*(D_1/D_2)**3", "The flow of similar pumps.")
add("pump_affinity_head", "h_1/h_2 = (N_1/N_2)**2*(D_1/D_2)**2", "The head of similar pumps.",
    h_1="m: first head", h_2="m: second head")
add("pump_affinity_power", "P_1/P_2 = (N_1/N_2)**3*(D_1/D_2)**5", "The power of similar pumps.",
    P_1="W: first power", P_2="W: second power")
add("net_positive_suction_head", "h = (p - p_v)/(rho*g) + v**2/(2*g)",
    "How far the water before a pump is from boiling.", h="m signed: net positive suction head")
add("water_hammer", "Delta_p = rho*c*Delta_v", "The pressure when a valve closes suddenly.",
    c="m/s: speed of sound in the pipe", Delta_v="m/s: how much slower the water gets")
add("time_to_empty_a_tank", "t = A/A_2*sqrt(2*h/g)", "Through a hole in the bottom.", t="s: time",
    A="m^2: area of the tank", A_2="m^2: area of the hole", h="m: height at the start")

# ---- open channels ----

add = topic("open channels", {
    **_FLUID, "R_h": "m: hydraulic radius", "S": ": slope", "y": "m: depth", "y_1": "m: depth before",
    "y_2": "m: depth after", "q": "m^2/s: volume per second and width", "Fr": ": Froude number",
    "C_d": ": discharge coefficient, about 0.6", "h": "m: height of the water above the edge",
    "b": "m: width"})

add("hydraulic_radius", "R_h = A/P", "Area divided by the wet edge.", P="m: length of the edge that is wet")
add("manning_equation", "v = R_h**(2/3)*sqrt(S)/n", "The speed of a river or canal.",
    n="s/m^(1/3): roughness, 0.013 for concrete, 0.035 for rivers")
add("chezy_equation", "v = C*sqrt(R_h*S)", "The same with another roughness.", C="m^(1/2)/s: Chezy coefficient")
add("bed_shear_stress", "tau = rho*g*R_h*S", "The friction on the ground of a river.", tau="Pa: shear stress")
add("froude_number", "Fr = v/sqrt(g*y)", "Below 1 a flow is slow and deep, above 1 fast and shallow.")
add("specific_energy", "E = y + q**2/(2*g*y**2)", "The energy of a channel flow, as a height.", E="m: energy")
add("critical_depth", "y = (q**2/g)**(1/3)", "The depth with the least energy, where Fr is 1.")
add("hydraulic_jump", "y_2 = y_1*(sqrt(1 + 8*Fr**2) - 1)/2", "The depth after a fast flow suddenly gets slow.",
    Fr=": Froude number before")
add("hydraulic_jump_energy_loss", "Delta_E = (y_2 - y_1)**3/(4*y_1*y_2)", "The energy that a jump loses.",
    Delta_E="m: energy that is lost")
add("rectangular_weir", "Q = 2*C_d*b*sqrt(2*g)*h**(3/2)/3", "The flow over a wall.")
add("v_notch_weir", "Q = 8*C_d*tan(theta/2)*sqrt(2*g)*h**(5/2)/15", "The flow through a V.",
    theta="deg: angle of the V")
add("broad_crested_weir", "Q = C_d*b*sqrt(g)*(2*h/3)**(3/2)", "The flow over a long flat step.",
    C_d=": discharge coefficient, 0.85 to 1")

# ---- numbers without units ----

add = topic("dimensionless numbers", {
    **_FLUID, "gamma": "N/m: surface tension", "alpha": "m^2/s: thermal diffusivity",
    "beta": "1/K: thermal expansion", "Delta_T": "K: difference of the temperatures", "k": "W/(m K): thermal conductivity",
    "h": "W/(m^2 K): heat transfer coefficient", "Delta_rho": "kg/m^3: difference of the densities",
    "omega": "rad/s: angular speed", "D_m": "m^2/s: diffusion coefficient", "L": "m: size",
    "f": "Hz: frequency"})

add("weber_number", "We = rho*v**2*L/gamma", "Motion against surface tension.", We=": Weber number")
add("capillary_number", "Ca = eta*v/gamma", "Viscosity against surface tension.", Ca=": capillary number")
add("bond_number", "Bo = Delta_rho*g*L**2/gamma", "Gravity against surface tension.", Bo=": Bond number")
add("ohnesorge_number", "Oh = eta/sqrt(rho*gamma*L)", "How a drop breaks up.", Oh=": Ohnesorge number")
add("strouhal_number", "St = f*L/v", "How often swirls leave something, about 0.2 for a cylinder.",
    St=": Strouhal number")
add("euler_number", "Eu = Delta_p/(rho*v**2)", "Pressure against motion.", Eu=": Euler number")
add("cavitation_number", "Ca = (p - p_v)/(rho*v**2/2)", "If it is small, water boils from its speed.",
    Ca="signed: cavitation number", p_v="Pa: vapor pressure")
add("prandtl_number", "Pr = nu/alpha", "How velocity spreads compared with heat.", Pr=": Prandtl number")
add("schmidt_number", "Sc = nu/D_m", "How velocity spreads compared with a dissolved substance.",
    Sc=": Schmidt number")
add("peclet_number", "Pe = v*L/alpha", "Heat carried by the flow against heat that spreads.", Pe=": Peclet number")
add("nusselt_number", "Nu = h*L/k", "How much a flow helps to carry heat.", Nu=": Nusselt number")
add("sherwood_number", "Sh = k_m*L/D_m", "The same for a dissolved substance.", Sh=": Sherwood number",
    k_m="m/s: mass transfer coefficient")
add("dittus_boelter_equation", "Nu = 0.023*Re**(4/5)*Pr**(2/5)", "Heating a turbulent flow in a pipe.",
    Nu=": Nusselt number", Pr=": Prandtl number")
add("grashof_number", "Gr = g*beta*Delta_T*L**3/nu**2", "Warm fluid that rises against viscosity.",
    Gr=": Grashof number")
add("rayleigh_number", "Ra = g*beta*Delta_T*L**3/(nu*alpha)",
    "A layer heated from below starts to move above 1708.", Ra=": Rayleigh number")
add("richardson_number", "Ri = g*Delta_rho*L/(rho*v**2)", "Layers of different density against motion.",
    Ri=": Richardson number")
add("archimedes_number", "Ar = g*L**3*rho*Delta_rho/eta**2", "How grains sink or are carried.",
    Ar=": Archimedes number")
add("stokes_number", "Stk = rho_p*d**2*v/(18*eta*L)", "Small ones follow the flow, large ones don't.",
    Stk=": Stokes number", rho_p="kg/m^3: density of the particle", d="m: diameter of the particle")
add("knudsen_number", "Kn = mean_path/L", "Above about 0.1 a gas is no longer a smooth fluid.",
    Kn=": Knudsen number", mean_path="m: mean free path")
add("rossby_number", "Ro = v/(L*f)", "Motion against the turning of the Earth.", Ro=": Rossby number",
    f="1/s: Coriolis parameter")
add("coriolis_parameter", "f = 2*omega*sin(latitude)", "How the turning of the Earth acts at a latitude.",
    f="1/s signed: Coriolis parameter", latitude="deg -90 to 90: latitude")
add("ekman_number", "Ek = nu/(omega*L**2)", "Viscosity against rotation.", Ek=": Ekman number")
add("womersley_number", "Wo = r*sqrt(omega/nu)", "Flows that pulse, like blood.", Wo=": Womersley number",
    omega="rad/s: angular frequency")
add("dean_number", "De = Re*sqrt(D/(2*R_c))", "Flows in bent pipes.", De=": Dean number",
    R_c="m: radius of the bend")
add("deborah_number", "De = t_r/t", "If it is large, a fluid acts like a solid.", De=": Deborah number",
    t_r="s: time that the material needs to relax", t="s: time that you watch")

# ---- gases at high speed ----

add = topic("compressible flow", {
    "Ma": ": Mach number", "Ma_1": "1 to 50: Mach number before the shock",
    "Ma_2": "0 to 1: Mach number after the shock", "gamma": "1 to 2: heat capacity ratio, 1.4 for air",
    "p": "Pa: pressure", "p_0": "Pa: stagnation pressure", "T": "K: temperature", "T_0": "K: stagnation temperature",
    "rho": "kg/m^3: density", "rho_0": "kg/m^3: stagnation density", "A": "m^2: area",
    "A_star": "m^2: area where Ma is 1", "p_1": "Pa: pressure before", "p_2": "Pa: pressure after",
    "T_1": "K: temperature before", "T_2": "K: temperature after", "rho_1": "kg/m^3: density before",
    "rho_2": "kg/m^3: density after", "M": "kg/mol: molar mass, 0.02896 for air",
    "alpha": "deg signed: angle of attack"})

add("stagnation_temperature", "T_0 = T*(1 + (gamma - 1)*Ma**2/2)", "The temperature where a fast gas is stopped.")
add("isentropic_pressure", "p_0 = p*(1 + (gamma - 1)*Ma**2/2)**(gamma/(gamma - 1))",
    "The pressure where a fast gas is stopped without a shock.")
add("isentropic_density", "rho_0 = rho*(1 + (gamma - 1)*Ma**2/2)**(1/(gamma - 1))",
    "The density where a fast gas is stopped without a shock.")
add("critical_pressure", "p = p_0*(2/(gamma + 1))**(gamma/(gamma - 1))", "The pressure where a gas reaches Ma = 1.")
add("nozzle_area", "A/A_star = (2*(1 + (gamma - 1)*Ma**2/2)/(gamma + 1))**((gamma + 1)/(2*(gamma - 1)))/Ma",
    "The area of a nozzle. Each area has a slow flow and one faster than sound.")
add("nozzle_exit_speed", "v = sqrt(2*gamma*R*T_0/((gamma - 1)*M)*(1 - (p/p_0)**((gamma - 1)/gamma)))",
    "How fast a gas leaves a nozzle.", v="m/s: speed")
add("choked_flow", "m_dot = A*p_0*sqrt(gamma*M/(R*T_0))*(2/(gamma + 1))**((gamma + 1)/(2*(gamma - 1)))",
    "The most gas that fits through a hole each second.", m_dot="kg/s: mass per second",
    A="m^2: smallest area")
add("normal_shock_mach_number", "Ma_2 = sqrt((1 + (gamma - 1)*Ma_1**2/2)/(gamma*Ma_1**2 - (gamma - 1)/2))",
    "The Mach number after a shock.")
add("normal_shock_pressure", "p_2/p_1 = 1 + 2*gamma*(Ma_1**2 - 1)/(gamma + 1)", "The pressure after a shock.")
add("normal_shock_density", "rho_2/rho_1 = (gamma + 1)*Ma_1**2/((gamma - 1)*Ma_1**2 + 2)",
    "The density after a shock.")
add("normal_shock_temperature",
    "T_2/T_1 = (1 + 2*gamma*(Ma_1**2 - 1)/(gamma + 1))*((gamma - 1)*Ma_1**2 + 2)/((gamma + 1)*Ma_1**2)",
    "The temperature after a shock.")
add("normal_shock_stagnation_pressure",
    "p_2/p_1 = ((gamma + 1)*Ma_1**2/((gamma - 1)*Ma_1**2 + 2))**(gamma/(gamma - 1))"
    "*((gamma + 1)/(2*gamma*Ma_1**2 - (gamma - 1)))**(1/(gamma - 1))",
    "The stagnation pressure that a shock leaves.", p_1="Pa: stagnation pressure before",
    p_2="Pa: stagnation pressure after")
add("oblique_shock", "tan(theta) = 2*(Ma_1**2*sin(beta)**2 - 1)/(tan(beta)*(Ma_1**2*(gamma + cos(2*beta)) + 2))",
    "A shock from a wedge. There is a weak one and a strong one.", theta="deg 0 to 90: angle that the flow turns",
    beta="deg 0 to 90: angle of the shock")
add("prandtl_meyer_function",
    "nu = sqrt((gamma + 1)/(gamma - 1))*atan(sqrt((gamma - 1)*(Ma_1**2 - 1)/(gamma + 1))) - atan(sqrt(Ma_1**2 - 1))",
    "The angle that a flow has turned around a corner since Ma = 1.", nu="deg: angle",
    Ma_1="1 to 50: Mach number")
add("fanno_flow",
    "f*L/D = (1 - Ma**2)/(gamma*Ma**2) + (gamma + 1)/(2*gamma)*ln((gamma + 1)*Ma**2/(2 + (gamma - 1)*Ma**2))",
    "How long a pipe with friction can be until the gas reaches Ma = 1.", f=": Darcy friction factor",
    L="m: length", D="m: diameter")
add("rayleigh_flow", "T_0/T_star = (gamma + 1)*Ma**2*(2 + (gamma - 1)*Ma**2)/(1 + gamma*Ma**2)**2",
    "The stagnation temperature of a gas that is heated in a pipe.",
    T_star="K: stagnation temperature where Ma is 1")
add("prandtl_glauert_rule", "C_p = C_p0/sqrt(1 - Ma**2)", "The pressure on a wing below the speed of sound.",
    C_p="signed: pressure coefficient", C_p0="signed: pressure coefficient at low speed",
    Ma="0 to 1: Mach number")
add("supersonic_thin_airfoil_lift", "C_L = 4*alpha/sqrt(Ma_1**2 - 1)", "The lift of a thin wing faster than sound.",
    C_L="signed: lift coefficient", Ma_1="1 to 50: Mach number")
add("blast_wave_radius", "r = xi*(E*t**2/rho)**(1/5)", "Sedov and Taylor: how large an explosion is after a time.",
    r="m: radius", xi=": 1.033 for air", E="J: energy", t="s: time", rho="kg/m^3: density of the air around it")
