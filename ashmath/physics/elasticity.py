"""Equations of elasticity and of the strength of materials, beyond a first course in matter.py."""

from .equations import topic

__all__ = []

_SOLID = {
    "E": "Pa: Young's modulus", "G": "Pa: shear modulus", "K": "Pa: bulk modulus",
    "nu": "-1 to 0.5: Poisson's ratio", "lame": "Pa signed: Lame's first parameter",
    "sigma": "Pa signed: stress", "tau": "Pa signed: shear stress", "strain": "signed: strain",
    "F": "N: force", "A": "m^2: area", "L": "m: length", "rho": "kg/m^3: density",
    "h": "m: thickness", "r": "m: radius", "d": "m: diameter"}

# ---- stress and strain ----

add = topic("elasticity", {
    **_SOLID, "sigma_x": "Pa signed: stress along x", "sigma_y": "Pa signed: stress along y",
    "sigma_z": "Pa signed: stress along z", "tau_xy": "Pa signed: shear stress",
    "strain_x": "signed: strain along x", "strain_y": "signed: strain along y",
    "sigma_1": "Pa signed: largest principal stress", "sigma_2": "Pa signed: middle principal stress",
    "sigma_3": "Pa signed: smallest principal stress", "theta": "deg: angle from x",
    "u": "J/m^3: energy per volume"})

add("hookes_law", "sigma = E*strain", "Stress and strain of a rod that is pulled.")
add("hookes_law_for_shear", "tau = G*gamma", "Stress and strain of a block that is sheared.",
    gamma="rad signed: shear angle")
add("poissons_ratio", "strain_y = -nu*strain", "How much thinner a rod gets when it is pulled.",
    strain="signed: strain along the rod", strain_y="signed: strain across the rod")
add("shear_modulus_from_youngs_modulus", "G = E/(2*(1 + nu))",
    "A material that is the same in all directions has only two independent constants.")
add("bulk_modulus_from_youngs_modulus", "K = E/(3*(1 - 2*nu))", "Infinite for nu = 1/2, like rubber almost has.")
add("youngs_modulus_from_bulk_and_shear", "E = 9*K*G/(3*K + G)", "From the two moduli of volume and shape.")
add("lames_first_parameter", "lame = E*nu/((1 + nu)*(1 - 2*nu))", "The other one is the shear modulus.")
add("p_wave_modulus", "M = E*(1 - nu)/((1 + nu)*(1 - 2*nu))", "The stiffness if the sides can't move.",
    M="Pa: P-wave modulus")
add("hookes_law_in_3d", "strain_x = (sigma_x - nu*(sigma_y + sigma_z))/E + alpha*Delta_T",
    "The strain along x from stresses in all directions and from heating.",
    alpha="1/K: thermal expansion", Delta_T="K signed: change of temperature")
add("hookes_law_for_plane_stress", "sigma_x = E*(strain_x + nu*strain_y)/(1 - nu**2)",
    "The stress in a thin sheet from its strains.")
add("volume_strain", "strain = (1 - 2*nu)*(sigma_x + sigma_y + sigma_z)/E",
    "How much larger the volume gets, as a part of it.", strain="signed: change of volume divided by volume")
add("strain_energy_density", "u = sigma**2/(2*E)", "The energy in a rod that is pulled.")
add("shear_energy_density", "u = tau**2/(2*G)", "The energy in a block that is sheared.")
add("stress_on_a_tilted_plane", "sigma = (sigma_x + sigma_y)/2 + (sigma_x - sigma_y)*cos(2*theta)/2 + tau_xy*sin(2*theta)",
    "The stress in another direction.")
add("shear_stress_on_a_tilted_plane", "tau = -(sigma_x - sigma_y)*sin(2*theta)/2 + tau_xy*cos(2*theta)",
    "The shear stress in another direction.")
add("largest_principal_stress", "sigma_1 = (sigma_x + sigma_y)/2 + sqrt(((sigma_x - sigma_y)/2)**2 + tau_xy**2)",
    "The largest stress in any direction in the plane.")
add("smallest_principal_stress", "sigma_2 = (sigma_x + sigma_y)/2 - sqrt(((sigma_x - sigma_y)/2)**2 + tau_xy**2)",
    "The smallest stress in any direction in the plane.", sigma_2="Pa signed: smallest principal stress")
add("principal_stress_angle", "tan(2*theta) = 2*tau_xy/(sigma_x - sigma_y)",
    "The direction of the principal stresses, which have no shear.", theta="deg -45 to 45: angle from x or y")
add("largest_shear_stress", "tau = sqrt(((sigma_x - sigma_y)/2)**2 + tau_xy**2)",
    "The radius of Mohr's circle.", tau="Pa: largest shear stress in the plane")
add("von_mises_stress", "sigma_v = sqrt(((sigma_1 - sigma_2)**2 + (sigma_2 - sigma_3)**2 + (sigma_3 - sigma_1)**2)/2)",
    "Metal starts to flow when this reaches its yield strength.", sigma_v="Pa: von Mises stress")
add("von_mises_plane_stress", "sigma_v = sqrt(sigma_x**2 - sigma_x*sigma_y + sigma_y**2 + 3*tau_xy**2)",
    "The same for a thin sheet.", sigma_v="Pa: von Mises stress")
add("tresca_stress", "sigma_t = sigma_1 - sigma_3", "Twice the largest shear stress.",
    sigma_t="Pa: Tresca stress")
add("elastic_p_wave_speed", "v = sqrt((K + 4*G/3)/rho)", "Waves in a solid that press and pull.", v="m/s: speed")
add("elastic_s_wave_speed", "v = sqrt(G/rho)", "Waves in a solid that shake sideways.", v="m/s: speed")
add("rod_under_its_own_weight", "Delta_L = rho*g*L**2/(2*E)", "How much longer a hanging rod gets.",
    Delta_L="m: change of length")
add("helical_spring", "k = G*d**4/(8*D**3*n)", "The spring constant of a coil.", k="N/m: spring constant",
    d="m: diameter of the wire", D="m: diameter of the coil", n=": number of turns")
add("bimetal_strip", "1/r = 3*(alpha_2 - alpha_1)*Delta_T/(2*h)",
    "How two layers bend when they get warm, if they are equally thick and stiff.",
    r="m signed: radius of the bend", alpha_1="1/K: first thermal expansion", alpha_2="1/K: second thermal expansion",
    Delta_T="K signed: change of temperature", h="m: thickness of both together")
add("true_strain", "strain_t = ln(1 + strain)", "The strain counted from the length at each moment.",
    strain_t="signed: true strain", strain="-1 to 10: strain")
add("true_stress", "sigma_t = sigma*(1 + strain)", "The force divided by the area at each moment.",
    sigma_t="Pa signed: true stress", strain="-1 to 10: strain")
add("rubber_elasticity", "sigma = G*(stretch - 1/stretch**2)", "The force of rubber, divided by its first area.",
    stretch=": length divided by the first length")
add("cauchy_momentum_equation", "rho*partial(u, t, 2) = divergence(stress) + f", "Newton's second law in a solid.",
    law=True, u="m: how far each place moves", t="s: time", stress="Pa: stress tensor", f="N/m^3: other forces per volume")
add("strain_displacement_law", "strain = (gradient(u) + transpose(gradient(u)))/2",
    "The strain tensor of small movements.", law=True, strain=": strain tensor", u="m: how far each place moves")
add("general_hookes_law", "stress = lame*trace(strain)*identity + 2*G*strain", "Hooke's law for tensors.", law=True,
    stress="Pa: stress tensor", strain=": strain tensor")
add("navier_cauchy_equation", "rho*partial(u, t, 2) = (lame + G)*gradient(divergence(u)) + G*laplacian(u) + f",
    "How a solid moves.", law=True, u="m: how far each place moves", t="s: time", f="N/m^3: other forces per volume")
add("compatibility_equation",
    "partial(strain_x, y, 2) + partial(strain_y, x, 2) = partial(gamma_xy, x, y)",
    "The strains must fit together without gaps.", law=True, x="m: position", y="m: position",
    gamma_xy=": shear angle")

# ---- beams, columns and plates ----

add = topic("beams", {
    **_SOLID, "I": "m^4: second moment of area", "M": "N m signed: bending moment", "w": "N/m: load per length",
    "F": "N: load", "deflection": "m: how far it bends", "b": "m: width", "h": "m: height",
    "V": "N signed: shear force", "slope": "rad: angle at the end"})

add("second_moment_of_a_rectangle", "I = b*h**3/12", "How stiff a shape makes a beam, around its middle.")
add("second_moment_of_a_circle", "I = pi*r**4/4", "A round bar.")
add("second_moment_of_a_tube", "I = pi*(r_2**4 - r_1**4)/4", "A round tube.", r_1="m: inner radius",
    r_2="m: outer radius")
add("second_moment_of_a_triangle", "I = b*h**3/36", "Around its center of mass, parallel to the side b.")
add("second_moment_of_a_box", "I = (b*h**3 - b_1*h_1**3)/12", "A box, or an I-beam with b_1 = b - web.",
    b_1="m: width of the hole", h_1="m: height of the hole")
add("parallel_axis_theorem_for_areas", "I = I_c + A*d**2", "Around another axis.",
    I_c="m^4: second moment about the center", d="m: distance of the axes")
add("radius_of_gyration", "k = sqrt(I/A)", "Where all of the area could be for the same I.", k="m: radius of gyration")
add("section_modulus", "S = I/c", "Bending moment divided by the largest stress.", S="m^3: section modulus",
    c="m: distance from the middle to the edge")
add("bending_stress", "sigma = M*y/I", "The stress in a bent beam.", y="m signed: distance from the middle")
add("beam_curvature", "M = E*I/r", "How much a moment bends a beam.", M="N m: bending moment", r="m: radius of the bend")
add("beam_shear_stress", "tau = V*Q/(I*b)", "The shear stress in a beam.",
    Q="m^3: first moment of the area beyond this place")
add("largest_shear_in_a_rectangular_beam", "tau = 3*V/(2*b*h)", "In the middle of the height.")
add("euler_bernoulli_equation", "derivative(lambda x: E*I*derivative(y, 2)(x), 2) = w", "How a load bends a beam.",
    law=True, y="m: how far it bends", x="m: position", w="N/m signed: load per length")
add("cantilever_with_end_load", "deflection = F*L**3/(3*E*I)", "A beam held at one end, with a load at the other.")
add("cantilever_with_uniform_load", "deflection = w*L**4/(8*E*I)", "A beam held at one end, with a load all along.")
add("cantilever_with_end_moment", "deflection = M*L**2/(2*E*I)", "A beam held at one end and turned at the other.",
    M="N m: moment")
add("cantilever_end_slope", "slope = F*L**2/(2*E*I)", "The angle at the end with a load there.")
add("simple_beam_with_center_load", "deflection = F*L**3/(48*E*I)", "A beam on two supports.")
add("simple_beam_with_uniform_load", "deflection = 5*w*L**4/(384*E*I)", "A beam on two supports.")
add("fixed_beam_with_center_load", "deflection = F*L**3/(192*E*I)", "A beam held at both ends.")
add("fixed_beam_with_uniform_load", "deflection = w*L**4/(384*E*I)", "A beam held at both ends.")
add("largest_moment_with_center_load", "M = F*L/4", "A beam on two supports.", M="N m: largest moment")
add("largest_moment_with_uniform_load", "M = w*L**2/8", "A beam on two supports.", M="N m: largest moment")
add("beam_vibration", "f = beta**2/(2*pi)*sqrt(E*I/(mu*L**4))", "The frequency at which a beam swings.",
    f="Hz: frequency", beta=": 3.1416 for two supports, 1.8751 held at one end, 4.7300 held at both or free",
    mu="kg/m: mass per length")
add("euler_buckling", "F = pi**2*E*I/(K*L)**2", "The load at which a column suddenly bends.",
    F="N: critical load", K=": 1 with hinges, 0.5 held at both ends, 0.7 held at one, 2 with a free end")
add("slenderness_ratio", "slenderness = K*L/k", "How thin a column is.", slenderness=": slenderness ratio",
    K=": 1 with hinges, 0.5 held at both ends, 0.7 held at one, 2 with a free end", k="m: radius of gyration")
add("critical_buckling_stress", "sigma = pi**2*E/slenderness**2", "The stress at which a column bends.",
    sigma="Pa: critical stress", slenderness=": slenderness ratio")
add("johnson_buckling", "sigma = sigma_y - (sigma_y*slenderness/(2*pi))**2/E", "For columns that aren't so thin.",
    sigma="Pa: critical stress", sigma_y="Pa: yield strength", slenderness=": slenderness ratio")
add("plate_stiffness", "D = E*h**3/(12*(1 - nu**2))", "What E*I is for a beam, for each meter of a plate.",
    D="N m: stiffness", h="m: thickness")
add("clamped_round_plate", "deflection = p*r**4/(64*D)", "A round plate that is held at its edge, under a pressure.",
    p="Pa: pressure", D="N m: plate stiffness")
add("supported_round_plate", "deflection = (5 + nu)*p*r**4/((1 + nu)*64*D)", "A round plate that lies on its edge.",
    p="Pa: pressure", D="N m: plate stiffness")
add("plate_equation", "laplacian(laplacian(z)) = p/D", "How a pressure bends a thin plate.", law=True,
    z="m: how far it bends", p="Pa: pressure", D="N m: plate stiffness")

# ---- twisting, and pressure vessels ----

add = topic("torsion and pressure", {
    **_SOLID, "T": "N m: torque", "J": "m^4: torsion constant", "p": "Pa: pressure inside",
    "r_1": "m: inner radius", "r_2": "m: outer radius", "omega": "rad/s: angular speed"})

add("twist_of_a_shaft", "twist = T*L/(G*J)", "How far a torque turns the end of a shaft.", twist="rad: angle")
add("torsion_stress", "tau = T*r/J", "The shear stress in a round shaft.", tau="Pa: shear stress",
    r="m: distance from the middle")
add("torsion_constant_of_a_shaft", "J = pi*r**4/2", "A round bar.")
add("torsion_constant_of_a_tube", "J = pi*(r_2**4 - r_1**4)/2", "A round tube.")
add("torsion_constant_of_a_strip", "J = b*h**3/3", "A strip that is much wider than thick.", b="m: width")
add("thin_tube_torsion", "tau = T/(2*A*h)", "Bredt: the stress in a thin tube of any shape.",
    tau="Pa: shear stress", A="m^2: area inside")
add("hoop_stress", "sigma = p*r/h", "The stress around a thin pipe or tank.")
add("longitudinal_stress", "sigma = p*r/(2*h)", "The stress along a thin pipe or tank with closed ends.")
add("sphere_wall_stress", "sigma = p*r/(2*h)", "The stress in a thin hollow ball.")
add("thick_pipe_hoop_stress", "sigma = p*r_1**2*(1 + (r_2/r)**2)/(r_2**2 - r_1**2)",
    "Lame: the stress around a thick pipe.", r="m: distance from the middle")
add("thick_pipe_radial_stress", "sigma = p*r_1**2*(1 - (r_2/r)**2)/(r_2**2 - r_1**2)",
    "Lame: the stress outward in a thick pipe.", r="m: distance from the middle")
add("rotating_ring_stress", "sigma = rho*omega**2*r**2", "The stress in a thin ring that spins.")
add("rotating_disk_stress", "sigma = (3 + nu)*rho*omega**2*r**2/8", "The largest stress in a disk that spins.")

# ---- when things break ----

add = topic("strength", {
    **_SOLID, "sigma_y": "Pa: yield strength", "sigma_u": "Pa: tensile strength", "sigma_e": "Pa: fatigue limit",
    "sigma_a": "Pa: amplitude of the stress", "sigma_m": "Pa: average stress", "a": "m: length of the crack",
    "K_I": "MPa m^(1/2): stress intensity", "N": ": number of cycles", "n": ": exponent",
    "rate": "1/s: strain per second"})

add("safety_factor", "n = strength/sigma", "How many times more it could carry.", n=": safety factor",
    strength="Pa: strength", sigma="Pa: stress")
add("stress_concentration", "sigma_max = K_t*sigma", "Holes and corners make the stress larger.",
    sigma_max="Pa signed: largest stress", K_t=": stress concentration factor, 3 at a round hole")
add("stress_at_an_elliptic_hole", "sigma_max = sigma*(1 + 2*a/b)", "Inglis: a narrow hole is worse.",
    sigma_max="Pa signed: largest stress", a="m: half width across the pull", b="m: half width along the pull")
add("stress_intensity", "K_I = Y*sigma*sqrt(pi*a)", "A crack grows when this reaches the fracture toughness.",
    Y=": shape factor, 1 for a crack in a large plate", sigma="Pa: stress",
    a="m: half length of a crack inside, or length of one at the edge")
add("griffith_criterion", "sigma = sqrt(2*E*gamma/(pi*a))", "The stress that breaks something brittle.",
    sigma="Pa: stress", gamma="J/m^2: surface energy", a="m: half length of the crack")
add("energy_release_rate", "G_I = K_I**2/E", "The energy that a crack frees for each area.", G_I="J/m^2: energy release rate")
add("crack_plastic_zone", "r = (K_I/sigma_y)**2/(2*pi)", "Where the metal flows in front of a crack.", r="m: size")
add("paris_law", "growth = growth_1*(Delta_K/K_1)**n", "How much a crack grows in each cycle.",
    growth="m: growth per cycle", growth_1="m: growth per cycle at K_1", Delta_K="MPa m^(1/2): range of the stress intensity",
    K_1="MPa m^(1/2): the range that goes with growth_1")
add("basquins_law", "sigma_a = sigma_f*(2*N)**b", "How many cycles something lasts.",
    sigma_f="Pa: fatigue strength coefficient", b="-1 to 0: exponent, about -0.1")
add("coffin_manson_relation", "strain_p = strain_f*(2*N)**c", "The same for a few very strong cycles.",
    strain_p=": amplitude of the plastic strain", strain_f=": fatigue ductility coefficient",
    c="-1 to 0: exponent, about -0.6")
add("goodman_relation", "sigma_a/sigma_e + sigma_m/sigma_u = 1/n", "Stress that swings around an average.",
    n=": safety factor")
add("soderberg_relation", "sigma_a/sigma_e + sigma_m/sigma_y = 1/n", "The same, more careful.", n=": safety factor")
add("gerber_relation", "sigma_a/sigma_e + (sigma_m/sigma_u)**2 = 1", "The same, closer to most measurements.")
add("miners_rule", "damage = n_1/N_1 + n_2/N_2", "Two kinds of cycles. It breaks at about 1.", damage=": damage",
    n_1=": first number of cycles", N_1=": cycles it would last with the first stress", n_2=": second number of cycles",
    N_2=": cycles it would last with the second stress")
add("hall_petch_relation", "sigma_y = sigma_0 + k*sqrt(1/d)", "Metal with smaller grains is stronger.",
    sigma_0="Pa: strength of one large crystal", k="MPa m^(1/2): strengthening coefficient", d="m: size of the grains")
add("strain_hardening", "sigma = C*strain**n", "Hollomon: metal gets stronger when it is deformed.",
    sigma="Pa: true stress", strain=": plastic strain", C="Pa: strength coefficient")
add("ramberg_osgood_equation", "strain = sigma/E + 0.002*(sigma/sigma_y)**n", "The stress-strain curve of a metal.",
    sigma="Pa: stress", strain=": strain")
add("resilience", "u = sigma_y**2/(2*E)", "The energy that it takes without staying bent.", u="J/m^3: energy per volume")
add("schmids_law", "tau = sigma*cos(phi)*cos(theta)", "The shear stress on a slip plane of a crystal.",
    phi="deg 0 to 90: angle to the normal of the plane", theta="deg 0 to 90: angle to the slip direction")
add("mohr_coulomb_criterion", "tau = cohesion + sigma*tan(phi)", "When soil or rock slips.", tau="Pa: shear stress",
    cohesion="Pa: cohesion", sigma="Pa: pressure on the plane", phi="deg 0 to 90: friction angle")
add("vickers_hardness", "HV = 2*F*sin(theta/2)/d**2", "Hardness from the mark of a diamond.",
    HV="Pa: hardness", theta="deg: angle of the diamond, 136 deg", d="m: diagonal of the mark")
add("brinell_hardness", "HB = 2*F/(pi*D*(D - sqrt(D**2 - d**2)))", "Hardness from the mark of a ball.",
    HB="Pa: hardness", D="m: diameter of the ball", d="m: diameter of the mark")
add("norton_creep", "rate = rate_1*(sigma/sigma_1)**n*exp(-Q/(R*T))", "How fast hot metal slowly stretches.",
    rate_1="1/s: a constant of the material", sigma="Pa: stress", sigma_1="Pa: the stress for rate_1",
    Q="J/mol: activation energy", T="K: temperature")
add("rule_of_mixtures", "E = f*E_f + (1 - f)*E_m", "The stiffness of a composite along its fibers.",
    f="0 to 1: part of the volume that is fibers", E_f="Pa: Young's modulus of the fibers", E_m="Pa: Young's modulus between them")
add("inverse_rule_of_mixtures", "1/E = f/E_f + (1 - f)/E_m", "The stiffness of a composite across its fibers.",
    f="0 to 1: part of the volume that is fibers", E_f="Pa: Young's modulus of the fibers", E_m="Pa: Young's modulus between them")
add("foam_stiffness", "E = E_s*(rho/rho_s)**2", "Gibson and Ashby: foams with open cells.",
    E_s="Pa: Young's modulus of the solid", rho_s="kg/m^3: density of the solid")

# ---- things that touch ----

add = topic("contact", {
    **_SOLID, "E_c": "Pa: contact modulus", "R_c": "m: contact radius of curvature", "a": "m: radius of the area that touches"})

add("contact_modulus", "1/E_c = (1 - nu_1**2)/E_1 + (1 - nu_2**2)/E_2", "How stiff two things are together.",
    E_1="Pa: first Young's modulus", E_2="Pa: second Young's modulus", nu_1="-1 to 0.5: first Poisson's ratio",
    nu_2="-1 to 0.5: second Poisson's ratio")
add("contact_radius_of_curvature", "1/R_c = 1/r_1 + 1/r_2", "Two balls that touch.", r_1="m: first radius",
    r_2="m: second radius")
add("hertz_contact_radius", "a = (3*F*R_c/(4*E_c))**(1/3)", "How large the area is where two balls touch.")
add("hertz_contact_pressure", "p = 3*F/(2*pi*a**2)", "The largest pressure between two balls.", p="Pa: largest pressure")
add("hertz_contact_depth", "depth = a**2/R_c", "How far two balls press into each other.", depth="m: depth")
add("hertz_contact_force", "F = 4*E_c*sqrt(R_c)*depth**(3/2)/3", "The force to press two balls together.",
    depth="m: how far they press into each other")
add("hertz_line_contact", "b = sqrt(4*F*R_c/(pi*L*E_c))", "Two cylinders side by side.",
    b="m: half width of the strip that touches", L="m: length of the strip")
add("jkr_adhesion", "F = 3*pi*w*R_c/2", "The force to pull two soft balls apart that stick together.",
    w="J/m^2: energy to separate the surfaces")

# ---- slow materials ----

add = topic("viscoelasticity", {
    **_SOLID, "t": "s: time", "eta": "Pa s: viscosity", "tau": "s: relaxation time",
    "sigma": "Pa: stress", "strain": ": strain", "omega": "rad/s: angular frequency"})

add("relaxation_time", "tau = eta/E", "How long a spring and a damper need.")
add("maxwell_relaxation", "sigma = sigma_0*exp(-t/tau)", "The stress fades while the length stays the same.",
    sigma_0="Pa: stress at the start")
add("maxwell_creep", "strain = sigma/E + sigma*t/eta", "It stretches at once, and then flows.")
add("kelvin_voigt_creep", "strain = sigma*(1 - exp(-t/tau))/E", "It stretches slowly up to an end.")
add("standard_linear_solid", "E = E_1 + (E_0 - E_1)*exp(-t/tau)", "A stiffness that falls with time.",
    E="Pa: stiffness after a time", E_0="Pa: stiffness at the start", E_1="Pa: stiffness at the end")
add("storage_modulus", "E_s = E*(omega*tau)**2/(1 + (omega*tau)**2)", "The springy part, when it is shaken.",
    E_s="Pa: storage modulus")
add("loss_modulus", "E_l = E*omega*tau/(1 + (omega*tau)**2)", "The part that turns into heat, when it is shaken.",
    E_l="Pa: loss modulus")
add("loss_tangent", "tan(delta) = E_l/E_s", "How much a material dampens.", delta="deg 0 to 90: phase angle",
    E_l="Pa: loss modulus", E_s="Pa: storage modulus")
add("wlf_equation", "log(a_T) = -C_1*(T - T_r)/(C_2 + T - T_r)", "Polymers are faster when they are warm.",
    a_T=": how many times slower than at T_r", C_1=": 17.44 if T_r is the glass temperature",
    C_2="K: 51.6 K if T_r is the glass temperature", T="K: temperature", T_r="K: temperature to compare with")
add("boltzmann_superposition", "stress(t) = integral(0, t, lambda s: E(t - s)*derivative(strain)(s))",
    "The stress depends on everything that happened before.", law=True, t="s: time", s="s: earlier time",
    E="Pa: relaxation modulus", stress="Pa: stress", strain=": strain")
