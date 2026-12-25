"""Equations of continuum mechanics: large deformations, rubber, and the balance laws of all materials."""

from .equations import topic

__all__ = []

add = topic("continuum mechanics", {
    "stretch": "0.01 to 100: length divided by the length at the start", "rho": "kg/m^3: density",
    "rho_0": "kg/m^3: density at the start", "J": ": volume divided by the volume at the start",
    "sigma": "Pa signed: true stress", "G": "Pa: shear modulus", "gamma": "signed: shear, the way moved divided by the height",
    "u": "m/s: velocity", "t": "s: time", "F": "1: deformation gradient", "stress": "Pa: true stress (Cauchy)",
    "f": "N/m^3: force per volume, such as rho*g", "strain": "signed: strain", "e": "J/kg: energy per mass",
    "q": "W/m^2: heat flow", "D": "1/s: rate of strain", "C": "1: right Cauchy-Green tensor"})

# ---- how a material is deformed ----

add("stretch_ratio", "stretch = L/L_0", "How long a line in the material gets.", L="m: length",
    L_0="m: length at the start")
add("deformation_gradient", "F = jacobian(place_after)", "How each small vector in a material changes.", law=True,
    place_after="m: where each place goes, a function of where it was")
add("volume_ratio", "J = det(F)", "How much larger the volume gets.", law=True)
add("right_cauchy_green_tensor", "C = transpose(F)*F", "The deformation without its rotation.", law=True)
add("polar_decomposition_law", "F = R*U", "Every deformation is a stretch and then a rotation.", law=True,
    R="1: rotation", U="1: stretch tensor, sqrt(C)")
add("green_lagrange_strain", "strain = (transpose(F)*F - identity)/2", "The strain for large deformations.",
    law=True, strain="1: Green-Lagrange strain")
add("green_strain_of_a_stretch", "strain = (stretch**2 - 1)/2", "The Green-Lagrange strain of a line.")
add("almansi_strain_of_a_stretch", "strain = (1 - 1/stretch**2)/2", "The Euler-Almansi strain of a line.")
add("logarithmic_strain", "strain = ln(stretch)", "Hencky: strains of one stretch after another add up.")
add("nansons_formula", "area_after*normal_after = J*transpose(inverse(F))*area*normal",
    "How an area and its direction change.", law=True, area="m^2: area", area_after="m^2: area afterwards",
    normal="1: direction of the area", normal_after="1: direction afterwards")
add("density_after_a_deformation", "rho = rho_0/J", "The mass stays the same.")
add("rotation_in_simple_shear", "tan(theta) = gamma/2", "How far simple shear turns a material.",
    theta="deg 0 to 90: angle", gamma=": shear, the way moved divided by the height")
add("largest_stretch_in_simple_shear", "stretch - 1/stretch = gamma", "The direction that is stretched most.",
    stretch="1 to 100: largest stretch", gamma=": shear, the way moved divided by the height")

# ---- balance laws ----

add("reynolds_transport_theorem",
    "derivative(lambda t: volume_integral(q, V(t)))(t) = volume_integral(partial(q, t) + divergence(q*u), V(t))",
    "How the amount of something changes in a volume that moves along.", law=True,
    q="1/m^3: amount per volume", V="m^3: volume that moves along")
add("cauchys_stress_theorem", "traction = stress*normal", "The force for each area on any plane.", law=True,
    traction="Pa: force per area", normal="1: direction of the plane")
add("balance_of_angular_momentum", "stress = transpose(stress)", "The stress tensor is symmetric.", law=True)
add("equilibrium_equation", "divergence(stress) + f = 0", "The forces in a material at rest.", law=True)
add("rate_of_strain", "D = (gradient(u) + transpose(gradient(u)))/2", "How fast a material is deformed.", law=True)
add("balance_of_energy", "rho*material_derivative(e, u) = trace(stress*D) - divergence(q) + rho*heating",
    "The energy in a material comes from the work of the stresses and from heat.", law=True,
    heating="W/kg: heating per mass")
add("clausius_duhem_inequality",
    "rho*material_derivative(s, u) + divergence(q/T) - rho*heating/T >= 0",
    "The second law of thermodynamics at each place.", law=True, s="J/(kg K): entropy per mass",
    T="K: temperature", heating="W/kg: heating per mass")
add("first_piola_kirchhoff_stress", "P = J*stress*transpose(inverse(F))", "The force divided by the area at the start.",
    law=True, P="Pa: nominal stress")
add("second_piola_kirchhoff_stress", "S = J*inverse(F)*stress*transpose(inverse(F))",
    "The stress that belongs to the Green-Lagrange strain.", law=True, S="Pa: second Piola-Kirchhoff stress")
add("hyperelastic_stress", "S = 2*partial(W, C)", "The stress of a material that stores all of the work.",
    law=True, S="Pa: second Piola-Kirchhoff stress", W="J/m^3: energy per volume")
add("newtonian_fluid_stress", "stress = -p*identity + 2*eta*D", "The stress in a fluid like water.", law=True,
    p="Pa: pressure", eta="Pa s: viscosity")

# ---- rubber, whose volume stays the same ----

add("rubber_shear_modulus", "G = n*k_B*T", "Rubber is stiff because its long molecules like disorder.",
    n="1/m^3: chains per volume", T="K: temperature")
add("neo_hookean_energy", "W = G*(I_1 - 3)/2", "The energy in rubber.", W="J/m^3: energy per volume",
    I_1=": sum of the three squared stretches")
add("neo_hookean_pull", "sigma = G*(stretch**2 - 1/stretch)", "The true stress in rubber that is pulled.")
add("neo_hookean_pull_in_two_directions", "sigma = G*(stretch**2 - 1/stretch**4)",
    "The true stress in a rubber sheet that is stretched the same way in all directions.")
add("neo_hookean_shear", "tau = G*gamma", "The shear stress in rubber, also for a large shear.",
    tau="Pa signed: shear stress")
add("poynting_effect", "sigma = G*gamma**2", "Rubber that is sheared also pulls along the shear.",
    sigma="Pa: difference of the normal stresses")
add("mooney_rivlin_pull", "sigma = 2*(stretch**2 - 1/stretch)*(C_1 + C_2/stretch)",
    "The true stress in rubber, closer to measurements.", C_1="Pa: first constant", C_2="Pa: second constant")
add("ogden_pull", "sigma = 2*G/a*(stretch**a - stretch**(-a/2))", "Ogden's model of rubber with one term.",
    a="0.1 to 20: exponent, 2 for neo-Hookean")
add("gent_pull", "sigma = G*J_m/(J_m + 3 - stretch**2 - 2/stretch)*(stretch**2 - 1/stretch)",
    "Rubber whose molecules can't get longer than an end.", J_m=": largest I_1 - 3, about 100",
    sigma="Pa: true stress", stretch="1 to 100: length divided by the length at the start")
add("balloon_pressure", "Delta_p = 2*G*h/r*(1/stretch - 1/stretch**7)",
    "A round balloon is hardest to blow up at 1.38 times its size.", Delta_p="Pa: pressure inside minus outside",
    h="m: thickness of the skin at the start", r="m: radius at the start",
    stretch="1 to 100: radius divided by the radius at the start")
