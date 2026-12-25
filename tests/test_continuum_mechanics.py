"""Checks continuum mechanics: large deformations, rubber, and the balance of forces.

Run: python tests/test_continuum_mechanics.py [names of tests] [--python]
"""

from checks import about, close, method_examples, raises, run

from ashmath import *

eq = physics_equation


def some_deformation():
    return Deformation([["1.2", "0.5", "-0.1"], ["0.2", "0.9", "0.3"], [0, "-0.4", "1.5"]])


def numbers(M):
    return [x for row in M.entries for x in row]


# deformations.py

def test_polar_decomposition():
    """F = R*U with a rotation R and a symmetric U, whose principal values are the stretches."""
    d = some_deformation()
    R, U = d.rotation, d.stretch_tensor
    close(R * U, d.gradient, 45)
    close(R.T * R, Matrix.identity(3), 45)
    close(det(R), 1)
    close(U, U.T, 45)
    close(sorted(eigenvalues(U), reverse=True), d.stretches, 40)
    close(d.stretches[0] * d.stretches[1] * d.stretches[2], d.volume_ratio, 45)
    close(d.volume_ratio, det(d.gradient))
    for stretch, way in zip(d.stretches, d.stretch_directions):
        close([abs(way), d.length_ratio(way)], [1, stretch], 45)


def test_strains():
    d = some_deformation()
    C, B, one = d.right_cauchy_green, d.left_cauchy_green, Matrix.identity(3)
    close(d.green_strain * 2 + one, C, 45)
    close((one - d.almansi_strain * 2) * B, one, 45)
    close(expm(d.log_strain * 2), C, 40)
    close(sum(d.log_strain[k, k] for k in range(3)), ln(d.volume_ratio), 45)
    I1, I2, I3 = d.invariants
    a, b, c = (s * s for s in d.stretches)
    close([I1, I2, I3], [a + b + c, a*b + b*c + c*a, a*b*c], 45)
    # the change of a squared length is 2 v.E.v, before and after
    v = Vector(1, 2, -1)
    after = d.move(v)
    close(after.dot(after) - v.dot(v), 2 * v.dot(d.green_strain * v), 45)
    close(after.dot(after) - v.dot(v), 2 * after.dot(d.almansi_strain * after), 45)
    # a rotation strains nothing, and small strains are all the same
    turned = d.then(Deformation.turning(50, (1, 2, 3)))
    close(turned.green_strain, d.green_strain, 45)
    close(turned.stretches, d.stretches, 40)
    small = Deformation([[1 + Num("1e-10"), "2e-10"], [0, 1 - Num("3e-10")]])
    for strain in (small.green_strain, small.almansi_strain, small.log_strain):
        close(strain[0, 0], "1e-10", 18)
        close(strain[0, 1], "1e-10", 18)


def test_lines_and_areas():
    d = some_deformation()
    a, b = Vector(1, "0.5", 2), Vector(-1, 1, "0.3")
    before, after = cross(a, b), cross(d.move(a), d.move(b))
    close(abs(after) / abs(before), d.area_ratio(before), 45)
    x, y = d.move(a), d.move(b)
    close(cos(d.angle_between(a, b)), x.dot(y) / (abs(x) * abs(y)), 45)
    assert Deformation.shearing("0.5").then(Deformation.shearing("0.5")) == Deformation.shearing(1)
    close(d.then(d.inverse()).gradient, Matrix.identity(3), 45)
    close((Deformation.turning(30) @ d).gradient, Deformation.turning(30).gradient * d.gradient)
    close(Deformation.stretching(2, z=3).stretches, [3, 2, Num(1) / 6])
    for bad in ([[1, 0], [0, -1]], [[1, 0], [0, 0]], [[1, 2, 3]], [1, 2]):
        raises((ValueError, TypeError), Deformation, bad)
    raises(ValueError, Deformation.stretching, -1)


def test_simple_shear():
    """The equations against the tensors."""
    d, g = Deformation.shearing("0.8"), Num("0.8")
    close(eq("largest stretch in simple shear")(gamma=g), d.stretches[0], 45)
    angle = eq("rotation in simple shear")(gamma=g)
    close(d.rotation[0, 1], sin(angle), 45)
    close(eq("green strain of a stretch")(stretch=2), Deformation.stretching(2).green_strain[0, 0])
    close(eq("almansi strain of a stretch")(stretch=2), Deformation.stretching(2).almansi_strain[0, 0])
    close(eq("logarithmic strain")(stretch=2), Deformation.stretching(2).log_strain[0, 0])


def test_deformation_field():
    """A tube that is turned inside like a twisted rod keeps its volume."""
    twist = deformation_field(lambda x, y, z: [x*cos(z/2) - y*sin(z/2), x*sin(z/2) + y*cos(z/2), z])
    close(twist(1, 2, 3).volume_ratio, 1, 45)
    blown = deformation_field(lambda x, y: [2*x, 3*y])(5, 5)
    assert blown.stretches == [3, 2, 1] and blown.volume_ratio == 6
    raises(ValueError, deformation_field, lambda x, y: [x])
    raises(ValueError, deformation_field(lambda x, y: [-x, y]), 1, 1)
    raises(TypeError, deformation_field, 5)


def test_rubber():
    G = Num(1000)
    neo, mooney = HyperelasticMaterial.neo_hookean(G), HyperelasticMaterial.mooney_rivlin(300, 200)
    for s in (Num("0.4"), Num("1.7"), Num(3)):
        close(neo.pull(s).value, eq("neo hookean pull")(G=G, stretch=s).value, 40)
        close(neo.pull_both_ways(s).value, eq("neo hookean pull in two directions")(G=G, stretch=s).value, 40)
        close(neo.pull(s, nominal=True).value, eq("rubber elasticity")(G=G, stretch=s).value, 40)
        close(mooney.pull(s).value, eq("mooney rivlin pull")(C_1=300, C_2=200, stretch=s).value, 40)
        if s > 1:
            close(HyperelasticMaterial.gent(G, 50).pull(s).value, eq("gent pull")(G=G, J_m=50, stretch=s).value, 40)
            close(neo.balloon_pressure(s, 1, "0.01").value, eq("balloon pressure")(G=G, h="0.01", r=1, stretch=s).value, 40)
    stress = neo.stress(Deformation.shearing(2))
    close([stress.matrix[0, 1], stress.matrix[0, 0] - stress.matrix[1, 1]], [2 * G, 4 * G])
    close(neo.stress(Deformation.shearing(2), pressure=500).pressure.value, 500)
    close(mooney.shear_modulus.value, 1000)
    close(HyperelasticMaterial.yeoh(500, 3, 1).shear_modulus.value, 1000)
    raises(ValueError, neo.stress, [[2, 0], [0, 1]])
    raises(ValueError, HyperelasticMaterial.gent(G, 2).pull, 3)
    raises(TypeError, HyperelasticMaterial, lambda I1: I1)


def test_stress_is_the_slope_of_the_energy():
    """The work of the nominal stress is what the energy grows by, for every model."""
    h = Num(10) ** -15
    for material in (HyperelasticMaterial.neo_hookean(1000), HyperelasticMaterial.mooney_rivlin(300, 200),
                     HyperelasticMaterial.yeoh(500, -20, 3), HyperelasticMaterial.gent(1000, 30),
                     HyperelasticMaterial(lambda I1, I2: 100*(I1 - 3)*(I2 - 3) + 5*ln(I2/3))):
        for way, count in ((lambda s: Deformation.stretching(s), 1), (lambda s: Deformation.stretching(s, s), 2)):
            s = Num("1.6")
            slope = (material.energy_density(way(s + h)) - material.energy_density(way(s - h))) / (2 * h)
            pull = material.pull if count == 1 else material.pull_both_ways
            close(slope.value / count, pull(s, nominal=True).value, 25)
        # and in simple shear
        slope = (material.energy_density(Deformation.shearing(1 + h))
                 - material.energy_density(Deformation.shearing(1 - h))) / (2 * h)
        close(slope.value, material.stress(Deformation.shearing(1)).matrix[0, 1], 25)


def test_small_deformations_are_elastic():
    """Rubber that is pulled a little is an elastic material with nu = 1/2, so E = 3 G."""
    pull = HyperelasticMaterial.mooney_rivlin(300, 200).pull(1 + Num("1e-12"))
    close(pull.value / Num("1e-12"), 3000, 10)


def test_equilibrium():
    def zero(residual, *place):
        for part in residual:
            close(part(*place), 0, 40)
    # a hole in a sheet that is pulled along x (Kirsch), in the coordinates x and y
    def kirsch(x, y):
        s = x*x + y*y
        c2, s2 = (x*x - y*y)/s, 2*x*y/s
        rr = (1 - 1/s)/2 + (1 - 4/s + 3/s**2)*c2/2
        tt = (1 + 1/s)/2 - (1 + 3/s**2)*c2/2
        rt = -(1 + 2/s - 3/s**2)*s2/2
        cc, ss, cs = x*x/s, y*y/s, x*y/s
        xy = (rr - tt)*cs + rt*(cc - ss)
        return [[rr*cc + tt*ss - 2*rt*cs, xy], [xy, rr*ss + tt*cc + 2*rt*cs]]
    zero(equilibrium_residual(kirsch), "1.3", "0.8")
    close(kirsch(Num(0), Num(1))[0][0], 3)                 # 3 times the pull beside the hole
    # water at rest
    zero(equilibrium_residual(lambda x, y, z: [[9*z, 0, 0], [0, 9*z, 0], [0, 0, 9*z]], [0, 0, -9]), 1, 2, 3)
    raises(ValueError, equilibrium_residual, lambda x, y: [[x, 1], [2, y]])
    raises(ValueError, equilibrium_residual, lambda x, y: [[x, 1]])
    raises(ValueError, equilibrium_residual, lambda x, y: [[x, 1], [1, y]], [1])
    raises(TypeError, equilibrium_residual, 5)


def test_strain_rate():
    """The stress of a fluid from its rate of strain gives the Navier-Stokes equations."""
    u = lambda x, y: [x*y**2, -y**3/3]
    rate = strain_rate_field(u)
    close(rate(2, 3), Matrix([[9, 6], [6, -9]]))
    eta = 7
    stress = lambda x, y: [[2*eta*y**2, 2*eta*x*y], [2*eta*x*y, -2*eta*y**2]]
    push = equilibrium_residual(stress)
    left = navier_stokes_residual(u, 0, density=0, viscosity=eta)
    close([f(2, 3) for f in push], [-f(2, 3) for f in left[:2]])
    close(strain_rate_field(lambda x, y, t: [t*x, -t*y])(1, 1, 5), Matrix([[5, 0], [0, -5]]))


def test_equations():
    about(eq("rubber shear modulus")(n="1e26 1/m^3", T="300 K").to("MPa"), "0.4142 MPa")
    about(eq("density after a deformation")(rho_0=1000, J=2), "500 kg/m^3")
    top = [eq("balloon pressure")(G=1, h=1, r=1, stretch=s) for s in ("1.37", "1.3831", "1.40")]
    assert top[0] < top[1] > top[2]                         # 7**(1/6)
    about(eq("ogden pull")(G=1000, a=2, stretch=2), "3500 Pa")


def test_examples_of_methods():
    method_examples(Deformation, HyperelasticMaterial)


if __name__ == "__main__":
    run(globals())
