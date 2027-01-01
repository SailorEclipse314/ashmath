"""Checks magnetohydrodynamics: exact solutions against the equations, and plasmas against the balance of
their forces, the current around them and what is known of tokamaks.

Run: python tests/test_mhd.py [names of tests] [--python]
"""

import math

from checks import about, close, method_examples, raises, run

from ashmath import *

eq = physics_equation
mu = vacuum_permeability.value


def test_waves():
    f = MagnetizedFluid("2e-7 kg/m^3", "3 kPa", "80 mT")
    given = {"c_s": f.sound_speed, "v_A": f.alfven_speed}
    for turn in (0, 10, 45, 80):
        for v in (f.fast_speed(turn), f.slow_speed(turn)):
            v = v.value
            close(v**4 + f.sound_speed.value**2*f.alfven_speed.value**2*cos(turn*pi()/180)**2,
                  v**2*(f.sound_speed.value**2 + f.alfven_speed.value**2), 40)
        assert f.slow_speed(turn) <= f.alfven_wave_speed(turn) <= f.fast_speed(turn)
        close(eq("alfven wave")(v_A=f.alfven_speed, theta=turn).value, f.alfven_wave_speed(turn).value, 40)
    about(f.fast_speed(90), eq("fast wave across a field")(**given), 40)
    close(f.slow_speed(90).value, 0)
    assert {f.fast_speed(0), f.slow_speed(0)} == {f.alfven_speed, f.sound_speed}
    close(eq("plasma beta")(p="3 kPa", B="80 mT"), f.beta, 40)
    about(f.total_pressure, eq("total pressure in a field")(p="3 kPa", B="80 mT"), 40)
    raises(ValueError, MagnetizedFluid, 1, 1, 0)
    raises(ValueError, MagnetizedFluid, 1, 1, 1, 1)


def test_shock_across_a_field():
    shock = eq("shock across a field")
    strong = shock(gamma=Num(5)/3, beta=1, M=1000)
    about(strong, 4, 5)                                       # as without a field
    # mass, momentum and energy on both sides
    g, beta, M = Num(5)/3, Num("0.7"), Num(5)
    X = shock(gamma=g, beta=beta, M=M)
    p, rho, v = Num(1), g, M                                    # so that the speed of sound is 1
    B2 = 2*p/beta                                               # B**2/mu_0
    v2, rho2, B22 = v/X, rho*X, B2*X*X
    p2 = p + rho*v*v + B2/2 - rho2*v2*v2 - B22/2
    flow = g/(g - 1)
    close(rho*v*(v*v/2) + flow*p*v + B2*v, rho2*v2*(v2*v2/2) + flow*p2*v2 + B22*v2, 35)


def test_residual():
    spots = [(1, 2, 3, "0.4"), ("0.3", "-0.7", "1.1", 2)]

    def nothing(left, digits=40):
        for name, parts in left.items():
            for f in parts if isinstance(parts, list) else [parts]:
                for x in spots:
                    assert abs(f(*x)) < Num(10)**-digits, (name, x, f(*x))
    # an Alfven wave with friction and resistance that are the same: it fades
    k, D, rho, m = Num(2), Num("0.1"), Num(3), Num("0.5")
    v = 1/sqrt(rho*m)

    def b(z, t):
        size = exp(-D*k*k*t)
        return cos(k*(z - v*t))*size, sin(k*(z - v*t))*size
    def speed(x, y, z, t):
        return [-b(z, t)[0]*v, -b(z, t)[1]*v, 0]
    def field(x, y, z, t):
        return [*b(z, t), 1]
    push = lambda x, y, z, t: 0*z - exp(-2*D*k*k*t)/(2*m)       # so that p + B**2/(2*mu_0) stays the same
    nothing(mhd_residual(speed, field, push, density=rho, viscosity=D*rho, resistivity=D*m, mu_0=m))
    # the pinch that is held by its own current: J x B = gradient(p)
    nothing(mhd_residual(0, lambda x, y, z: [-y, x, 5], lambda x, y, z: -(x*x + y*y)))
    # a field without a push, curl(B) = B
    nothing(mhd_residual(0, lambda x, y, z: [sin(z) + cos(y), sin(x) + cos(z), sin(y) + cos(x)], 3))
    # and wrong ones
    assert abs(mhd_residual(0, lambda x, y, z: [-y, x, 5], 0)["momentum"][0](1, 2, 3, 0)) > 1
    assert mhd_residual(0, lambda x, y, z: [x, 0, 0], 0)["field out"](1, 2, 3, 0) == 1
    with_time = mhd_residual(0, lambda x, y, z, t: [0, 0, t], 0)
    assert with_time["field"][2](1, 2, 3, 4) == 1
    close(mhd_residual(0, lambda x, y, z: [0, 0, 1], lambda x, y, z: -9*z, force=[0, 0, -9])
          ["momentum"][2](1, 2, 3, 0), 0)
    raises(TypeError, lambda: mhd_residual(lambda x, y, z: x, lambda x, y, z: [1, 0, 0], 0)["field"][0](1, 2, 3, 0))


def test_hartmann_flow():
    a, B, eta, sigma, G = (Num(x) for x in ("0.02", "0.3", "1.5e-3", "1e6", "50"))
    flow = HartmannFlow(a, B, eta, sigma, G)
    close(flow.number, eq("hartmann number")(B=B, L=a, sigma=sigma, eta=eta))
    Ha = flow.number
    top = G*a**2/(eta*Ha*tanh(Ha))
    def along(y):
        return top*(1 - cosh(Ha*y/a)/cosh(Ha))
    def bent(y):
        return mu*G*a/B*(sinh(Ha*y/a)/sinh(Ha) - y/a)
    for y in ("0", "0.013", "-0.0199"):
        close(flow.speed(y).value, along(Num(y)), 40)
        close(flow.induced_field(y).value, bent(Num(y)), 40)
    # these are what the equations of motion say
    left = mhd_residual(lambda x, y, z: [along(y), 0, 0], lambda x, y, z: [bent(y), B, 0],
                        lambda x, y, z: -G*x - bent(y)**2/(2*mu), density=13000, viscosity=eta,
                        resistivity=1/sigma, mu_0=mu)
    for f in left["momentum"] + left["field"]:
        assert abs(f(1, "0.013", 2, 0)) < 1e-30
    close(flow.speed(a).value, 0)
    close(flow.mean_speed.value, integral(-a, a, along, precision=30)/(2*a), 30)
    weak = HartmannFlow(a, "1e-12 T", eta, sigma, G)            # nearly no field is like none
    close(weak.speed("0.01").value, HartmannFlow(a, 0, eta, sigma, G).speed("0.01").value, 15)
    close(weak.mean_speed.value, HartmannFlow(a, 0, eta, sigma, G).mean_speed.value, 15)
    raises(ValueError, flow.speed, "3 cm")


def test_screw_pinch():
    for n in (0, 1, 3):
        pinch = ScrewPinch("0.2 m", "1e5 A", "1 T", length="6 m", peaking=n)
        for r in ("0.05", "0.13", "0.19"):
            r = Num(r)
            slope = derivative(lambda x: pinch.pressure(x).value)(r)
            close(slope, -(pinch.current_density(r)*pinch.field_around(r)).value, 20)
            inside = integral(0, r, lambda x: 2*pi()*x*pinch.current_density(x).value, precision=30)
            close(pinch.field_around(r).value*2*pi()*r, mu*inside, 25)
        # Bennett's relation, for any shape
        close(integral(0, "0.2", lambda x: 2*pi()*x*pinch.pressure(x).value, precision=30), mu*Num(10)**10/(8*pi()), 25)
        close(pinch.safety_factor("1e-20 m"), pinch.safety_factor(0), 20)
        close(pinch.safety_factor("0.2 m")/pinch.safety_factor(0), n + 1, 40)
        close(pinch.field_around("0.4 m").value, pinch.field_around("0.2 m").value/2, 40)
        assert pinch.pressure("0.3 m").value == 0 == pinch.current_density("0.3 m").value
    limit = eq("kruskal shafranov limit")(a="0.2 m", B="1 T", R=Num(6)/(2*pi()))
    close(ScrewPinch("0.2 m", limit, "1 T", length="6 m").safety_factor("0.2 m"), 1, 40)
    raises(ValueError, ScrewPinch(1, 1).safety_factor, 1)
    raises(ValueError, ScrewPinch, 1, 1, peaking="0.5")


SHAPES = ((dict(major_radius="6.2 m", minor_radius="2 m", field="5.3 T", current="15 MA", elongation="1.7",
                triangularity="0.33"), 0), (dict(major_radius="6.2 m", minor_radius="2 m", field="5.3 T",
                current="15 MA", elongation="1.7", triangularity="0.33"), "-0.155"),
          (dict(major_radius="0.87 m", minor_radius="0.67 m", field="1 T", current="1 MA", elongation=2,
                triangularity="0.35"), 0),                                                       # NSTX
          (dict(major_radius=3, minor_radius=1, field=3, current="1 MA"), 1),
          (dict(major_radius=3, minor_radius=1, field=3, current="1 MA", triangularity="-0.3"), "0.5"))


def test_tokamak_shape_and_forces():
    for shape, A in SHAPES:
        ring = TokamakEquilibrium(**shape, A=A)
        R, a = ring._R, ring._a
        top = (R - ring.triangularity*a, ring.elongation*a)
        size = ring.flux(ring.axis[0], 0).value
        assert size > 0 and ring.axis[0].value > R
        for place in ((R + a, 0), (R - a, 0), top):
            assert abs(ring.flux(*place).value) < size*Num("1e-30")
        assert abs(ring.field(top[0], top[1]*(1 - Num("1e-35"))).value[2]) < Num("1e-25")    # flat at the top
        # the equation itself, with the slopes that .pressure and .field have
        def flux(r, z):
            return ring.flux(r, z).value
        lift = -(1 - ring.A)*ring._size/(mu*R**4)
        turn = -ring.A*ring._size/R**2
        left = grad_shafranov_residual(flux, lift, turn, mu_0=mu)
        for spot in ((R, a/3), (R + a/2, -a/4)):
            assert abs(left(*spot)) < size*Num("1e-15")
            # J x B = gradient(p), from the numbers of .field and .pressure alone
            def B(x, y, z):
                r = sqrt(x*x + y*y)
                out, around, up = ring.field(r, z).value
                return [(out*x - around*y)/r, (out*y + around*x)/r, up]
            forces = mhd_residual(0, B, lambda x, y, z: ring.pressure(sqrt(x*x + y*y), z).value, mu_0=mu)
            x = (spot[0]*Num("0.6"), spot[0]*Num("0.8"), spot[1], 0)
            strong = abs(ring.field(*spot).value)**2/mu/a
            assert all(abs(f(*x)) < strong*Num("1e-12") for f in forces["momentum"] + [forces["field out"]])
        # the current: the field once around, by the trapezoid rule
        edge = ring.surface(1, 400)
        total = 0
        for (r1, z1), (r2, z2) in zip(edge, edge[1:]):
            r, z = (r1 + r2)/2, (z1 + z2)/2
            r, z = float(ring.axis[0].value) + (r - float(ring.axis[0].value))*0.99999, z*0.99999
            try:
                out, _, up = ring.field(r, z).value
            except ValueError:                               # the edge can be hollow at a sharp shape
                continue
            total += float(out)*(r2 - r1) + float(up)*(z2 - z1)
        assert abs(abs(total)/float(mu*ring._I) - 1) < 2e-3, (total/float(mu*ring._I), A)


def test_tokamak_field_lines():
    """The safety factor, by following a field line, and in a thin ring, where it is that of a pinch."""
    ring = TokamakEquilibrium(**SHAPES[0][0])
    for part in (0.3, 0.95):
        r, z = ring.surface(part, 8)[0]
        a = ring._rough
        def step(y):
            x, h = y[0]/6.2, y[1]/6.2
            from ashmath.physics.mhd import _at
            s = float(ring._size)/6.2
            out, up = -s*_at(a[2], x, h, math.log)/y[0], s*_at(a[1], x, h, math.log)/y[0]
            around = 6.2*5.3/y[0]
            return [out/around*y[0], up/around*y[0]]            # per angle around the axis
        y, angle, h, turned = [r, z], 0.0, 0.002, 0.0
        mid = float(ring.axis[0].value)
        old = 0.0
        while abs(turned) < 2*math.pi:
            k1 = step(y)
            k2 = step([y[i] + h/2*k1[i] for i in (0, 1)])
            k3 = step([y[i] + h/2*k2[i] for i in (0, 1)])
            k4 = step([y[i] + h*k3[i] for i in (0, 1)])
            y = [y[i] + h/6*(k1[i] + 2*k2[i] + 2*k3[i] + k4[i]) for i in (0, 1)]
            now = math.atan2(y[1], y[0] - mid)
            change = (now - old + math.pi) % (2*math.pi) - math.pi
            last, turned, old, angle = turned, turned + change, now, angle + h
        angle -= h*(abs(turned) - 2*math.pi)/abs(turned - last)
        about(ring.safety_factor(part), angle/(2*math.pi), 5)
    about(ring.safety_factor("1e-6"), ring.safety_factor(0), 5)
    thin = TokamakEquilibrium(100, 1, 3, "1 MA", A=1)
    straight = ScrewPinch(1, "1 MA", 3, length=200*pi())
    about(thin.safety_factor(1), straight.safety_factor(1), 3)
    about(thin.volume.value, 2*pi()**2*100, 4)
    # beta of a thin ring that its current holds alone (A = 0): the average pressure is mu_0*I**2/(8*pi**2*a**2)
    wide = TokamakEquilibrium(1000, 1, 3, "1 MA", A=0)
    want = 2*mu*mu*Num(10)**12/(8*pi()**2)/9
    assert abs(wide.beta/want - 1) < 0.02, wide.beta/want


def test_tokamak_digits():
    """All the digits of the integrals are right: they stay the same with many more of them."""
    old = Num.precision
    for args in ((SHAPES[0][0],), (dict(major_radius=1000, minor_radius=1, field=3, current="1 MA"),)):
        found = []
        try:
            for Num.precision in (25, 40):
                ring = TokamakEquilibrium(**args[0])
                found.append([ring.volume.value, ring.beta, ring.safety_factor(0), ring.safety_factor("1e-6"), ring.safety_factor(1)])
        finally:
            Num.precision = old
        for less, more in zip(*found):
            assert abs(less/more - 1) < Num("5e-25"), (less, more)
    # a ring that was made before the digits went up
    ring = TokamakEquilibrium(3, 1, 3, 1e6)
    try:
        Num.precision = old + 10
        assert ring.volume.value == TokamakEquilibrium(3, 1, 3, 1e6).volume.value
    finally:
        Num.precision = old


def test_tokamak_errors():
    raises(ValueError, TokamakEquilibrium, 1, 2, 3, 1e6)
    raises(ValueError, TokamakEquilibrium, 3, 1, 3, 1e6, triangularity=1)
    raises(ValueError, TokamakEquilibrium, 3, 1, 3, 1e6, A=2)
    ring = TokamakEquilibrium(3, 1, 3, 1e6)
    raises(ValueError, ring.field, 5, 0)
    raises(ValueError, ring.safety_factor, 2)
    raises(ValueError, ring.surface, 0)
    assert ring.pressure(5, 0).value == 0


def test_parker_wind():
    wind = ParkerWind("1.2e6 K", solar_mass)
    rc, c = wind.critical_radius.value, wind.sound_speed.value
    old = 0
    for part in ("0.1", "0.5", "0.999", "1", "1.001", "3", "50"):
        part = Num(part)
        v = wind.speed(part*rc).value/c
        assert v > old
        old = v
        close(v**2 - 2*ln(v), 4*ln(part) + 4/part - 3, 30)
    raises(ValueError, wind.speed, 0)
    raises(ValueError, wind.speed, 1)
    about(eq("parker spiral")(omega=2*pi()/Quantity("25 d").to("s"), r=1e11, polar=90, v=wind.speed(1e11)),
          wind.spiral_angle(1e11, "25 d"), 30)


def test_equations():
    about(eq("bennett pinch")(N="1e21 1/m", T="1e7 K", T_i="1e7 K"), "2.35 MA", 4)
    # the Earth, where the magnetopause is at about 10 radii: without the current in it, a little less
    r = eq("magnetopause")(B="31 uT", rho="8.4e-21 kg/m^3", v="400 km/s", R_E="6371 km")
    assert 7 < r.to("km").value/6371 < 10.5
    close(eq("lundquist number")(v_A=1000, L=1, D_m="0.001"), 10**6)
    close(eq("sweet parker reconnection")(v_A=1000, S=10**6).value, 1)


def test_examples_of_methods():
    method_examples(MagnetizedFluid, HartmannFlow, ScrewPinch, TokamakEquilibrium, ParkerWind)


if __name__ == "__main__":
    run(globals())
