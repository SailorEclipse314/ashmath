Thermodynamics and statistical mechanics
========================================

.. currentmodule:: ashmath

One formula, such as the free energy of a gas, holds everything about its pressure, heat and entropy. ashmath works that out,
finds states, and adds up the heat and work of an engine. From the other side, it starts with the energy levels of single
particles.

For single equations with units, `physics_equations` has the topics heat, gases, thermodynamics, potentials, real gases, phase
changes, engines, reactions, statistical mechanics, quantum gases and solids. See :doc:`Physics <physics>` for how to use them:

>>> f"{physics_equation('clausius clapeyron')(p_1='1 atm', T_1='100 degC', T_2='90 degC', L='40.65 kJ/mol').to('atm'):.3}"
'0.697 atm'

Potentials
----------

A `ThermodynamicPotential` is a function of its own variables. Their names say which one it is:

.. list-table::
   :header-rows: 1

   * - Variables
     - Potential
   * - ``S, V``
     - the internal energy U
   * - ``S, p``
     - the enthalpy H = U + pV
   * - ``T, V``
     - the (Helmholtz) free energy F = U - TS
   * - ``T, p``
     - the Gibbs energy G = U - TS + pV
   * - ``U, V``
     - the entropy S

All the rest follows, as formulas:

>>> gas = ThermodynamicPotential(lambda T, V: -T*(ln(V) + 1.5*ln(T) - 1.5))
>>> gas.p, gas.U
(lambda T, V: T/V, lambda T, V: 1.5*T)
>>> gas.C_p, gas.heat_capacity_ratio
(lambda T, V: 2.5, lambda T, V: Num(5)/3)

``.T``, ``.p``, ``.V``, ``.S``, ``.U``, ``.H``, ``.F`` and ``.G`` are there for each potential, and also ``.C_V``, ``.expansion``,
``.compressibility``, ``.adiabatic_compressibility`` and ``.joule_thomson``. With the amount n as a third variable there is the
chemical potential ``.mu`` too. ``.to`` goes to another potential, which is a Legendre transform:

>>> gas.to("H")
<H(S, p) = 2.5*exp(0.4*(S + ln(p)))>

``.derivative`` gives any other derivative, and says what stays the same. Here is one of Maxwell's relations for a van der Waals gas,
and how its energy depends on the volume:

>>> real = van_der_waals_gas(a=3, b=1, R=1)
>>> real.derivative("S", "V", constant="T"), real.derivative("p", "T", constant="V")
(lambda T, V: 1/(V - 1), lambda T, V: 1/(V - 1))
>>> real.derivative("U", "V", constant="T")
lambda T, V: 3/V**2

If you only know the pressure, start with
:py:meth:`ThermodynamicPotential.from_equation_of_state <ashmath.ThermodynamicPotential.from_equation_of_state>`.

States
------

`ideal_gas` and `van_der_waals_gas` are ready-made, in SI units. Give any two values to get all others. If you give units, the
answer has them too:

>>> air = ideal_gas("1 mol", C_V="20.8 J/(mol K)")
>>> before = air.state(T="20 degC", p="1 bar")
>>> f"{before.V.to('L'):.4}"
'24.37 L'

Squeezed quickly to a tenth of its volume, so that no heat gets out and the entropy stays the same:

>>> after = air.state(S=before.S, V=before.V/10)
>>> f"{after.T.to('degC'):.4}, {after.p.to('bar'):.4}"
'462.8 degC, 25.1 bar'

Liquid and gas
--------------

Below its critical point, a van der Waals gas can be a liquid too. Both are in balance where they have the same pressure and the same
Gibbs energy:

>>> water = van_der_waals_gas("0.5537 Pa m^6/mol^2", "30.49 cm^3/mol", C_V="28 J/(mol K)")
>>> f"{water.critical_point().T:.4}"
'647.2'
>>> liquid, vapor = water.coexistence("500 K")
>>> f"{liquid.p.to('bar'):.4}, {(vapor.H - liquid.H).to('kJ'):.4}"
'71.84 bar, 13.74 kJ'

The last number is the heat that boils a mole. Real water needs about 33 kJ at 500 K and has 26 bar, so this equation shows what happens, but
isn't exact.

Engines
-------

A `ThermodynamicCycle` goes from state to state. For each step, say what stays the same and one value at its end. Only a letter goes back
to the start. This is a Carnot engine between 500 K and 300 K:

>>> gas = ideal_gas("1 mol")
>>> hot = {"T": "500 K", "V": "1 L"}
>>> carnot = ThermodynamicCycle(gas, hot, ("T", {"V": "2 L"}), ("S", {"T": "300 K"}),
...                             ("T", {"S": gas.state(**hot).S}), "S")
>>> f"{carnot.efficiency:.4}, {carnot.total_work:.4}"
'0.4, 1153 J'
>>> [f"{q:.4}" for q in carnot.heat]
['2882 J', '0 J', '-1729 J', '0 J']

A cycle that runs the other way is a refrigerator, and has ``.performance`` instead. ``carnot.diagram().show()`` draws the pressure over the
volume, and ``carnot.diagram("S", "T")`` the temperature over the entropy.

Energy levels
-------------

In statistical mechanics, a state with the energy E has a chance that goes with exp(-E/(k\ :sub:`B`\ T)). `EnergyLevels` adds up all states:

>>> pair = EnergyLevels(["0 meV", "10 meV"])
>>> [f"{p:.3}" for p in pair.probabilities("100 K")]
['0.761', '0.239']
>>> f"{pair.energy('100 K'):.4}"
'2.386 meV'

There are also ``.partition_function``, ``.free_energy``, ``.entropy``, ``.heat_capacity`` and ``.energy_spread``. The levels can go on
without an end, as those of an oscillator, a rotor or a particle in a box. A molecule of nitrogen that turns and swings:

>>> nitrogen = EnergyLevels.rotor("0.2477 meV") + EnergyLevels.oscillator("289 meV")
>>> f"{nitrogen.heat_capacity('300 K') / Quantity(boltzmann_constant):.4}"
'1.002'

Turning gives it one k\ :sub:`B`, and swinging nearly nothing, because 300 K is too cold for it.

Without units, k\ :sub:`B` is 1, and lists of levels also give formulas:

>>> EnergyLevels([0, 1]).formula("energy")
lambda T: 1/(exp(1/T) + 1)

Bosons and fermions
-------------------

``.particles`` puts several into the same levels. Only one fermion fits in each state, so they need more energy:

>>> trap = EnergyLevels.oscillator(1)
>>> [f"{trap.particles(4, kind).energy(0.5):.4}" for kind in ("bosons", "distinguishable", "fermions")]
['2.203', '2.626', '8.203']

If particles can come and go, ``.occupations`` gives the average number in each level for a chemical potential, and
``.chemical_potential`` finds the one for some number of particles.

A `QuantumGas` moves freely. Here are the electrons of copper, and atoms of rubidium that condense:

>>> copper = QuantumGas("fermions", electron_mass, "8.49e28 1/m^3")
>>> f"{copper.fermi_energy.to('eV'):.4}, {copper.pressure('300 K').to('GPa'):.4}"
'7.044 eV, 38.33 GPa'
>>> atoms = QuantumGas("bosons", "86.909 u", "1e20 1/m^3")
>>> f"{atoms.critical_temperature.to('nK'):.4}, {atoms.condensate_fraction('200 nK'):.3}"
'398.3 nK, 0.644'

`fermi_dirac_integral`, `bose_einstein_integral` and `debye_function` are the integrals behind such gases and solids, and
`debye_heat_capacity` is the heat capacity of a solid at any temperature.

Magnets
-------

In the `IsingModel`, spins point up or down, and neighbors like to point the same way. Up to 22 spins work exactly:

>>> small = IsingModel(4, 4)
>>> f"{small.levels().energy(2)/16:.5}, {small.magnetization(2):.4}"
'-1.7554, 0.9189'

Larger ones run by chance. Up to a few thousand spins are quick:

>>> set_seed(1)
>>> large = IsingModel(24, 24).simulate(2, sweeps=300)
>>> abs(large.energy - onsager_energy(2)) < 0.05
True

`onsager_energy` is exact for an endless square lattice, which becomes a magnet by itself below this temperature:

>>> f"{physics_equation('ising critical temperature')(J='1 meV'):.4}"
'26.33 K'

What to watch out for
---------------------

- ``W`` and ``.work`` are the work that the gas does. Some books use the other sign.
- The steps of a `ThermodynamicCycle` are slow and without friction. Real engines are worse.
- The entropy of `ideal_gas` and `van_der_waals_gas` is only right up to a constant, and so F and G are too, up to that constant times T.
  Heat, work and balances don't depend on it.
- ``.state`` searches with numbers. If it finds none, or not the one you want, give ``near`` a state close to it.
- ``.to`` only finds formulas when it can solve for the new variables, which works for an ideal gas, but not for G of a van der Waals gas.
