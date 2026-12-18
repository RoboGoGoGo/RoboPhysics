# Pneumatic circuits and actuators

Connect finite gas chambers through valves and move a load with the
pressure difference across a piston. The model tracks temperature, mass,
gas energy, piston work and losses. All pressures are **absolute** in Pa.
A reservoir maintains fixed conditions. A chamber has finite air inventory.

## Lift against a spring

This example connects a 400 kPa supply to a cylinder through a 0.35 mm²
effective opening. The exposed side sees atmospheric pressure. A 6 N load
opposes extension.

```python
from robophysics.pneumatic import Chamber, Cylinder, Pneumatic, Reservoir, Valve

lift = Pneumatic(
    [Chamber(50e-6, pressure=180000, temperature=295, conductance=0.3, wall=310)],
    valves=[Valve(Reservoir(400000, 300), 0, 0.35e-6)],
    cylinders=[Cylinder(0, area=4e-4, stroke=0.14, mass=0.5,
                        position=0.035, stiffness=900, damping=20)],
)
for _ in range(600):
    s = lift.step(0.0005, openings=[1.0], loads=[-6])
print(s.q[0] * 1000, s.pressure[0] / 1000, s.temperature[0])
assert abs(lift.balance()) < 1e-9
```

After 0.3 seconds the position is about 69.4 mm, the chamber pressure is
278 kPa and the air is at 324 K. Compare the pressure with the supply
while the piston is still in motion.

## Inputs and measurements

- Number chambers in list order starting at zero. Each valve connects
  two distinct chambers or a chamber and a reservoir. Air can flow both
  ways. Add `check=True` for flow only from `a` to `b`. Positive
  `state.flow` is from `a` to `b`, averaged in kg/s over the last step.
- Specify each chamber's unswept volume in m³. A cylinder adds area ×
  position to side A. For a double-acting cylinder, give a chamber index
  as `b`. Side B then adds area × (stroke − position). A chamber can have
  one moving piston and any number of valves. The prescribed initial
  pressure and temperature apply at the actual starting volume.
- Each `step` takes a duration in seconds, one opening fraction per
  valve, one load in N per piston and one heater power in W per chamber.
  Defaults are open valves, zero load and zero heating. Wall conductance
  is in W/K. Positive load extends the piston. Velocity is in m/s and
  `stops` records the last step's end-stop impulse in N s.
- `step` returns a new state. An invalid update leaves the previous
  state intact. Net air mass across the external ports is `exchanged`
  in kg. Use `energy()` for internal, kinetic and spring energy. The
  residual `balance()` subtracts net enthalpy transfer, heat, applied
  work and exposed-face pressure work, and adds back viscous and end-stop
  losses. The latter two leave the modeled system.

## Physics

The gas is well mixed and calorically perfect, with R = 287.05 J/(kg K)
and γ = 1.4. The finite chamber state uses mass and internal energy.
Pressure is (γ − 1)U/V and temperature is U/(m cᵥ). A flowing mass
carries its upstream stagnation enthalpy cₚT. During a valve substep the
donor cools as U/U₀ = (m/m₀)ᵞ. An internal transfer gives the receiver
exactly what the donor lost. See the [MIT control-volume energy balance](https://web.mit.edu/16.unified/www/SPRING/thermodynamics/notes/node18.html).

The [isentropic nozzle relation](https://www1.grc.nasa.gov/beginners-guide-to-aeronautics/mass-flow-rate-equations/)
limits air speed at the throat to Mach 1. For this gas, flow chokes
when downstream pressure falls below about 52.8% of upstream pressure.
The effective area includes the discharge coefficient. Midpoint mass
flux is capped at pressure equalization between the two endpoints. Each
step applies heat and valves for half a step, moves the pistons, then
applies the valves in reverse order and heat for the remaining half.

During motion, pVᵞ is constant in each sealed chamber. The piston uses
the mean pressure over its swept volume so that gas work and piston
work agree. A scalar displacement solve includes spring and viscous
forces at the midpoint. Steps crossing a stroke limit split at the
impact time. The stop removes kinetic energy and holds only while the
net force points into the stop.

## Independent numerical comparison

From a checkout with the `fast` extra, run `python -m benchmarks.pneumatic`.
The [comparison](../benchmarks/pneumatic.py) solves the same example with
SciPy DOP853 using temperature as a state and a Mach-number expression
for the inlet flux. The pressure ratio crosses the choking threshold.
The table reports maximum absolute differences over 0.3 seconds.

| Step | Position | Pressure | Temperature |
| ---: | ---: | ---: | ---: |
| 4 ms | 0.0240 mm | 44.92 Pa | 0.01919 K |
| 2 ms | 0.0060 mm | 11.22 Pa | 0.00482 K |
| 1 ms | 0.0015 mm | 2.81 Pa | 0.00121 K |
| 0.5 ms | 0.00038 mm | 0.70 Pa | 0.00030 K |

The comparison checks integration of the chosen equations. It provides
no hardware calibration. Refine the timestep for valve switching, multiple
ports, impacts and fast thermal changes. The chamber model omits pipe
waves, moisture, seal friction and leakage unless an extra valve represents
a leak. The piston has equal areas on both faces and rigid inelastic
stops. Arbitrary mechanisms and 3D gas jets are outside this model.
