# Heat conduction and bending

Use [Slab](../robophysics/conduction.py) to follow heat through successive
material layers in one dimension. Use [ThermalMass](functional.md) for a
component that can be described by a single temperature. Both run on CPU.

```python
from robophysics.conduction import Layer, Slab

# Two 10 mm layers touch across a 1 cm² patch.
stack = Slab(
    [Layer(0.01, 24, 4, 2e6, 330), Layer(0.01, 24, 1, 1e6, 295)],
    area=1e-4, resistance=2e-4,
)
initial = stack.temperature.copy()
for _ in range(50):
    flow = stack.step(0.01)
print(flow[stack.ends[0]])  # About 2.07 W into the cooler layer
assert abs(stack.capacity @ (stack.temperature - initial)) < 1e-9
```

Each `Layer` takes its thickness in m, cell count, thermal conductivity
in W/(m K), volumetric heat capacity in J/(m³ K) and initial temperature
in K. Cells are uniform within each layer. `x` and `edges` locate their
centers and faces. The array `capacity` holds each cell's heat capacity in
J/K. A positive face power in W moves heat toward increasing x.

Between cell centers, the conductance in W/K is

```text
G = area / (dx_left / (2 k_left) + resistance + dx_right / (2 k_right))
```

Use one contact resistance per layer interface in m² K/W or a single value
for all interfaces. This allows a temperature jump. Cell centers within
the same layer communicate through material resistance alone.

`step(dt, power=..., loss=..., ambient=...)` solves the cell balances
by backward Euler in linear time. Scalars apply to **each** cell, so
distribute a fixed total input across cells before advancing. The faces
are insulated unless `left` or `right` specifies a temperature in K.
For each cell, with all outgoing powers evaluated at the new temperature,

```text
C (T_new − T_old) / dt = flow_in − flow_out + power + loss (ambient − T_new)
```

Here `loss` is in W/K. For a cooled rod, use the exposed perimeter times
the cell length times the surface heat transfer coefficient in W/(m² K).
An implicit step damps rapid changes. Refine space and time separately
when comparing short contacts or peak temperatures.

## From temperature to motion

```python
from robophysics.conduction import Layer, Slab, strip_section

skin = Layer(0.0005, 3, 1.0, 1e6, 333.15)
strip = Slab([skin, skin], area=0.03 * 0.008)
section = strip_section(strip, young=2e9, expansion=[100e-6, 0])
print(section.curvature)  # 6 per metre
print(section.cantilever(0.03, length=0.03, width=0.008))  # 2.7 mm
```

Here x in the heat model runs through the strip thickness. The first
layer expands more, so the strip bends toward the last layer. The
[bonded strip equilibrium](https://online.kitp.ucsb.edu/online/sheets16/matsumoto/pdf/Matsumoto_Sheets16_KITP.pdf#page=29)
sets the total axial force and bending moment of a free section to zero.
With z measured from the elastic neutral axis, the stress in each cell
is E times the difference between the section strain and thermal strain.

```text
stress(z) = E (strain − z curvature − alpha (T − T_reference))
```

The solver integrates through each cell with constant temperature.
For equal thicknesses and moduli, a common temperature change ΔT gives
curvature 1.5 (alpha_first − alpha_last) ΔT / total_thickness.
`cantilever` adds the elastic response to a transverse force at the tip.
Its position argument is distance along the span. Use small deflections,
a slender beam, perfect bonding and a temperature profile uniform along
the length. The mechanics are quasi-static and do not return work to the
thermal model.

[Tests](../tests/test_conduction.py) check each cell against a dense
matrix solve, a steady two-layer resistance, decay of an insulated
cosine temperature profile, and quadrature of stress and moment for
unequal layers. The input properties above are illustrative.
