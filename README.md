# Supersonic nozzle design with the method of characteristics

[![tests](https://github.com/Gio137/Supersonic-nozzle-design-with-the-method-of-characteristics/actions/workflows/tests.yml/badge.svg)](https://github.com/Gio137/Supersonic-nozzle-design-with-the-method-of-characteristics/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

A Python implementation of the **method of characteristics** to design the
divergent part of a **De Laval nozzle**. It produces a shock-free
**minimum-length nozzle** (2D planar, sharp-edged throat) that delivers
uniform, parallel flow at a chosen exit Mach number.

![Step-by-step construction of the characteristic net](docs/images/construction.gif)

## Features

- **Complete MOC solver**: corner expansion fan, axis, interior and
  wave-cancelling wall points, marched in the order of Anderson's Table 11.1.
- **Two independent wall constructions**: mass conservation (design) and
  geometric (check). Their gap measures the discretisation error.
- **Clustered fan spacing** near M = 1: 10–50 times smaller error than equal
  steps at the same number of characteristics.
- **Validated**: reproduces Anderson's Table 11.1 exactly and converges to the
  isentropic area ratio. 12 automated tests run on every push.
- **Physical results** from the reservoir conditions: pressure, temperature,
  density and Mach number fields, wall and centreline distributions compared
  with quasi-1D theory, mass flow, CAD-ready wall contour (CSV).
- **Step-by-step mode** to learn the method: every unit process printed as it
  is applied, a numbered characteristic net and the animation above.

## Quick start

```bash
git clone https://github.com/Gio137/Supersonic-nozzle-design-with-the-method-of-characteristics.git
cd Supersonic-nozzle-design-with-the-method-of-characteristics
pip install -e .
python examples/run_nozzle_design.py            # Me = 2.4, N = 30
python examples/run_nozzle_design.py --Me 3.0 --N 60 --no-show
```

Tables are printed in the terminal; figures, CSV files and the animation are
saved in `results/`. From Python:

```python
import moc_nozzle as moc
from moc_nozzle import plots

d = moc.design_nozzle(Me=2.4, N=30, h=0.01)          # h = throat half-height [m]
moc.print_summary(d, moc.Reservoir(p0=1e6, T0=300))
plots.plot_fields(d, moc.Reservoir(p0=1e6, T0=300))
```

The notebook [`notebooks/step_by_step.ipynb`](notebooks/step_by_step.ipynb)
walks through the design one step at a time.

## The method in short

In steady 2D supersonic flow, information travels along two families of Mach
lines. Along each of them a combination of flow angle $\theta$ and
Prandtl–Meyer angle $\nu$ is constant:

$$
\theta + \nu = K^- \;\; \text{along } C^-, \qquad \theta - \nu = K^+ \;\; \text{along } C^+
$$

1. The flow expands through a centred fan at the sharp throat corner. The wall
   leaves the corner at $\theta_{w,\max} = \nu(M_e)/2$.
2. The fan is split into $N$ waves. Each one reflects from the centreline and
   crosses the others; $\theta$ and $\nu$ at every crossing follow from the two
   invariants.
3. Where each reflected wave reaches the wall, the wall is turned to the local
   flow angle, so the wave is **cancelled** instead of reflected.
4. After the last wave the flow is uniform at $M_e$: that is the exit.

The full derivation, the implementation choices and the validation are in
[`docs/theory.md`](docs/theory.md).

## Validation

| Check | Result |
|---|---|
| Anderson, *Modern Compressible Flow*, Table 11.1 (35 points) | every $K^\pm$, $\theta$, $\nu$ reproduced exactly; $M$ to the printed 2 decimals |
| Exit height vs isentropic $A/A^*$ = 2.4031 (geometric wall) | +0.011 % at N = 32, +0.0007 % at N = 128 |
| Gap between the two wall constructions | 2.9·10⁻⁴ h at N = 30 |
| Grid-converged nozzle length | L/h = 8.0873 |

![Convergence study](docs/images/convergence.png)

## Results

Example for air ($\gamma$ = 1.4), $M_e$ = 2.4, $p_0$ = 10 bar, $T_0$ = 300 K,
throat height 20 mm, N = 30:

| | Throat | Exit |
|---|---|---|
| Mach number | 1.000 | 2.400 |
| Pressure | 528.3 kPa | 68.4 kPa |
| Temperature | 250.0 K | 139.4 K |
| Density | 7.36 kg/m³ | 1.71 kg/m³ |
| Velocity | 317.0 m/s | 568.1 m/s |
| Height | 20.0 mm | 48.1 mm |

Nozzle length 80.9 mm; mass flow 46.7 kg/s per metre of span.

![Mach number, pressure, temperature and density fields](docs/images/fields.png)

The centreline reaches $M_e$ at about x = 2.85 h, while the wall flow jumps to
M = 1.72 at the sharp corner and only reaches $M_e$ at the exit. The quasi-1D
solution lies in between: the gap is the two-dimensional effect.

![Distributions along the centreline and the wall](docs/images/distributions.png)

<details>
<summary>Numbered characteristic net (N = 7, same numbering as Anderson's Table 11.1)</summary>

![Characteristic net](docs/images/net_step_by_step.png)

</details>

## Project structure

```
Supersonic-nozzle-design-with-the-method-of-characteristics/
├── src/moc_nozzle/
│   ├── gasdynamics.py      # Prandtl-Meyer and isentropic relations
│   ├── unit_processes.py   # axis, interior and wall points
│   ├── design.py           # fan splitting, design_nozzle, convergence study
│   ├── reporting.py        # tables, CSV, physical quantities
│   └── plots.py            # net, fields, distributions, wall, convergence, animation
├── examples/run_nozzle_design.py
├── notebooks/step_by_step.ipynb
├── tests/test_moc_nozzle.py
├── docs/theory.md
└── legacy/                 # first MATLAB version
```

## Assumptions and limitations

Steady, inviscid, isentropic flow of a calorically perfect gas; 2D planar
geometry; straight sonic line and sharp corner at the throat; no boundary
layer. The contour is therefore the inviscid core of a planar nozzle (e.g. a
supersonic wind tunnel), not a finished rocket nozzle.

## Roadmap

- [ ] Gradual-expansion nozzle (prescribed expansion contour + straightening section)
- [ ] Axisymmetric version (predictor–corrector unit processes)
- [ ] Boundary-layer displacement-thickness correction
- [ ] Converging section and finite throat radius of curvature

## References

- J. D. Anderson, *Modern Compressible Flow*, McGraw-Hill, Chapter 11.
- M. J. Zucrow and J. D. Hoffman, *Gas Dynamics*, Wiley.

## Author

**Giovanni Baccarin**, MSc student in Aerospace Engineering
([@Gio137](https://github.com/Gio137)).

Released under the [MIT License](LICENSE).
