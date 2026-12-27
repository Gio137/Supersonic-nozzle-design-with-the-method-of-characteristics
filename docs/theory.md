# Theory and implementation notes

This page explains the method behind `moc_nozzle`, how each part maps to the
code, and how the results were validated. The reference throughout is
J. D. Anderson, *Modern Compressible Flow*, Chapter 11.

## 1. Problem and assumptions

The goal is to shape the **divergent part of a convergent–divergent (De Laval)
nozzle** so that the flow leaves it **uniform and parallel** at a chosen exit
Mach number $M_e$, with no shock waves inside.

Assumptions:

- steady, inviscid, adiabatic flow → isentropic and, starting from a uniform
  reservoir, irrotational
- calorically perfect gas (constant $\gamma$ and $R$)
- **2D planar** geometry, symmetric about the centreline $y = 0$
- straight sonic line at the throat ($M = 1$, $\theta = 0$)
- **minimum-length nozzle**: the throat has a sharp corner, and all the
  expansion takes place in a centred Prandtl–Meyer fan at that corner

## 2. Characteristics and compatibility relations

In steady 2D supersonic flow there are two families of characteristic lines
(Mach lines), inclined at $\pm\mu$ to the local flow direction $\theta$:

$$
\left(\frac{dy}{dx}\right)_{C^\mp} = \tan(\theta \mp \mu), \qquad \mu = \arcsin\frac{1}{M}
$$

Along each of them a combination of flow angle and Prandtl–Meyer angle is
constant (compatibility relations, Anderson Eqs. 11.22–11.23):

$$
\theta + \nu = K^- \quad \text{along } C^-, \qquad\qquad \theta - \nu = K^+ \quad \text{along } C^+
$$

with the Prandtl–Meyer function

$$
\nu(M) = \sqrt{\frac{\gamma+1}{\gamma-1}}\,\arctan\sqrt{\frac{\gamma-1}{\gamma+1}\,(M^2-1)} \;-\; \arctan\sqrt{M^2-1}
$$

**Key property of the planar case.** The compatibility relations are algebraic
and contain no $x$ or $y$. At a point reached by one $C^-$ and one $C^+$
characteristic,

$$
\theta = \tfrac12 (K^- + K^+), \qquad \nu = \tfrac12 (K^- - K^+)
$$

so the flow state at every grid point is fixed by the invariants alone.
Geometry only enters when the point is placed in space. In the code
(`gasdynamics.py`), $M$ is recovered from $\nu$ with a bracketed Brent root
finder, which is robust because $\nu(M)$ is monotonic.

## 3. Minimum-length nozzle

A $C^-$ wave leaving the corner with turning angle $\theta$ reflects from the
centreline (where symmetry forces $\theta = 0$) and comes back to the wall as a
$C^+$ wave. To end with $\theta = 0$ and $\nu = \nu_e$ everywhere, the last wave
must carry $K^- = \nu_e$; since it starts from $M = 1$ it has $\theta = \nu$, so

$$
\theta_{w,\max} = \frac{\nu_e}{2}
$$

(Anderson Eq. 11.33). For $M_e = 2.4$ and $\gamma = 1.4$:
$\nu_e = 36.7465^\circ$, $\theta_{w,\max} = 18.3733^\circ$.

## 4. The design procedure, step by step

| Step | What happens | Code |
|---|---|---|
| 1 | Requirements: $M_e$, $\gamma$, $R$, throat half-height $h$ | `design_nozzle(Me, gas, h=...)` |
| 2 | $\nu_e = \nu(M_e)$, $\theta_{w,\max} = \nu_e/2$ | `design.py` |
| 3 | Split the corner fan into $N$ $C^-$ waves with $\theta_i = \nu_i$ | `fan_angles()` |
| 4a | Each $C^-$ wave reaches the axis: $\theta = 0$, $\nu = K^-$ | `axis_point()` |
| 4b | The reflected $C^+$ wave crosses the other $C^-$ waves | `interior_point()` |
| 4c | It reaches the wall, which is turned to cancel it | `wall_point_massflow()` / `wall_point_geometric()` |
| 5 | After the last $C^+$ line the flow is uniform at $M_e$: exit | `NozzleDesign.length`, `.exit_height` |
| 6 | Checks: $y_e/h$ vs $A/A^*$, two walls, convergence in $N$ | `print_summary()`, `convergence_study()` |

**Naming.** $C^-$ line $i$ leaves the corner, $C^+$ line $j$ leaves the axis;
`net[(i, j)]` is their crossing (`j = 0` is the fan state at the corner,
`j = i` the axis point). The march goes **along the $C^+$ lines**, the order of
Anderson's Table 11.1: axis point, interior points, wall point, then the next
$C^+$ line. The wall therefore grows by one point for every reflected wave,
and the points carry the same numbers as in the textbook.

## 5. Unit processes

**Interior point** (`interior_point`). $K^-$ comes from the previous point $B$
on the same $C^-$ line, $K^+$ from the previous point $A$ on the same $C^+$
line. The point is placed at the crossing of two straight segments whose slope
angles are the averages of the end values, e.g. $\tfrac12[(\theta-\mu)_B + (\theta-\mu)_P]$
for the $C^-$ segment.

**Axis point** (`axis_point`). Symmetry gives $\theta = 0$, so $\nu = K^-_B$.
The point starts the $C^+$ line with the same index.

**Wall point — wave cancellation.** This is the *design* (inverse) wall
problem: the flow arriving at the wall is known, and the wall is turned to the
local flow angle so that the incoming $C^+$ wave is not reflected. The state at
the wall point $W$ equals the state at $A$, the last net point on that $C^+$
line. Two independent ways to place $W$ on the straight $C^+$ line from $A$ are
implemented, and both are always computed:

- **Geometric** (`wall_point_geometric`, Anderson p. 402): intersect it with a
  wall segment from the previous wall point, using the mean of the two wall
  angles. Errors accumulate along the wall.
- **Mass conservation** (`wall_point_massflow`, the default): the wall is a
  streamline, so the mass flow through any $C^+$ line from the axis to the wall
  equals the throat value $\rho^* a^* h$. The part through the known points is
  integrated with the trapezoidal rule; the remainder crosses the last segment,
  where the state is uniform:

$$
\dot m = \rho V \sin\mu \; L \quad\Rightarrow\quad L = \frac{\rho^* a^* h - \dot m_{\text{partial}}}{\rho V \sin\mu}
$$

Each wall point is independent of the previous one, and the exit height
satisfies $y_e/h = A/A^*$ exactly. Because of that, the area-ratio check is
applied to the geometric wall, and the gap between the two walls measures the
discretisation error.

## 6. Splitting the fan

Near $M = 1$ the Mach angle changes very fast: $\nu \propto (M-1)^{3/2}$, so
$\mu$ falls from $90^\circ$ to about $74^\circ$ within the first $0.4^\circ$ of
$\nu$. With equal steps, that steep change is lumped into one coarse first
wave whose position is badly approximated. `fan_angles()` offers four
spacings:

| Spacing | Definition |
|---|---|
| `equal` | $\theta_i = \theta_{\max}\, i/N$ |
| `small-first` | tiny first wave ($\theta_{\max}/8N$), then equal steps — Anderson, Example 11.1 |
| `uniform-M` | equal steps in Mach number along the fan |
| `power` (default) | $\theta_i = \theta_{\max}\,(i/N)^p$, $p = 2$ |

Error of the geometric wall's exit height against $A/A^*$ ($M_e = 2.4$):

| Spacing | $N = 8$ | $N = 32$ | $N = 128$ |
|---|---|---|---|
| equal | −1.40 % | −0.24 % | −0.040 % |
| small-first | −0.18 % | −0.045 % | −0.008 % |
| uniform-M | −0.51 % | −0.041 % | −0.003 % |
| power | +0.14 % | +0.011 % | +0.0007 % |

At the same $N$, clustering the waves near the sonic condition reduces the
error by a factor of 10 to 50 compared with equal steps.

![Convergence study](images/convergence.png)

## 7. Validation

1. **Anderson's Table 11.1 is reproduced exactly.** With the textbook's fan
   ($0.375^\circ$, then six $3^\circ$ steps) and its convention for point 1,
   every $K^-$, $K^+$, $\theta$ and $\nu$ of the 35 points matches, and $M$
   matches to the two decimals printed (`test_anderson_table_11_1`).
   Anderson gives point 1, which lies on the axis, $\theta = \nu = 0.375^\circ$;
   he notes this inconsistency himself (p. 403). The default code imposes
   $\theta = 0$ there, so every $K^+$ shifts by $0.75^\circ$. The
   `anderson_convention=True` flag exists only to reproduce the table.
2. **Isentropic area ratio.** The geometric wall converges to
   $A/A^* = 2.4031$ as $N$ grows (−0.0007 % at $N = 128$ with `power` spacing).
3. **Two independent walls agree**: maximum gap $2.9 \times 10^{-4}\,h$ at
   $N = 30$, $2 \times 10^{-5}\,h$ at $N = 128$.
4. **Grid-converged length**: $L/h = 8.0873$ for $M_e = 2.4$.
5. **Closed form for equal spacing**: with $\Delta\theta = \theta_{\max}/N$,
   $\theta(i,j) = (i-j)\,\Delta\theta$ and $\nu(i,j) = (i+j)\,\Delta\theta$
   at every point (`test_equal_spacing_closed_form`).

## 8. Field plots

The MOC gives values at scattered grid points. The field maps interpolate them
linearly on a triangulation (the *point* interpretation of the method). Two
details keep the maps faithful to the physics:

- the sharp corner is the centre of the fan, where every state from $M = 1$ to
  $M(\theta_{\max})$ meets; it is replaced by samples on a tiny circle, one per
  ray of the fan;
- between the last $C^-$ line and the wall (a *simple region*) the $C^+$ lines
  are straight and carry a constant state, so extra samples are placed along
  them.

Temperature, pressure and density follow from $M$ through the isentropic
relations. The distribution plot compares the centreline and wall values with
quasi-1D theory, using the local area ratio $A(x)/A^* = y_w(x)/h$. The gap
between the curves is the two-dimensional effect that 1D theory cannot see.

## 9. Limitations and next steps

- **Inviscid**: the contour is the edge of the inviscid core. A real nozzle
  needs a boundary-layer displacement-thickness correction.
- **Sharp throat and straight sonic line**: real throats have a finite radius
  of curvature and a curved sonic line. The initial data line would come from
  a transonic solution (e.g. Sauer's method).
- **2D planar only**: in the axisymmetric case the compatibility relations
  gain a term in $1/r$. The state then depends on position, so each point
  needs a predictor–corrector iteration and the axis needs special treatment
  (Anderson Sec. 11.8).
- **Minimum-length only**: a gradual-expansion nozzle (wind tunnels) uses a
  prescribed expansion contour, plus the *analysis* wall problem: wall shape
  given, flow unknown.

## References

- J. D. Anderson, *Modern Compressible Flow: With Historical Perspective*,
  McGraw-Hill, Chapter 11 (method of characteristics, supersonic nozzle design).
- M. J. Zucrow and J. D. Hoffman, *Gas Dynamics*, Vol. 1–2, Wiley (numerical
  method of characteristics).
