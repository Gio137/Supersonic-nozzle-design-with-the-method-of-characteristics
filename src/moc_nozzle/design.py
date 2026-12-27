"""
moc_nozzle.design
=================
Divergent part of a convergent-divergent (De Laval) nozzle designed with the
Method of Characteristics (MOC): minimum-length nozzle (sharp-edged throat),
2D planar, steady, inviscid, irrotational flow of a calorically perfect gas.

Reference: J.D. Anderson, "Modern Compressible Flow", Chapter 11
           (Sec. 11.4 compatibility equations, Sec. 11.5 unit processes,
            Sec. 11.7 supersonic nozzle design, Example 11.1 / Table 11.1).

---------------------------------------------------------------------------
THE DESIGN PROCESS, STEP BY STEP
---------------------------------------------------------------------------
 1. Requirements: exit Mach number Me, gas (gamma, R), throat half-height h.
 2. nu_e = nu(Me). For a minimum-length nozzle all the expansion happens at
    the throat corner, and the wall leaves it at theta_w,max = nu_e / 2
    (Anderson Eq. 11.33).
 3. Initial data: straight sonic line at the throat + a centred Prandtl-Meyer
    fan at the corner, split into N C- waves. Every wave starts from M = 1,
    theta = 0, so on each of them theta = nu (K+ = 0).
 4. March along the reflected C+ lines (the order of Anderson's Table 11.1):
      - axis point     : the C- wave reaches the axis; symmetry -> theta = 0
      - interior points: the reflected C+ wave crosses the other C- waves
      - wall point     : the wall is turned so that the C+ wave is cancelled
    The wall therefore grows by one point for every reflected wave.
 5. Downstream of the last C+ line (from the axis point where M = Me) the
    flow is uniform and parallel: that is the exit.
 6. Checks: exit height vs isentropic A/A*, two independent wall
    constructions, convergence with N, reproduction of Table 11.1.

KEY IDEA (Anderson p. 392)
 In 2D planar irrotational flow the compatibility relations
        theta + nu = K-   along a C- line
        theta - nu = K+   along a C+ line
 are algebraic and contain no x or y. The flow state at every grid point is
 therefore fixed by the invariants alone; geometry enters only when the
 points are placed in space (straight segments with averaged slopes).
 Accuracy depends on (a) how the fan is split and (b) how segments and wall
 points are placed - which is what the options of design_nozzle() control.

NAMING
 C- line i (i = 1..N) leaves the throat corner, C+ line j (j = 1..N) leaves
 the axis. net[(i, j)] is the crossing of C- line i with C+ line j:
     j = 0     -> state of C- line i at the corner (fan state "a_i")
     j = i     -> point on the axis
     0 < j < i -> interior point
 wall[j] is where C+ line j meets the wall; wall[0] is the corner "a".
 Grid points are numbered in computation order, as in Anderson's Table 11.1.

 Angles are in radians inside the code, in degrees in every printout.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import CubicHermiteSpline

from .gasdynamics import Gas, area_ratio, inverse_prandtl_meyer, mach_from_area_ratio, prandtl_meyer
from .unit_processes import (
    FlowPoint,
    _state,
    axis_point,
    interior_point,
    wall_point_geometric,
    wall_point_massflow,
)

# =============================================================================
# 1) SPLITTING THE CORNER FAN
# =============================================================================
FAN_SPACINGS = ("equal", "small-first", "uniform-M", "power")


def fan_angles(
    theta_max: float,
    N: int,
    spacing: str = "power",
    gas: Gas = Gas(),
    power: float = 2.0,
    first_step: float | None = None,
) -> np.ndarray:
    """Flow angles theta_1 < ... < theta_N = theta_max of the N C- waves [rad].

    Near M = 1 the Mach angle changes very fast (mu goes from 90 deg to about
    74 deg in the first 0.4 deg of nu), so small steps there pay off:
      'equal'       : equal steps in theta (the original script)
      'small-first' : tiny first wave, then equal steps (Anderson, Example 11.1)
      'uniform-M'   : equal steps in Mach number along the fan
      'power'       : theta_i = theta_max (i/N)^power  (clusters waves near M = 1)
    """
    i = np.arange(1, N + 1, dtype=float)
    if spacing == "equal":
        return theta_max * i / N
    if spacing == "small-first":
        if N == 1:
            return np.array([theta_max])
        d0 = first_step if first_step is not None else theta_max / (8.0 * N)
        return np.concatenate([[d0], d0 + (i[1:] - 1.0) * (theta_max - d0) / (N - 1)])
    if spacing == "uniform-M":
        M_max = inverse_prandtl_meyer(theta_max, gas.gamma)
        return np.atleast_1d(prandtl_meyer(1.0 + i * (M_max - 1.0) / N, gas.gamma))
    if spacing == "power":
        return theta_max * (i / N) ** power
    raise ValueError(f"unknown fan spacing '{spacing}', choose from {FAN_SPACINGS}")


# =============================================================================
# 2) THE DESIGN
# =============================================================================
@dataclass
class NozzleDesign:
    """Result of design_nozzle(). Lengths are in the same unit as h."""

    Me: float
    gas: Gas
    N: int
    h: float
    fan_spacing: str
    wall_method: str
    anderson_convention: bool
    nu_e: float
    theta_max: float
    net: dict = field(repr=False)  # net[(i, j)] -> FlowPoint
    wall_geometric: list = field(repr=False)  # wall from the geometric construction
    wall_massflow: list = field(repr=False)  # wall from mass conservation
    order: list = field(repr=False)  # net + wall points in computation order

    # ---- main results -------------------------------------------------------
    @property
    def wall(self) -> list[FlowPoint]:
        """Design wall (the one selected by wall_method)."""
        return self.wall_massflow if self.wall_method == "massflow" else self.wall_geometric

    @property
    def wall_check(self) -> list[FlowPoint]:
        """The other wall, used as an independent cross-check."""
        return self.wall_geometric if self.wall_method == "massflow" else self.wall_massflow

    @property
    def Me_design(self) -> float:
        """Mach number reached on the axis by the last C- wave (= Me unless a
        custom fan was given)."""
        return self.net[(self.N, self.N)].M

    @property
    def length(self) -> float:
        return self.wall[-1].x

    @property
    def exit_height(self) -> float:
        return self.wall[-1].y

    def area_ratio_moc(self, method: str | None = None) -> float:
        w = self._wall(method)
        return w[-1].y / self.h

    @property
    def area_ratio_isentropic(self) -> float:
        return float(area_ratio(self.Me_design, self.gas.gamma))

    def area_ratio_error(self, method: str | None = None) -> float:
        """Relative error of y_exit/h against the isentropic A/A* [-]."""
        return self.area_ratio_moc(method) / self.area_ratio_isentropic - 1.0

    def wall_difference(self) -> float:
        """Largest |y_geometric - y_massflow| / h over the common x range."""
        xg, yg = self.wall_xy("geometric")
        xm, ym = self.wall_xy("massflow")
        xs = np.linspace(0.0, min(xg[-1], xm[-1]), 600)
        return float(np.max(np.abs(np.interp(xs, xg, yg) - np.interp(xs, xm, ym)))) / self.h

    # ---- helpers --------------------------------------------------------------
    def _wall(self, method: str | None) -> list[FlowPoint]:
        if method is None:
            return self.wall
        return self.wall_massflow if method == "massflow" else self.wall_geometric

    def wall_xy(self, method: str | None = None) -> tuple[np.ndarray, np.ndarray]:
        w = self._wall(method)
        return np.array([p.x for p in w]), np.array([p.y for p in w])

    def points(self, kinds=("axis", "interior", "wall")) -> list[FlowPoint]:
        """Grid points in computation order, filtered by kind."""
        return [p for p in self.order if p.kind in kinds]

    def fan(self) -> list[FlowPoint]:
        return [self.net[(i, 0)] for i in range(1, self.N + 1)]

    def cminus_line(self, i: int) -> list[FlowPoint]:
        """Points of C- line i, from the corner to the axis."""
        return [self.net[(i, j)] for j in range(0, i + 1)]

    def cplus_line(self, j: int, with_wall: bool = True) -> list[FlowPoint]:
        """Points of C+ line j, from the axis to the wall."""
        pts = [self.net[(i, j)] for i in range(j, self.N + 1)]
        return pts + [self.wall[j]] if with_wall else pts

    def smooth_contour(self, n: int = 400, method: str | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Smooth wall through the wall points. The MOC gives the wall slope
        tan(theta_w) at every wall point, so a cubic Hermite spline uses both
        the positions and the slopes (useful for CAD / manufacturing)."""
        w = self._wall(method)
        x = np.array([p.x for p in w])
        y = np.array([p.y for p in w])
        dydx = np.tan([p.theta for p in w])
        spline = CubicHermiteSpline(x, y, dydx)
        xs = np.linspace(x[0], x[-1], n)
        return xs, spline(xs)


def design_nozzle(
    Me: float,
    gas: Gas = Gas(),
    N: int = 30,
    h: float = 1.0,
    fan_spacing: str = "power",
    fan_power: float = 2.0,
    fan_angles_deg=None,
    wall_method: str = "massflow",
    anderson_convention: bool = False,
    verbose: bool = False,
) -> NozzleDesign:
    """Design a 2D minimum-length nozzle with the method of characteristics.

    Me                  : design exit Mach number
    gas                 : Gas(gamma, R)
    N                   : number of C- waves in the corner fan
    h                   : throat half-height (any length unit)
    fan_spacing         : 'equal' | 'small-first' | 'uniform-M' | 'power'
    fan_power           : exponent for fan_spacing='power'
    fan_angles_deg      : optional explicit list of fan angles [deg] (overrides
                          fan_spacing; the last one fixes the exit Mach number)
    wall_method         : 'massflow' or 'geometric' - which wall is the design;
                          the other one is always computed as a cross-check
    anderson_convention : reproduce Anderson's Table 11.1 convention for point 1
    verbose             : print every unit process as it is applied
    """
    if wall_method not in ("massflow", "geometric"):
        raise ValueError("wall_method must be 'massflow' or 'geometric'")

    # --- step 2: exit Prandtl-Meyer angle and maximum wall angle ---------------
    nu_e = prandtl_meyer(Me, gas.gamma)
    if fan_angles_deg is not None:
        thetas = np.radians(np.asarray(fan_angles_deg, dtype=float))
        N = len(thetas)
        fan_spacing = "custom"
        theta_max = float(thetas[-1])
    else:
        theta_max = 0.5 * nu_e  # Eq. (11.33)
        thetas = fan_angles(theta_max, N, fan_spacing, gas, power=fan_power)
    if np.any(np.diff(thetas) <= 0.0) or thetas[0] <= 0.0:
        raise ValueError("fan angles must be positive and increasing")

    log = print if verbose else (lambda *a, **k: None)
    deg = math.degrees
    log(f"\nMinimum-length nozzle: Me = {Me}, gamma = {gas.gamma}, N = {N}, fan = {fan_spacing}")
    log(f"nu_e = {deg(nu_e):.4f} deg  ->  theta_w,max = nu_e/2 = {deg(theta_max):.4f} deg\n")

    # --- step 3: centred expansion fan at the corner (0, h) --------------------
    # Each wave starts from M = 1, theta = 0 (nu = 0, K+ = 0)  ->  nu = theta.
    net: dict[tuple[int, int], FlowPoint] = {}
    for i, th in enumerate(thetas, start=1):
        M, mu = _state(th, gas)
        net[(i, 0)] = FlowPoint(0, "fan", 0.0, h, th, th, M, mu, cminus=i, cplus=0)
        log(f"  fan a{i:<3d} theta = nu = {deg(th):8.4f} deg   M = {M:.4f}   K- = {deg(2 * th):8.4f} deg")

    M_corner, mu_corner = _state(theta_max, gas)
    corner = FlowPoint(0, "corner", 0.0, h, theta_max, theta_max, M_corner, mu_corner)
    wall_geo, wall_mass = [corner], [corner]
    order: list[FlowPoint] = []
    counter = 0

    def describe(P: FlowPoint, what: str):
        log(
            f"  {P.number:4d}  {P.kind:<8s} {what:<16s} from {', '.join(P.parents):<12s}"
            f" K- = {deg(P.Kminus):8.4f}  K+ = {deg(P.Kplus):8.4f}  theta = {deg(P.theta):8.4f}"
            f"  nu = {deg(P.nu):8.4f}  M = {P.M:.4f}  x/h = {P.x / h:8.4f}  y/h = {P.y / h:7.4f}"
        )

    # --- step 4: march along the reflected C+ lines ----------------------------
    for j in range(1, N + 1):
        log(f"\n  C+ line {j}: starts on the axis where C- line {j} arrives")
        # axis point: C- line j reaches the axis
        B = net[(j, j - 1)]
        P = axis_point(B, gas, copy_incident_state=(anderson_convention and j == 1))
        counter += 1
        P.number = counter
        net[(j, j)] = P
        order.append(P)
        describe(P, f"C-{j} x axis")

        # interior points: C+ line j crosses C- lines j+1 ... N
        for i in range(j + 1, N + 1):
            A = net[(i - 1, j)]  # previous point on the same C+ line
            B = net[(i, j - 1)]  # previous point on the same C- line
            P = interior_point(A, B, gas)
            counter += 1
            P.number = counter
            net[(i, j)] = P
            order.append(P)
            describe(P, f"C-{i} x C+{j}")

        # wall point: C+ line j reaches the wall and is cancelled there
        A = net[(N, j)]
        counter += 1
        Wg = wall_point_geometric(A, wall_geo[-1], gas)
        Wm = wall_point_massflow([net[(i, j)] for i in range(j, N + 1)], gas, h)
        Wg.number = Wm.number = counter
        wall_geo.append(Wg)
        wall_mass.append(Wm)
        W = Wm if wall_method == "massflow" else Wg
        order.append(W)
        describe(W, f"C+{j} x wall")
        log(
            f"        wall turned to theta_w = {deg(W.theta):.4f} deg -> wave cancelled "
            f"(geometric wall: x/h = {Wg.x / h:.4f}, y/h = {Wg.y / h:.4f})"
        )

    design = NozzleDesign(
        Me, gas, N, h, fan_spacing, wall_method, anderson_convention, nu_e, theta_max, net, wall_geo, wall_mass, order
    )
    log(f"\n  Uniform flow at M = {design.Me_design:.4f} downstream of C+ line {N}: exit reached.")
    return design


# =============================================================================
# 3) DISTRIBUTIONS USED BY THE PLOTS
# =============================================================================
def axis_distribution(d: NozzleDesign) -> tuple[np.ndarray, np.ndarray]:
    """Mach number along the axis: throat (M = 1), axis points, uniform exit."""
    pts = [d.net[(j, j)] for j in range(1, d.N + 1)]
    x = np.array([0.0] + [p.x for p in pts] + [d.length])
    M = np.array([1.0] + [p.M for p in pts] + [d.Me_design])
    return x, M


def wall_distribution(d: NozzleDesign) -> tuple[np.ndarray, np.ndarray]:
    """Mach number along the wall. At the sharp corner the flow jumps from
    M = 1 (throat) to M(theta_max) through the centred fan."""
    x = np.array([0.0] + [p.x for p in d.wall])
    M = np.array([1.0] + [p.M for p in d.wall])
    return x, M


def quasi_1d_distribution(d: NozzleDesign, n: int = 300) -> tuple[np.ndarray, np.ndarray]:
    """Quasi-1D (area-Mach) Mach number using the local area ratio y_w(x)/h."""
    xs, ys = d.smooth_contour(n)
    M = np.array([mach_from_area_ratio(max(y / d.h, 1.0), d.gas.gamma) for y in ys])
    return xs, M


# =============================================================================
# 4) CONVERGENCE STUDY
# =============================================================================
def convergence_study(
    Me: float, gas: Gas = Gas(), N_values=(4, 8, 16, 32, 64, 128), spacings=FAN_SPACINGS, fan_power: float = 2.0
) -> dict:
    """Run the design for several N and fan spacings. Returns, for each
    spacing, arrays of: N, A/A* error of the geometric wall, L/h of both walls
    and the largest distance between the two walls."""
    out = {}
    for s in spacings:
        res = {"N": [], "err_geometric": [], "L_geometric": [], "L_massflow": [], "wall_difference": []}
        for N in N_values:
            d = design_nozzle(Me, gas, N=N, fan_spacing=s, fan_power=fan_power)
            res["N"].append(N)
            res["err_geometric"].append(d.area_ratio_error("geometric"))
            res["L_geometric"].append(d.wall_geometric[-1].x / d.h)
            res["L_massflow"].append(d.wall_massflow[-1].x / d.h)
            res["wall_difference"].append(d.wall_difference())
        out[s] = {k: np.array(v) for k, v in res.items()}
    return out
