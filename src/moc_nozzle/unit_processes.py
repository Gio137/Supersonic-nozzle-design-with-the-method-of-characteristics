"""
Grid points of the characteristic net and the unit processes that compute
them (Anderson, Modern Compressible Flow, Sec. 11.5 and 11.7):

  interior_point        crossing of a C+ and a C- characteristic
  axis_point            C- characteristic reaching the axis of symmetry
  wall_point_geometric  wave cancellation, wall placed with averaged slopes
  wall_point_massflow   wave cancellation, wall placed by mass conservation

In 2D planar irrotational flow the compatibility relations are algebraic,
so theta and nu follow from the invariants alone; geometry only enters when
the point is placed in space.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .gasdynamics import Gas, inverse_prandtl_meyer, mach_angle, mass_flux_ratio


# =============================================================================
# 1) GRID POINT
# =============================================================================
@dataclass
class FlowPoint:
    """One point of the characteristic net (or of the wall)."""

    number: int  # Anderson-style number in computation order (0 = corner states)
    kind: str  # 'fan' | 'axis' | 'interior' | 'wall' | 'corner'
    x: float
    y: float
    theta: float  # flow angle [rad]
    nu: float  # Prandtl-Meyer angle [rad]
    M: float  # Mach number
    mu: float  # Mach angle [rad]
    cminus: int | None = None  # index i of the C- line through the point (None for wall points)
    cplus: int | None = None  # index j of the C+ line through the point (0 for fan states)
    parents: tuple = ()  # labels of the points used to compute it

    @property
    def Kminus(self) -> float:
        """Riemann-type invariant carried by the C- line: K- = theta + nu."""
        return self.theta + self.nu

    @property
    def Kplus(self) -> float:
        """Riemann-type invariant carried by the C+ line: K+ = theta - nu."""
        return self.theta - self.nu

    @property
    def label(self) -> str:
        if self.kind == "fan":
            return f"a{self.cminus}"
        if self.kind == "corner":
            return "a"
        return str(self.number)


def _state(nu: float, gas: Gas) -> tuple[float, float]:
    """Mach number and Mach angle from the Prandtl-Meyer angle."""
    M = inverse_prandtl_meyer(nu, gas.gamma)
    return M, mach_angle(M)


def _intersect(x1, y1, m1, x2, y2, m2) -> tuple[float, float]:
    """Intersection of y = y1 + m1 (x - x1) and y = y2 + m2 (x - x2)."""
    x = (y2 - y1 + m1 * x1 - m2 * x2) / (m1 - m2)
    return x, y1 + m1 * (x - x1)


# =============================================================================
# 2) UNIT PROCESSES  (one function per kind of point)
# =============================================================================
def interior_point(A: FlowPoint, B: FlowPoint, gas: Gas) -> FlowPoint:
    """INTERIOR POINT (Anderson Sec. 11.5.1).

    A : known point on the same C+ line (upstream, nearer the axis)
    B : known point on the same C- line (upstream, nearer the wall)

    K- arrives from B along the C- line, K+ arrives from A along the C+ line:
        theta = (K- + K+)/2 ,   nu = (K- - K+)/2          (Eqs. 11.24-11.25)
    The point is placed at the crossing of two straight segments whose slope
    angles are the averages of the values at the two ends (Fig. 11.10).
    """
    Km, Kp = B.Kminus, A.Kplus
    theta = 0.5 * (Km + Kp)
    nu = 0.5 * (Km - Kp)
    M, mu = _state(nu, gas)
    mB = math.tan(0.5 * ((B.theta - B.mu) + (theta - mu)))  # C- segment B -> P
    mA = math.tan(0.5 * ((A.theta + A.mu) + (theta + mu)))  # C+ segment A -> P
    x, y = _intersect(B.x, B.y, mB, A.x, A.y, mA)
    return FlowPoint(0, "interior", x, y, theta, nu, M, mu, cminus=B.cminus, cplus=A.cplus, parents=(A.label, B.label))


def axis_point(B: FlowPoint, gas: Gas, copy_incident_state: bool = False) -> FlowPoint:
    """POINT ON THE AXIS OF SYMMETRY.

    The C- line from B reaches y = 0. By symmetry theta = 0 there, so the C-
    invariant gives nu directly: nu = K-_B. The point then starts the C+ line
    with the same index (the "reflected" wave).

    copy_incident_state=True reproduces Anderson's convention for point 1 of
    Table 11.1 (theta = nu = theta_B on the axis), which he notes is
    inconsistent (p. 403). Use it only to check against the table.
    """
    if copy_incident_state:
        theta, nu = B.theta, B.nu
    else:
        theta, nu = 0.0, B.Kminus
    M, mu = _state(nu, gas)
    mB = math.tan(0.5 * ((B.theta - B.mu) + (theta - mu)))  # C- segment B -> P
    x = B.x - B.y / mB
    return FlowPoint(0, "axis", x, 0.0, theta, nu, M, mu, cminus=B.cminus, cplus=B.cminus, parents=(B.label,))


def wall_point_geometric(A: FlowPoint, W_prev: FlowPoint, gas: Gas) -> FlowPoint:
    """WALL POINT BY WAVE CANCELLATION - geometric construction (Anderson p. 402).

    This is the DESIGN (inverse) wall problem: the flow reaching the wall is
    known, and the wall angle is chosen equal to the flow angle so that the
    incoming C+ wave is cancelled (no reflected C- wave). Hence the state at
    the wall point W is the state at A, the last net point on that C+ line.

    W = crossing of
      - the straight C+ line from A (uniform state -> slope tan(theta_A + mu_A))
      - the wall segment from W_prev, with the mean of the two wall angles.
    Errors accumulate along the wall, because each point uses the previous one.
    """
    mC = math.tan(A.theta + A.mu)
    mW = math.tan(0.5 * (W_prev.theta + A.theta))
    x, y = _intersect(A.x, A.y, mC, W_prev.x, W_prev.y, mW)
    return FlowPoint(
        0, "wall", x, y, A.theta, A.nu, A.M, A.mu, cminus=None, cplus=A.cplus, parents=(A.label, W_prev.label)
    )


def cplus_mass_flow(points: list[FlowPoint], gas: Gas) -> float:
    """Mass flow (per unit span, in units of rho* a*) crossing a polyline of
    net points, integrating rho (u dy - v dx) with the trapezoidal rule."""
    mdot = 0.0
    for P, Q in zip(points[:-1], points[1:]):
        fP, fQ = float(mass_flux_ratio(P.M, gas.gamma)), float(mass_flux_ratio(Q.M, gas.gamma))
        fx = 0.5 * (fP * math.cos(P.theta) + fQ * math.cos(Q.theta))
        fy = 0.5 * (fP * math.sin(P.theta) + fQ * math.sin(Q.theta))
        mdot += fx * (Q.y - P.y) - fy * (Q.x - P.x)
    return mdot


def wall_point_massflow(cplus_points: list[FlowPoint], gas: Gas, h: float) -> FlowPoint:
    """WALL POINT BY WAVE CANCELLATION - mass-conservation construction.

    The wall is a streamline, so the mass flow crossing any C+ line from the
    axis to the wall equals the throat value rho* a* h (half nozzle, per unit
    span). The part crossing the known net points is integrated; the rest
    crosses the last straight segment A -> W, where the state is uniform:
        mdot = rho V sin(mu) * L   ->   L = (h - mdot_partial) / (rho V sin mu)
    Each wall point is computed independently of the previous one, so errors
    do not accumulate along the wall, and y_exit / h = A/A* exactly.
    """
    A = cplus_points[-1]
    L = (h - cplus_mass_flow(cplus_points, gas)) / (float(mass_flux_ratio(A.M, gas.gamma)) * math.sin(A.mu))
    phi = A.theta + A.mu
    return FlowPoint(
        0,
        "wall",
        A.x + L * math.cos(phi),
        A.y + L * math.sin(phi),
        A.theta,
        A.nu,
        A.M,
        A.mu,
        cminus=None,
        cplus=A.cplus,
        parents=tuple(P.label for P in (cplus_points[0], A)),
    )
