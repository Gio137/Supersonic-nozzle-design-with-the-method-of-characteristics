"""
moc_nozzle.plots
================
Plots for a NozzleDesign:
  plot_net              characteristic net, wall and numbered points
  plot_fields           maps of Mach number, pressure, temperature, density
  plot_distributions    the same four quantities along the axis and the wall,
                        compared with quasi-1D theory
  plot_wall             wall contour (raw points, smooth spline, check wall)
                        and wall angle
  plot_convergence      accuracy vs number of characteristics N
  animate_construction  step-by-step construction of the net (GIF / MP4 / window)

All lengths are plotted in units of the throat half-height h.
"""

from __future__ import annotations

import math

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.tri import Triangulation

from .design import NozzleDesign, axis_distribution, quasi_1d_distribution, wall_distribution
from .gasdynamics import Reservoir, density_ratio, pressure_ratio, temperature_ratio
from .unit_processes import FlowPoint

# -----------------------------------------------------------------------------
# Style: text inks, recessive grid, fixed categorical order, one-hue sequential
# -----------------------------------------------------------------------------
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
SERIES = (BLUE, ORANGE, AQUA, YELLOW)  # categorical slots, always in this order
C_MINUS, C_PLUS, WALL = BLUE, ORANGE, TEXT  # characteristic families and wall
SEQ = LinearSegmentedColormap.from_list(  # sequential blue ramp, light -> dark
    "seq_blue", ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
)


def use_style() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "text.color": TEXT,
            "axes.labelcolor": TEXT,
            "axes.edgecolor": TEXT2,
            "xtick.color": TEXT2,
            "ytick.color": TEXT2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "lines.linewidth": 1.6,
            "legend.frameon": False,
            "figure.dpi": 110,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
        }
    )


use_style()


def _quantities(d: NozzleDesign, reservoir: Reservoir | None):
    """(key, label, function of M) for M, p, T, rho - ratios, or physical
    values when the reservoir conditions are given."""
    g = d.gas.gamma
    if reservoir is None:
        return [
            ("M", "Mach number  M", lambda M: np.asarray(M, float)),
            ("p", "Pressure  p / p$_0$", lambda M: pressure_ratio(M, g)),
            ("T", "Temperature  T / T$_0$", lambda M: temperature_ratio(M, g)),
            ("rho", r"Density  $\rho$ / $\rho_0$", lambda M: density_ratio(M, g)),
        ]
    p0, T0 = reservoir.p0, reservoir.T0
    rho0 = p0 / (d.gas.R * T0)
    return [
        ("M", "Mach number  M", lambda M: np.asarray(M, float)),
        ("p", "Pressure  p  [kPa]", lambda M: pressure_ratio(M, g) * p0 / 1e3),
        ("T", "Temperature  T  [K]", lambda M: temperature_ratio(M, g) * T0),
        ("rho", r"Density  $\rho$  [kg/m$^3$]", lambda M: density_ratio(M, g) * rho0),
    ]


def _draw_walls(ax, d: NozzleDesign, lw: float = 2.2, mirror: bool = True) -> None:
    xw, yw = d.wall_xy()
    ax.plot(xw / d.h, yw / d.h, color=WALL, lw=lw, solid_capstyle="round", zorder=5)
    if mirror:
        ax.plot(xw / d.h, -yw / d.h, color=WALL, lw=lw, solid_capstyle="round", zorder=5)
    ax.plot([0, 0], [-1 if mirror else 0, 1], color=TEXT2, lw=1.0, ls=":", zorder=4)  # sonic line
    ax.axhline(0.0, color=TEXT2, lw=0.9, ls=(0, (6, 4)), zorder=4)  # axis


def _subtitle(d: NozzleDesign, reservoir: Reservoir | None = None) -> str:
    s = (
        f"Minimum-length nozzle, Me = {d.Me_design:.2f}, γ = {d.gas.gamma}, N = {d.N}, "
        f"fan = {d.fan_spacing}, wall = {d.wall_method}"
    )
    if reservoir is not None:
        s += f",  p$_0$ = {reservoir.p0 / 1e3:.0f} kPa, T$_0$ = {reservoir.T0:.0f} K"
    return s


# =============================================================================
# 1) CHARACTERISTIC NET
# =============================================================================
def _draw_net(ax, d: NozzleDesign, mirror: bool = True, labels: str | None = None) -> None:
    """C- lines (blue), C+ lines (orange), wall, point markers.
    labels: None, 'wall' (wall points only) or 'all'."""
    h = d.h
    lw = 1.1 if d.N <= 15 else 0.6
    for sgn, alpha in ((1, 1.0), (-1, 0.35)) if mirror else ((1, 1.0),):
        for i in range(1, d.N + 1):
            pts = d.cminus_line(i)
            ax.plot([p.x / h for p in pts], [sgn * p.y / h for p in pts], color=C_MINUS, lw=lw, alpha=alpha)
        for j in range(1, d.N + 1):
            pts = d.cplus_line(j)
            ax.plot([p.x / h for p in pts], [sgn * p.y / h for p in pts], color=C_PLUS, lw=lw, alpha=alpha)
    _draw_walls(ax, d, mirror=mirror)
    ms = 5 if d.N <= 15 else 2.5
    for kind, marker in (("axis", "s"), ("interior", "o"), ("wall", "^")):
        pts = d.points((kind,))
        ax.plot(
            [p.x / h for p in pts],
            [p.y / h for p in pts],
            ls="none",
            marker=marker,
            ms=ms,
            mfc="white",
            mec=TEXT,
            mew=1.0,
            zorder=6,
        )
    if labels:
        kinds = ("wall",) if labels == "wall" else ("axis", "interior", "wall")
        for p in d.points(kinds):
            ax.annotate(
                p.label,
                (p.x / h, p.y / h),
                xytext=(4, 4),
                textcoords="offset points",
                fontsize=7.5,
                color=TEXT,
                zorder=7,
            )
        ax.annotate("a", (0, 1), xytext=(-10, 4), textcoords="offset points", fontsize=8.5, color=TEXT)
    ax.set_aspect("equal")
    ax.grid(False)
    ax.set_xlabel("x / h")
    ax.set_ylabel("y / h")


def plot_net(d: NozzleDesign, label_points: bool | None = None):
    """Characteristic net, wall and points (lower half mirrored).
    With label_points (default for N <= 10) a second panel zooms on the
    region where the waves cross, with every point numbered in computation
    order as in Anderson's Table 11.1 and Fig. 11.14b."""
    if label_points is None:
        label_points = d.N <= 10
    h = d.h
    handles = [
        Line2D([], [], color=C_MINUS, lw=1.6, label="C$^-$ characteristics (from the corner)"),
        Line2D([], [], color=C_PLUS, lw=1.6, label="C$^+$ characteristics (reflected at the axis)"),
        Line2D([], [], color=WALL, lw=2.2, label="Wall"),
        Line2D([], [], ls="none", marker="s", mfc="white", mec=TEXT, label="Axis point"),
        Line2D([], [], ls="none", marker="o", mfc="white", mec=TEXT, label="Interior point"),
        Line2D([], [], ls="none", marker="^", mfc="white", mec=TEXT, label="Wall point"),
    ]
    if not label_points:
        fig, ax = plt.subplots(figsize=(12, 5.4), constrained_layout=True)
        _draw_net(ax, d)
        ax.set_title("Characteristic net  -  " + _subtitle(d), fontsize=10)
        fig.legend(handles=handles, loc="outside lower center", ncol=3, fontsize=9)
        return fig

    fig, (a1, a2) = plt.subplots(
        2, 1, figsize=(12, 10.5), constrained_layout=True, gridspec_kw={"height_ratios": [1.15, 1]}
    )
    _draw_net(a1, d, labels="wall")
    a1.set_title("Characteristic net  -  " + _subtitle(d), fontsize=10)
    _draw_net(a2, d, mirror=False, labels="all")
    x_end = d.net[(d.N, d.N)].x / h
    a2.set_xlim(-0.04, 1.06 * x_end)
    a2.set_ylim(-0.04, 1.06)
    a2.set_title("Zoom on the region where the waves cross (numbers = computation order)", fontsize=10)
    fig.legend(handles=handles, loc="outside lower center", ncol=3, fontsize=9)
    return fig


# =============================================================================
# 2) FIELD MAPS OF M, p, T, rho
# =============================================================================
def field_samples(d: NozzleDesign, corner_radius: float = 0.02, n_extra: int = 12, n_simple: int = 6):
    """Scattered samples of the Mach number inside the upper half of the nozzle,
    for interpolation on a triangulation (point interpretation of the MOC).

    The sharp corner is the centre of the fan: every state from M = 1 to
    M(theta_max) meets there. It is replaced by samples on a tiny circle of
    radius corner_radius*h, one on each ray of the fan. Between the last C-
    line and the wall (simple region) the C+ lines are straight and carry a
    constant state, so n_simple extra samples are placed along each of them."""
    h, r = d.h, corner_radius * d.h
    pts: list[tuple[float, float, float]] = []
    for y in np.linspace(0.0, h - r, n_extra):  # sonic line, M = 1
        pts.append((0.0, y, 1.0))
    for p in d.fan():  # rays of the fan
        a = p.theta - p.mu
        pts.append((r * math.cos(a), h + r * math.sin(a), p.M))
    W1 = d.wall[1]  # along the first wall segment
    a = math.atan2(W1.y - h, W1.x)
    pts.append((r * math.cos(a), h + r * math.sin(a), d.wall[0].M))
    for p in d.points(("axis", "interior")) + d.wall[1:]:  # net and wall points
        pts.append((p.x, p.y, p.M))
    for j in range(1, d.N + 1):  # simple region: the C+ lines from
        A, W = d.net[(d.N, j)], d.wall[j]  # the last C- line to the wall are
        for t in np.linspace(0.0, 1.0, n_simple + 2)[1:-1]:  # straight, with constant state
            pts.append((A.x + t * (W.x - A.x), A.y + t * (W.y - A.y), A.M))
    xa, L, ye, Me = d.net[(d.N, d.N)].x, d.length, d.exit_height, d.Me_design
    for x in np.linspace(xa, L, n_extra)[1:]:  # uniform exit region
        pts.append((x, 0.0, Me))
    for y in np.linspace(0.0, ye, n_extra)[1:-1]:
        pts.append((L, y, Me))
    a = np.array(pts)
    return a[:, 0], a[:, 1], a[:, 2]


def plot_fields(d: NozzleDesign, reservoir: Reservoir | None = None, levels: int = 25, show_net: bool = False):
    """2x2 maps of Mach number, pressure, temperature and density (full nozzle,
    lower half mirrored). Values are interpolated linearly between grid points."""
    h = d.h
    x, y, M = field_samples(d)
    tri_up = Triangulation(x / h, y / h)
    tri_dn = Triangulation(x / h, -y / h, tri_up.triangles)
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.4), constrained_layout=True)
    for ax, (key, label, fun) in zip(axes.flat, _quantities(d, reservoir)):
        v = fun(M)
        pad = 1e-6 * (v.max() - v.min())  # keep the extreme values inside the top/bottom level
        lev = np.linspace(v.min() - pad, v.max() + pad, levels)
        cs = ax.tricontourf(tri_up, v, levels=lev, cmap=SEQ)
        ax.tricontourf(tri_dn, v, levels=lev, cmap=SEQ)
        if show_net:
            for j in range(1, d.N + 1):
                pts = d.cplus_line(j)
                ax.plot([p.x / h for p in pts], [p.y / h for p in pts], color="white", lw=0.4, alpha=0.6)
            for i in range(1, d.N + 1):
                pts = d.cminus_line(i)
                ax.plot([p.x / h for p in pts], [p.y / h for p in pts], color="white", lw=0.4, alpha=0.6)
        _draw_walls(ax, d)
        cb = fig.colorbar(cs, ax=ax, shrink=0.92, pad=0.01, format="%.4g")
        cb.outline.set_visible(False)
        ax.set_aspect("equal")
        ax.grid(False)
        ax.set_title(label)
        ax.set_xlabel("x / h")
        ax.set_ylabel("y / h")
    fig.suptitle(_subtitle(d, reservoir), fontsize=10, color=TEXT2)
    return fig


# =============================================================================
# 3) DISTRIBUTIONS ALONG AXIS AND WALL
# =============================================================================
def plot_distributions(d: NozzleDesign, reservoir: Reservoir | None = None):
    """M, p, T, rho along the centerline and the wall (MOC) and from quasi-1D
    theory with the local area ratio y_w(x)/h. The gap between the curves is
    the two-dimensional effect that quasi-1D theory cannot see."""
    h = d.h
    xa, Ma = axis_distribution(d)
    xw, Mw = wall_distribution(d)
    x1, M1 = quasi_1d_distribution(d)
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.2), sharex=True, constrained_layout=True)
    for ax, (key, label, fun) in zip(axes.flat, _quantities(d, reservoir)):
        ax.plot(xa / h, fun(Ma), color=SERIES[0], marker="o", ms=4, mfc="white", mew=1.2, label="Centerline (MOC)")
        ax.plot(xw / h, fun(Mw), color=SERIES[1], marker="s", ms=4, mfc="white", mew=1.2, label="Wall (MOC)")
        ax.plot(x1 / h, fun(M1), color=SERIES[2], ls=(0, (5, 3)), lw=1.8, label="Quasi-1D, A/A* = y$_w$(x)/h")
        ax.axvline(d.length / h, color=TEXT2, lw=0.9, ls=":")
        ax.set_ylabel(label)
        ax.set_title(label)
    for ax in axes[1]:
        ax.set_xlabel("x / h")
    axes[0, 0].annotate(
        "exit",
        (d.length / h, axes[0, 0].get_ylim()[0]),
        xytext=(-24, 6),
        textcoords="offset points",
        color=TEXT2,
        fontsize=9,
    )
    fig.suptitle(_subtitle(d, reservoir), fontsize=10, color=TEXT2)
    hnd, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(hnd, lab, loc="outside lower center", ncol=3)
    return fig


# =============================================================================
# 4) WALL CONTOUR AND WALL ANGLE
# =============================================================================
def plot_wall(d: NozzleDesign):
    """Design wall points, smooth Hermite contour and the check wall from the
    other construction; wall angle along x."""
    h = d.h
    other = "geometric" if d.wall_method == "massflow" else "massflow"
    fig, (a1, a2) = plt.subplots(
        2, 1, figsize=(11, 7.4), constrained_layout=True, gridspec_kw={"height_ratios": [1.25, 1]}
    )
    xs, ys = d.smooth_contour()
    xw, yw = d.wall_xy()
    xc, yc = d.wall_xy(other)
    a1.plot(xs / h, ys / h, color=WALL, lw=2.0, label="Smooth contour (cubic Hermite, slopes tan θ$_w$)")
    a1.plot(
        xw / h,
        yw / h,
        ls="none",
        marker="o",
        ms=4.5,
        mfc="white",
        mec=SERIES[0],
        mew=1.3,
        label=f"MOC wall points ({d.wall_method}, design)",
    )
    a1.plot(xc / h, yc / h, color=SERIES[1], lw=1.4, ls=(0, (5, 3)), label=f"{other} wall (check)")
    a1.axhline(0.0, color=TEXT2, lw=0.9, ls=(0, (6, 4)))
    a1.set_aspect("equal")
    a1.set_ylim(0, 1.15 * d.exit_height / h)
    a1.set_xlabel("x / h")
    a1.set_ylabel("y / h")
    a1.set_title(
        f"Upper wall  -  y$_e$/h = {d.exit_height / h:.4f} (A/A* = {d.area_ratio_isentropic:.4f}),"
        f"  L/h = {d.length / h:.4f},  max gap between walls = {d.wall_difference():.2e} h"
    )
    a1.legend(loc="lower right", fontsize=9)

    for k, (name, w) in enumerate(((d.wall_method, d.wall), (other, d.wall_check))):
        a2.plot(
            [p.x / h for p in w],
            [math.degrees(p.theta) for p in w],
            color=SERIES[k],
            marker="o" if k == 0 else None,
            ms=4,
            mfc="white",
            mew=1.2,
            ls="-" if k == 0 else (0, (5, 3)),
            label=f"{name} wall",
        )
    a2.set_xlabel("x / h")
    a2.set_ylabel("Wall angle θ$_w$  [deg]")
    a2.set_title(
        f"Wall angle: θ$_{{w,max}}$ = $\\nu_e$/2 = {math.degrees(d.theta_max):.3f}° at the corner, 0° at the exit"
    )
    a2.legend(fontsize=9)
    return fig


# =============================================================================
# 5) CONVERGENCE
# =============================================================================
def plot_convergence(study: dict):
    """study = convergence_study(...). Three panels vs N: A/A* error of the
    geometric wall, gap between the two walls, nozzle length."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.4), constrained_layout=True)
    for k, (s, r) in enumerate(study.items()):
        c = SERIES[k % len(SERIES)]
        kw = dict(color=c, marker="o", ms=4.5, mfc="white", mew=1.3, label=s)
        axes[0].loglog(r["N"], 100 * np.abs(r["err_geometric"]), **kw)
        axes[1].loglog(r["N"], r["wall_difference"], **kw)
        axes[2].semilogx(r["N"], r["L_massflow"], **kw)
    axes[0].set_title("|A/A* error| of the geometric wall  [%]")
    axes[1].set_title("Max gap between geometric and mass-flow wall  [h]")
    axes[2].set_title("Nozzle length L/h (mass-flow wall)")
    for ax in axes:
        ax.set_xlabel("Number of characteristics N")
        ax.grid(True, which="both", color=GRID, lw=0.6)
    hnd, lab = axes[0].get_legend_handles_labels()
    fig.legend(hnd, lab, loc="outside upper center", ncol=len(lab), title="Fan spacing")
    return fig


# =============================================================================
# 6) STEP-BY-STEP CONSTRUCTION
# =============================================================================
def _step_text(d: NozzleDesign, P: FlowPoint) -> str:
    deg = math.degrees
    if P.kind == "axis":
        return (
            f"Point {P.label}: AXIS point.  C$^-_{{{P.cminus}}}$ reaches the axis, symmetry gives θ = 0,"
            f"  $\\nu$ = K$^-$ = {deg(P.nu):.2f}°,  M = {P.M:.3f}.  C$^+_{{{P.cplus}}}$ starts here."
        )
    if P.kind == "interior":
        return (
            f"Point {P.label}: INTERIOR point = C$^-_{{{P.cminus}}}$ × C$^+_{{{P.cplus}}}$.  "
            f"K$^-$ = {deg(P.Kminus):.2f}°, K$^+$ = {deg(P.Kplus):.2f}°  →  θ = {deg(P.theta):.2f}°,"
            f" $\\nu$ = {deg(P.nu):.2f}°,  M = {P.M:.3f}"
        )
    return (
        f"Point {P.label}: WALL point.  C$^+_{{{P.cplus}}}$ is cancelled: the wall is turned to"
        f" θ$_w$ = {deg(P.theta):.2f}°,  M = {P.M:.3f}"
    )


def animate_construction(d: NozzleDesign, path: str | None = None, fps: float = 2.5, hold_frames: int = 8):
    """Build the net one unit process at a time. Each frame adds one point and
    the characteristic segments that produced it. Use a small N (5-10).
    path ending in .gif or .mp4 saves the animation; otherwise call plt.show()
    and keep a reference to the returned object while it plays."""
    h = d.h
    fig, ax = plt.subplots(figsize=(11.5, 5.0))
    fig.subplots_adjust(left=0.06, right=0.98, top=0.83, bottom=0.11)
    ax.set_xlim(-0.5, 1.04 * d.length / h)
    ax.set_ylim(-0.12, 1.12 * d.exit_height / h)
    ax.set_aspect("equal")
    ax.grid(False)
    ax.set_xlabel("x / h")
    ax.set_ylabel("y / h")
    ax.axhline(0.0, color=TEXT2, lw=0.9, ls=(0, (6, 4)))
    ax.plot([0, 0], [0, 1], color=TEXT2, lw=1.0, ls=":")
    ax.text(-0.06, 0.3, "sonic\nline", color=TEXT2, fontsize=8, ha="right")
    ax.set_title(_subtitle(d), fontsize=9.5, color=TEXT2, loc="left")
    info = fig.text(0.06, 0.92, "", fontsize=10.5, color=TEXT, va="center")
    handles = [
        Line2D([], [], color=C_MINUS, lw=1.6, label="C$^-$"),
        Line2D([], [], color=C_PLUS, lw=1.6, label="C$^+$"),
        Line2D([], [], color=WALL, lw=2.2, label="wall"),
    ]
    ax.legend(handles=handles, loc="upper left", ncol=3, fontsize=9)

    # one entry per frame: (point, [(x0, y0, x1, y1, colour, lw)])
    frames = []
    for P in d.order:
        if P.kind == "axis":
            B = d.net[(P.cminus, P.cplus - 1)]
            segs = [(B, P, C_MINUS, 1.3)]
        elif P.kind == "interior":
            A = d.net[(P.cminus - 1, P.cplus)]
            B = d.net[(P.cminus, P.cplus - 1)]
            segs = [(B, P, C_MINUS, 1.3), (A, P, C_PLUS, 1.3)]
        else:
            A = d.net[(d.N, P.cplus)]
            segs = [(A, P, C_PLUS, 1.3), (d.wall[P.cplus - 1], P, WALL, 2.4)]
        frames.append((P, segs))

    corner_rays = []
    current = ax.plot([], [], ls="none", marker="o", ms=11, mfc="none", mec=ORANGE, mew=2.0, zorder=8)[0]

    def init():
        return []

    def update(k):
        if k == 0:
            for p in d.fan():
                a = p.theta - p.mu
                corner_rays.extend(
                    ax.plot([0, 0.35 * math.cos(a)], [1, 1 + 0.35 * math.sin(a)], color=C_MINUS, lw=1.0, alpha=0.6)
                )
            ax.plot([0], [1], marker="o", ms=5, color=TEXT, zorder=7)
            info.set_text(
                f"Corner fan: {d.N} C$^-$ waves leave the sharp corner with θ = $\\nu$,"
                f" from {math.degrees(d.fan()[0].theta):.2f}° to θ$_{{max}}$ ="
                f" $\\nu_e$/2 = {math.degrees(d.theta_max):.2f}°"
            )
            return []
        if k > len(frames):
            info.set_text(
                f"Done: uniform flow at M = {d.Me_design:.3f} downstream of the last C$^+$ line."
                f"  y$_e$/h = {d.exit_height / h:.4f}, L/h = {d.length / h:.3f}"
            )
            current.set_data([], [])
            return []
        P, segs = frames[k - 1]
        for S, E, c, lw in segs:
            ax.plot(
                [S.x / h, E.x / h],
                [S.y / h, E.y / h],
                color=c,
                lw=lw,
                solid_capstyle="round",
                zorder=5 if c == WALL else 3,
            )
        marker = {"axis": "s", "interior": "o", "wall": "^"}[P.kind]
        ax.plot([P.x / h], [P.y / h], ls="none", marker=marker, ms=5, mfc="white", mec=TEXT, mew=1.0, zorder=6)
        if d.N <= 10:
            ax.annotate(
                P.label,
                (P.x / h, P.y / h),
                xytext=(4, 4),
                textcoords="offset points",
                fontsize=7.5,
                color=TEXT,
                zorder=7,
            )
        current.set_data([P.x / h], [P.y / h])
        info.set_text(_step_text(d, P))
        return []

    anim = FuncAnimation(
        fig, update, frames=len(frames) + 1 + hold_frames, init_func=init, interval=1000 / fps, blit=False, repeat=False
    )
    if path:
        writer = PillowWriter(fps=fps) if path.lower().endswith(".gif") else FFMpegWriter(fps=fps)
        anim.save(path, writer=writer)
    return anim
