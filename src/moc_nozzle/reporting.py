"""
Printed tables (Anderson Table 11.1 format), CSV files, physical
(dimensional) quantities and the convergence-study printout.
"""

from __future__ import annotations

import csv
import math

from .design import NozzleDesign
from .gasdynamics import Reservoir, density_ratio, pressure_ratio, temperature_ratio


# =============================================================================
# 1) TABLES, FILES AND PHYSICAL QUANTITIES
# =============================================================================
def point_records(d: NozzleDesign, reservoir: Reservoir | None = None, include_fan: bool = True) -> list[dict]:
    """One dictionary per point (fan states first, then computation order)."""
    g = d.gas.gamma
    pts = (d.fan() if include_fan else []) + d.order
    rows = []
    for p in pts:
        r = {
            "point": p.label,
            "kind": p.kind,
            "C-": p.cminus if p.cminus is not None else "",
            "C+": p.cplus if p.cplus is not None else "",
            "K-_deg": math.degrees(p.Kminus),
            "K+_deg": math.degrees(p.Kplus),
            "theta_deg": math.degrees(p.theta),
            "nu_deg": math.degrees(p.nu),
            "M": p.M,
            "mu_deg": math.degrees(p.mu),
            "x/h": p.x / d.h,
            "y/h": p.y / d.h,
            "T/T0": float(temperature_ratio(p.M, g)),
            "p/p0": float(pressure_ratio(p.M, g)),
            "rho/rho0": float(density_ratio(p.M, g)),
        }
        if reservoir is not None:
            rho0 = reservoir.p0 / (d.gas.R * reservoir.T0)
            r.update(
                {"T_K": r["T/T0"] * reservoir.T0, "p_Pa": r["p/p0"] * reservoir.p0, "rho_kg_m3": r["rho/rho0"] * rho0}
            )
        rows.append(r)
    return rows


def print_point_table(d: NozzleDesign) -> None:
    """Table in the format of Anderson's Table 11.1 (plus position and ratios)."""
    print(
        f"\n{'Point':>6} {'kind':<8} {'K-':>8} {'K+':>8} {'theta':>8} {'nu':>8} {'M':>7} {'mu':>7}"
        f" {'x/h':>8} {'y/h':>7} {'p/p0':>7} {'T/T0':>6} {'rho/rho0':>8}"
    )
    print(f"{'':>6} {'':<8} {'[deg]':>8} {'[deg]':>8} {'[deg]':>8} {'[deg]':>8} {'':>7} {'[deg]':>7}")
    for r in point_records(d):
        print(
            f"{r['point']:>6} {r['kind']:<8} {r['K-_deg']:8.3f} {r['K+_deg']:8.3f} {r['theta_deg']:8.3f}"
            f" {r['nu_deg']:8.3f} {r['M']:7.4f} {r['mu_deg']:7.3f} {r['x/h']:8.4f} {r['y/h']:7.4f}"
            f" {r['p/p0']:7.4f} {r['T/T0']:6.4f} {r['rho/rho0']:8.4f}"
        )


def print_wall_table(d: NozzleDesign) -> None:
    print(f"\nWall contour ({d.wall_method} construction; point 'a' = corner, state just downstream of it)")
    print(f"{'Point':>6} {'x/h':>9} {'y/h':>9} {'theta_w[deg]':>13} {'M':>8} {'p/p0':>8}")
    for p in d.wall:
        print(
            f"{p.label:>6} {p.x / d.h:9.4f} {p.y / d.h:9.4f} {math.degrees(p.theta):13.4f} {p.M:8.4f}"
            f" {float(pressure_ratio(p.M, d.gas.gamma)):8.4f}"
        )


def save_points_csv(d: NozzleDesign, path: str, reservoir: Reservoir | None = None) -> None:
    rows = point_records(d, reservoir)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def save_contour_csv(d: NozzleDesign, path: str, smooth_points: int | None = None) -> None:
    """Upper wall. smooth_points=None -> MOC wall points (with wall angle and
    Mach number); an integer -> that many points of the smooth spline contour."""
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        if smooth_points is None:
            w.writerow(["x", "y", "theta_w_deg", "M"])
            for p in d.wall:
                w.writerow([f"{p.x:.8f}", f"{p.y:.8f}", f"{math.degrees(p.theta):.6f}", f"{p.M:.6f}"])
        else:
            xs, ys = d.smooth_contour(smooth_points)
            w.writerow(["x", "y"])
            for x, y in zip(xs, ys):
                w.writerow([f"{x:.8f}", f"{y:.8f}"])


def physical_summary(d: NozzleDesign, reservoir: Reservoir) -> dict:
    """Throat and exit conditions and mass flow per unit span (full nozzle,
    height 2h). Here h must be in metres."""
    g, R = d.gas.gamma, d.gas.R
    p0, T0 = reservoir.p0, reservoir.T0
    rho0 = p0 / (R * T0)
    out = {"rho0": rho0, "a0": math.sqrt(g * R * T0)}
    for name, M in (("throat", 1.0), ("exit", d.Me_design)):
        T = T0 * float(temperature_ratio(M, g))
        out[name] = {
            "M": M,
            "T": T,
            "p": p0 * float(pressure_ratio(M, g)),
            "rho": rho0 * float(density_ratio(M, g)),
            "V": M * math.sqrt(g * R * T),
        }
    out["mdot_per_span"] = out["throat"]["rho"] * out["throat"]["V"] * 2.0 * d.h
    return out


def print_summary(d: NozzleDesign, reservoir: Reservoir | None = None) -> None:
    deg = math.degrees
    print("\n" + "=" * 72)
    print(f" MINIMUM-LENGTH NOZZLE  -  Me = {d.Me_design:.4f}, gamma = {d.gas.gamma}, N = {d.N}")
    print(
        f" fan spacing = {d.fan_spacing}, design wall = {d.wall_method}"
        + (", Anderson convention for point 1" if d.anderson_convention else "")
    )
    print("=" * 72)
    print(f" Exit Prandtl-Meyer angle      nu_e        = {deg(d.nu_e):9.4f} deg")
    print(f" Maximum wall angle            theta_max   = {deg(d.theta_max):9.4f} deg")
    print(f" Isentropic area ratio         A/A*        = {d.area_ratio_isentropic:9.5f}")
    for m in ("massflow", "geometric"):
        tag = "design" if m == d.wall_method else "check "
        print(
            f" y_e/h, {m:<9s} wall ({tag}) = {d.area_ratio_moc(m):9.5f}"
            f"   error = {100 * d.area_ratio_error(m):+8.4f} %   L/h = {d._wall(m)[-1].x / d.h:8.4f}"
        )
    print(f" Max |y_geometric - y_massflow| / h        = {d.wall_difference():9.5f}")
    if reservoir is not None:
        s = physical_summary(d, reservoir)
        print("-" * 72)
        print(
            f" Reservoir: p0 = {reservoir.p0 / 1e3:.2f} kPa, T0 = {reservoir.T0:.2f} K, "
            f"rho0 = {s['rho0']:.4f} kg/m^3   (h = {d.h * 1e3:.3f} mm)"
        )
        for name in ("throat", "exit"):
            q = s[name]
            print(
                f" {name:<6s}: M = {q['M']:.4f}  p = {q['p'] / 1e3:9.3f} kPa  T = {q['T']:8.2f} K"
                f"  rho = {q['rho']:8.4f} kg/m^3  V = {q['V']:8.2f} m/s"
            )
        print(
            f" Throat height 2h = {2e3 * d.h:.3f} mm, exit height = {2e3 * d.exit_height:.3f} mm,"
            f" length = {1e3 * d.length:.3f} mm"
        )
        print(f" Mass flow per unit span = {s['mdot_per_span']:.4f} kg/(s m)")
    print("=" * 72)


def print_convergence(study: dict) -> None:
    print("\nConvergence study (geometric-wall A/A* error, and gap between the two walls)")
    print(f"{'spacing':<12} {'N':>5} {'A/A* err [%]':>13} {'L/h geo':>9} {'L/h mass':>9} {'max gap/h':>10}")
    for s, r in study.items():
        for k in range(len(r["N"])):
            print(
                f"{s:<12} {r['N'][k]:5d} {100 * r['err_geometric'][k]:+13.4f} {r['L_geometric'][k]:9.4f}"
                f" {r['L_massflow'][k]:9.4f} {r['wall_difference'][k]:10.5f}"
            )
