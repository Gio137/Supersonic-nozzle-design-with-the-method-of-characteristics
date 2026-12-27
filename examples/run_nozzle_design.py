"""
run_nozzle_design.py
====================
Design of the divergent part of a De Laval nozzle with the method of
characteristics (minimum-length nozzle, 2D planar).

Edit the INPUT section, or override the main inputs from the command line:
    python examples/run_nozzle_design.py
    python examples/run_nozzle_design.py --Me 3.0 --N 50 --no-show
Tables are printed in the terminal; CSV files, figures and the animation go
to ./results/ (or the folder given with --out).
"""

import argparse
import os

import matplotlib

# =============================================================================
# 1) INPUT
# =============================================================================
GAMMA = 1.4  # ratio of specific heats [-]
R_GAS = 287.05  # specific gas constant [J/(kg K)]  (air)
ME = 2.4  # design exit Mach number [-]
H = 0.01  # throat half-height [m]
P0 = 1.0e6  # stagnation pressure [Pa]
T0 = 300.0  # stagnation temperature [K]

N = 30  # number of C- characteristics in the corner fan
FAN_SPACING = "power"  # 'equal' | 'small-first' | 'uniform-M' | 'power'
FAN_POWER = 2.0  # exponent for 'power': theta_i = theta_max (i/N)^p
WALL_METHOD = "massflow"  # 'massflow' or 'geometric' (the other one is the check)

N_STEP = 7  # small net printed / animated step by step (Anderson used 7)
STEP_FAN_SPACING = "small-first"  # spacing of that small net: Anderson-like, easy to read
MAKE_ANIMATION = True  # step-by-step GIF of the construction (N_STEP lines)
RUN_CONVERGENCE = True  # accuracy vs N for the four fan spacings
CONVERGENCE_N = (4, 8, 16, 32, 64, 128)
SHOW_FIGURES = True  # open the figure windows at the end
OUT_DIR = "results"


def parse_args():
    p = argparse.ArgumentParser(description="Minimum-length nozzle design with the method of characteristics")
    p.add_argument("--Me", type=float, default=ME, help="design exit Mach number")
    p.add_argument("--N", type=int, default=N, help="number of characteristics in the corner fan")
    p.add_argument("--gamma", type=float, default=GAMMA, help="ratio of specific heats")
    p.add_argument("--spacing", default=FAN_SPACING, choices=("equal", "small-first", "uniform-M", "power"))
    p.add_argument("--wall", default=WALL_METHOD, choices=("massflow", "geometric"))
    p.add_argument("--out", default=OUT_DIR, help="output folder")
    p.add_argument("--no-show", action="store_true", help="save figures without opening windows")
    p.add_argument("--no-animation", action="store_true", help="skip the GIF")
    return p.parse_args()


def main():
    args = parse_args()
    show = SHOW_FIGURES and not args.no_show
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    import moc_nozzle as moc
    from moc_nozzle import plots

    os.makedirs(args.out, exist_ok=True)
    gas = moc.Gas(args.gamma, R_GAS)
    reservoir = moc.Reservoir(P0, T0)

    def out(name):
        return os.path.join(args.out, name)

    # -------------------------------------------------------------------------
    # 2) STEP BY STEP: a small net, every unit process printed as it happens
    # -------------------------------------------------------------------------
    small = moc.design_nozzle(
        args.Me, gas, N=N_STEP, h=H, fan_spacing=STEP_FAN_SPACING, wall_method=args.wall, verbose=True
    )
    moc.print_point_table(small)

    # -------------------------------------------------------------------------
    # 3) THE DESIGN
    # -------------------------------------------------------------------------
    d = moc.design_nozzle(
        args.Me, gas, N=args.N, h=H, fan_spacing=args.spacing, fan_power=FAN_POWER, wall_method=args.wall
    )
    moc.print_summary(d, reservoir)
    moc.print_wall_table(d)
    moc.save_points_csv(d, out("moc_points.csv"), reservoir)
    moc.save_contour_csv(d, out("nozzle_contour.csv"))  # MOC wall points
    moc.save_contour_csv(d, out("nozzle_contour_smooth.csv"), smooth_points=400)  # for CAD
    print(f"\nCSV files written to {args.out}/")

    # -------------------------------------------------------------------------
    # 4) FIGURES
    # -------------------------------------------------------------------------
    figures = {
        "net_step_by_step.png": plots.plot_net(small),  # numbered, small N
        "net.png": plots.plot_net(d),
        "fields.png": plots.plot_fields(d, reservoir),
        "distributions.png": plots.plot_distributions(d, reservoir),
        "wall.png": plots.plot_wall(d),
    }

    # -------------------------------------------------------------------------
    # 5) CONVERGENCE STUDY
    # -------------------------------------------------------------------------
    if RUN_CONVERGENCE:
        study = moc.convergence_study(args.Me, gas, CONVERGENCE_N, fan_power=FAN_POWER)
        moc.print_convergence(study)
        figures["convergence.png"] = plots.plot_convergence(study)

    for name, fig in figures.items():
        fig.savefig(out(name))
    print(f"Figures written to {args.out}/: {', '.join(figures)}")

    # -------------------------------------------------------------------------
    # 6) STEP-BY-STEP ANIMATION
    # -------------------------------------------------------------------------
    anim = None
    if MAKE_ANIMATION and not args.no_animation:
        anim = plots.animate_construction(small, path=out("construction.gif"))
        print(f"Animation written to {args.out}/construction.gif")

    if show:
        plt.show()
    return d, anim


if __name__ == "__main__":
    main()
