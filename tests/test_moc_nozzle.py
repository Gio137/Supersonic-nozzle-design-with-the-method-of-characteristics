"""
Validation tests for the moc_nozzle package.  Run from the repository root:
    python -m pytest
"""

import math

import numpy as np

import moc_nozzle as moc

GAS = moc.Gas(1.4)

# Anderson, Modern Compressible Flow, Table 11.1 (Example 11.1, Me = 2.4):
# point -> (theta [deg], nu [deg], M). Wall points repeat the previous point.
ANDERSON_TABLE_11_1 = {
    1: (0.375, 0.375, 1.04),
    2: (3.375, 3.375, 1.19),
    3: (6.375, 6.375, 1.31),
    4: (9.375, 9.375, 1.41),
    5: (12.375, 12.375, 1.52),
    6: (15.375, 15.375, 1.62),
    7: (18.375, 18.375, 1.72),
    8: (18.375, 18.375, 1.72),
    9: (0, 6.75, 1.32),
    10: (3, 9.75, 1.43),
    11: (6, 12.75, 1.53),
    12: (9, 15.75, 1.63),
    13: (12, 18.75, 1.73),
    14: (15, 21.75, 1.84),
    15: (15, 21.75, 1.84),
    16: (0, 12.75, 1.53),
    17: (3, 15.75, 1.63),
    18: (6, 18.75, 1.73),
    19: (9, 21.75, 1.84),
    20: (12, 24.75, 1.94),
    21: (12, 24.75, 1.94),
    22: (0, 18.75, 1.73),
    23: (3, 21.75, 1.84),
    24: (6, 24.75, 1.94),
    25: (9, 27.75, 2.05),
    26: (9, 27.75, 2.05),
    27: (0, 24.75, 1.94),
    28: (3, 27.75, 2.05),
    29: (6, 30.75, 2.16),
    30: (6, 30.75, 2.16),
    31: (0, 30.75, 2.16),
    32: (3, 33.75, 2.28),
    33: (3, 33.75, 2.28),
    34: (0, 36.75, 2.40),
    35: (0, 36.75, 2.40),
}
ANDERSON_FAN_DEG = [0.375 + 3.0 * k for k in range(7)]  # 0.375 deg, then six 3-deg steps


def test_inverse_prandtl_meyer_roundtrip():
    for M in (1.001, 1.2, 2.0, 2.4, 5.0, 12.0):
        nu = moc.prandtl_meyer(M, GAS.gamma)
        assert abs(moc.inverse_prandtl_meyer(nu, GAS.gamma) - M) < 1e-9
    # textbook value: nu(2.4) = 36.75 deg (Anderson, Table A.5)
    assert abs(math.degrees(moc.prandtl_meyer(2.4, 1.4)) - 36.75) < 0.01


def test_anderson_table_11_1():
    """Same fan and same convention for point 1 as Example 11.1 -> every
    theta and nu of Table 11.1 is reproduced exactly, M to the 2 decimals."""
    d = moc.design_nozzle(2.4, GAS, fan_angles_deg=ANDERSON_FAN_DEG, anderson_convention=True, wall_method="geometric")
    assert [p.number for p in d.order] == list(range(1, 36))
    for p in d.order:
        theta, nu, M = ANDERSON_TABLE_11_1[p.number]
        assert abs(math.degrees(p.theta) - theta) < 1e-9, p.number
        assert abs(math.degrees(p.nu) - nu) < 1e-9, p.number
        assert abs(p.M - M) < 0.006, p.number


def test_consistent_axis_point_differs_from_anderson_by_K_plus_shift():
    """Without Anderson's convention point 1 has theta = 0 and nu = 0.75 deg,
    so the first C+ line carries K+ = -0.75 deg instead of 0."""
    d = moc.design_nozzle(2.4, GAS, fan_angles_deg=ANDERSON_FAN_DEG, wall_method="geometric")
    p1 = d.net[(1, 1)]
    assert abs(math.degrees(p1.theta)) < 1e-12
    assert abs(math.degrees(p1.nu) - 0.75) < 1e-9
    assert abs(math.degrees(d.wall[1].theta) - 18.0) < 1e-9


def test_equal_spacing_closed_form():
    """With equal steps the whole table is known by hand:
    theta(i, j) = (i - j) dtheta,  nu(i, j) = (i + j) dtheta."""
    N = 9
    d = moc.design_nozzle(2.4, GAS, N=N, fan_spacing="equal")
    dth = d.theta_max / N
    for (i, j), p in d.net.items():
        assert abs(p.theta - (i - j) * dth) < 1e-12
        assert abs(p.nu - (i + j) * dth) < 1e-12


def test_exit_mach_reached_on_axis():
    for spacing in moc.FAN_SPACINGS:
        d = moc.design_nozzle(2.4, GAS, N=12, fan_spacing=spacing)
        assert abs(d.Me_design - 2.4) < 1e-10
        assert abs(d.wall[-1].theta) < 1e-12  # parallel flow at the exit


def test_massflow_wall_gives_isentropic_area_ratio():
    for Me in (1.5, 2.4, 3.5):
        d = moc.design_nozzle(Me, GAS, N=10, wall_method="massflow")
        assert abs(d.area_ratio_error("massflow")) < 1e-10


def test_convergence_to_isentropic_area_ratio():
    """Geometric wall: the error must shrink with N and be small for N = 60."""
    errs = [
        abs(moc.design_nozzle(2.4, GAS, N=N, fan_spacing="equal").area_ratio_error("geometric"))
        for N in (8, 16, 32, 64)
    ]
    assert all(e2 < e1 for e1, e2 in zip(errs[:-1], errs[1:]))
    assert abs(moc.design_nozzle(2.4, GAS, N=60).area_ratio_error("geometric")) < 5e-4


def test_two_wall_constructions_agree():
    d = moc.design_nozzle(2.4, GAS, N=60)
    assert d.wall_difference() < 1e-3


def test_wall_shape():
    """x increasing, y increasing, wall angle decreasing from theta_max to 0."""
    d = moc.design_nozzle(2.4, GAS, N=40)
    x, y = d.wall_xy()
    th = np.array([p.theta for p in d.wall])
    assert np.all(np.diff(x) > 0) and np.all(np.diff(y) > 0)
    assert np.all(np.diff(th) < 0)
    assert abs(th[0] - d.theta_max) < 1e-12


def test_minimum_length_nozzle_length_converged():
    """Reference value from a fine net (N = 400, power spacing): L/h = 8.0873."""
    d = moc.design_nozzle(2.4, GAS, N=120)
    assert abs(d.length - 8.0873) < 5e-4


def test_plots_run(tmp_path):
    """Smoke test: every figure is produced without errors."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from moc_nozzle import plots

    d = moc.design_nozzle(2.4, GAS, N=7, h=0.01, fan_spacing="small-first")
    res = moc.Reservoir(1e6, 300.0)
    figs = [
        plots.plot_net(d),
        plots.plot_net(moc.design_nozzle(2.4, GAS, N=20)),
        plots.plot_fields(d, res),
        plots.plot_distributions(d, res),
        plots.plot_wall(d),
        plots.plot_convergence(moc.convergence_study(2.4, GAS, (4, 8), spacings=("equal", "power"))),
    ]
    for k, fig in enumerate(figs):
        fig.savefig(tmp_path / f"fig{k}.png")
    plt.close("all")


def test_csv_output(tmp_path):
    d = moc.design_nozzle(2.4, GAS, N=10)
    moc.save_points_csv(d, tmp_path / "points.csv", moc.Reservoir())
    moc.save_contour_csv(d, tmp_path / "wall.csv")
    moc.save_contour_csv(d, tmp_path / "wall_smooth.csv", smooth_points=50)
    assert len((tmp_path / "wall.csv").read_text().splitlines()) == d.N + 2
    assert len((tmp_path / "wall_smooth.csv").read_text().splitlines()) == 51
