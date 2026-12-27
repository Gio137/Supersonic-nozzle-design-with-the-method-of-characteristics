"""
moc_nozzle - supersonic nozzle design with the method of characteristics.

Minimum-length nozzle (sharp-edged throat), 2D planar, steady, inviscid,
irrotational flow of a calorically perfect gas.

    >>> import moc_nozzle as moc
    >>> d = moc.design_nozzle(Me=2.4, N=30)
    >>> round(d.area_ratio_moc(), 4)
    2.4031

Plots live in moc_nozzle.plots (imported separately, so the solver does not
need matplotlib).
"""

from .design import (
    FAN_SPACINGS,
    NozzleDesign,
    axis_distribution,
    convergence_study,
    design_nozzle,
    fan_angles,
    quasi_1d_distribution,
    wall_distribution,
)
from .gasdynamics import (
    Gas,
    Reservoir,
    area_ratio,
    density_ratio,
    inverse_prandtl_meyer,
    mach_angle,
    mach_from_area_ratio,
    mass_flux_ratio,
    nu_max,
    prandtl_meyer,
    pressure_ratio,
    temperature_ratio,
)
from .reporting import (
    physical_summary,
    point_records,
    print_convergence,
    print_point_table,
    print_summary,
    print_wall_table,
    save_contour_csv,
    save_points_csv,
)
from .unit_processes import (
    FlowPoint,
    axis_point,
    cplus_mass_flow,
    interior_point,
    wall_point_geometric,
    wall_point_massflow,
)

__version__ = "1.0.0"

__all__ = [
    "FAN_SPACINGS",
    "FlowPoint",
    "Gas",
    "NozzleDesign",
    "Reservoir",
    "__version__",
    "area_ratio",
    "axis_distribution",
    "axis_point",
    "convergence_study",
    "cplus_mass_flow",
    "density_ratio",
    "design_nozzle",
    "fan_angles",
    "interior_point",
    "inverse_prandtl_meyer",
    "mach_angle",
    "mach_from_area_ratio",
    "mass_flux_ratio",
    "nu_max",
    "physical_summary",
    "point_records",
    "prandtl_meyer",
    "pressure_ratio",
    "print_convergence",
    "print_point_table",
    "print_summary",
    "print_wall_table",
    "quasi_1d_distribution",
    "save_contour_csv",
    "save_points_csv",
    "temperature_ratio",
    "wall_distribution",
    "wall_point_geometric",
    "wall_point_massflow",
]
