"""
Gas model, Prandtl-Meyer function and isentropic relations
for a calorically perfect gas.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq


# =============================================================================
# 1) GAS MODEL AND ISENTROPIC RELATIONS
# =============================================================================
@dataclass(frozen=True)
class Gas:
    """Calorically perfect gas."""

    gamma: float = 1.4  # ratio of specific heats [-]
    R: float = 287.05  # specific gas constant [J/(kg K)]


@dataclass(frozen=True)
class Reservoir:
    """Stagnation (chamber / settling chamber) conditions."""

    p0: float = 1.0e6  # stagnation pressure [Pa]
    T0: float = 300.0  # stagnation temperature [K]


def prandtl_meyer(M, gamma: float):
    """Prandtl-Meyer function nu(M) [rad], valid for M >= 1 (scalar or array)."""
    M = np.asarray(M, dtype=float)
    k = (gamma + 1.0) / (gamma - 1.0)
    s = np.sqrt(np.maximum(M**2 - 1.0, 0.0))
    nu = np.sqrt(k) * np.arctan(s / np.sqrt(k)) - np.arctan(s)
    return float(nu) if nu.ndim == 0 else nu


def _pm_scalar(M: float, gamma: float) -> float:
    """Fast scalar version of prandtl_meyer (used inside the root finder)."""
    k = (gamma + 1.0) / (gamma - 1.0)
    s = math.sqrt(max(M * M - 1.0, 0.0))
    return math.sqrt(k) * math.atan(s / math.sqrt(k)) - math.atan(s)


def nu_max(gamma: float) -> float:
    """Upper limit of the Prandtl-Meyer function (M -> infinity) [rad]."""
    return 0.5 * math.pi * (math.sqrt((gamma + 1.0) / (gamma - 1.0)) - 1.0)


def inverse_prandtl_meyer(nu: float, gamma: float) -> float:
    """Mach number M such that nu(M) = nu. nu(M) is monotonic, so a bracketed
    root finder (Brent) is robust."""
    if nu <= 0.0:
        return 1.0
    if nu >= nu_max(gamma):
        raise ValueError(f"nu = {math.degrees(nu):.3f} deg exceeds nu_max for gamma = {gamma}")
    M_hi = 2.0
    while _pm_scalar(M_hi, gamma) < nu:  # grow the bracket until it contains the root
        M_hi *= 2.0
    return brentq(lambda M: _pm_scalar(M, gamma) - nu, 1.0, M_hi, xtol=1e-14, rtol=1e-14)


def mach_angle(M: float) -> float:
    """Mach angle mu = asin(1/M) [rad]."""
    return math.asin(1.0 / M)


def temperature_ratio(M, gamma: float):
    """T / T0."""
    return 1.0 / (1.0 + 0.5 * (gamma - 1.0) * np.asarray(M, dtype=float) ** 2)


def pressure_ratio(M, gamma: float):
    """p / p0."""
    return temperature_ratio(M, gamma) ** (gamma / (gamma - 1.0))


def density_ratio(M, gamma: float):
    """rho / rho0."""
    return temperature_ratio(M, gamma) ** (1.0 / (gamma - 1.0))


def area_ratio(M, gamma: float):
    """Isentropic area-Mach relation A / A*."""
    M = np.asarray(M, dtype=float)
    return (1.0 / M) * ((2.0 / (gamma + 1.0)) * (1.0 + 0.5 * (gamma - 1.0) * M**2)) ** (
        (gamma + 1.0) / (2.0 * (gamma - 1.0))
    )


def mass_flux_ratio(M, gamma: float):
    """Non-dimensional mass flux rho*V / (rho* a*) = A*/A (equals 1 at M = 1)."""
    return 1.0 / area_ratio(M, gamma)


def mach_from_area_ratio(AR: float, gamma: float, supersonic: bool = True) -> float:
    """Inverse of the area-Mach relation (supersonic or subsonic branch)."""
    if AR < 1.0 - 1e-12:
        raise ValueError("A/A* must be >= 1")
    if AR <= 1.0 + 1e-14:
        return 1.0

    def f(M):
        return float(area_ratio(M, gamma)) - AR

    if supersonic:
        M_hi = 2.0
        while f(M_hi) < 0.0:
            M_hi *= 2.0
        return brentq(f, 1.0, M_hi, xtol=1e-13)
    return brentq(f, 1e-9, 1.0, xtol=1e-13)
