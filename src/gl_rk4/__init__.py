"""gl_rk4: Gaussian time-dependent Ginzburg-Landau dynamics of coupled order parameters.

Reproduces the Supplemental Material of a manuscript in preparation.
"""

from .dynamics import GaussianDynamics, MomentumGrid, State, TemperatureQuench, Trajectory, rk4_step
from .model import LandauModel

__all__ = ["GaussianDynamics", "LandauModel", "MomentumGrid", "State", "TemperatureQuench", "Trajectory", "rk4_step"]
__version__ = "1.0.0"
