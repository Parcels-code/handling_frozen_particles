"""Combined detection and correction kernels for native RK2 and RK4 advection."""

from freeze_detector import FreezeDetector

from freeze_handler.freeze_handler_rk2 import FreezeHandler as FreezeHandlerRK2
from freeze_handler.freeze_handler_rk4 import FreezeHandler as FreezeHandlerRK4


def HandleFrozenParticlesRK2(particles, fieldset):
    """Detect and correct non-wet endpoints after AdvectionRK2_3D."""
    FreezeDetector(particles, fieldset)
    FreezeHandlerRK2(particles, fieldset)


def HandleFrozenParticlesRK4(particles, fieldset):
    """Detect and correct non-wet endpoints after AdvectionRK4_3D."""
    FreezeDetector(particles, fieldset)
    FreezeHandlerRK4(particles, fieldset)
