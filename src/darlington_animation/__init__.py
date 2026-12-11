"""Load the Darlington MATLAB animation export."""

from .data import AnimationData, AnimationDataError, load_animation

__all__ = ["AnimationData", "AnimationDataError", "load_animation"]
