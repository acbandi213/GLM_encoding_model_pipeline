"""
prestim
=======
Pre-stimulus context ramping analysis (AVC task).

Modules
-------
build_stim_locked_cache
    One-time extraction of stimulus-onset-locked activity windows that span the
    trial boundary (the pre-stimulus period lives in the previous trial's ITI).
prestim_analysis
    Importable helpers for loading the cache, joining GLM-derived neuron labels,
    and computing per-neuron / population pre-stimulus measures.
"""

FRAME_RATE = 15.0  # Hz — verified from suite2p ops['fs']; see build_stim_locked_cache

__all__ = ['FRAME_RATE']
