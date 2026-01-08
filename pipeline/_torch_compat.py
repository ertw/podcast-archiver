# pipeline/_torch_compat.py
"""
PyTorch 2.6 compatibility workaround.

PyTorch 2.6 changed the default value of `weights_only` from False to True
in torch.load(). This breaks loading PyAnnote/WhisperX models which use
omegaconf and other classes not in the safe globals list.

This module patches torch.load to force weights_only=False, which is safe
for trusted model sources like HuggingFace.

IMPORTANT: This module must be imported before any other modules that use torch.load.
"""
import torch

_original_torch_load = torch.load
_patched = False


def _patched_torch_load(*args, **kwargs):
    """Wrapper that forces weights_only=False for compatibility."""
    # Always force weights_only=False for PyAnnote/WhisperX model loading
    kwargs["weights_only"] = False
    return _original_torch_load(*args, **kwargs)


def apply_patch():
    """Apply the torch.load patch if not already applied."""
    global _patched
    if not _patched:
        torch.load = _patched_torch_load
        _patched = True


# Apply patch on import
apply_patch()
