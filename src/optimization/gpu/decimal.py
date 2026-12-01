"""Original-precision TM decimal operands for the private shader ABI.

This module deliberately needs no PyTorch or device runtime.
"""

from __future__ import annotations

import numpy as np



# Private shader ABI metadata follows the public candidate/override columns.
_TM_DECIMAL_KEYS = ("entry_reentry_qty_multiplier", "entry_threshold_base_fraction",
                    "entry_retracement_base_fraction", "close_threshold_base_fraction",
                    "close_retracement_base_fraction")
_TM_DECIMAL_VALUE_WORDS = 4 * len(_TM_DECIMAL_KEYS)
_TM_DECIMAL_WORDS = _TM_DECIMAL_VALUE_WORDS + 4
_TM_DECIMAL_MODIFIER_GROUPS = tuple(
    tuple(prefix + "_" + suffix for suffix in suffixes)
    for prefix, suffixes in (
        ("entry_threshold", ("exposure_ratio_slope", "log_range_1h_slope", "log_range_1m_slope")),
        ("entry_retracement", ("exposure_ratio_slope", "log_range_1h_slope", "log_range_1m_slope")),
        ("close_threshold", ("exposure_ratio_slope", "log_range_1h_slope", "log_range_1m_slope")),
        ("close_retracement", ("log_range_1h_slope", "log_range_1m_slope")),
    )
)

# Preserve signed branch controls in the public float32 columns. The
# independent metadata masks below still use the authored float64 values.
_TM_BRANCH_KEYS = (
    "entry_threshold_base_fraction", "close_threshold_base_fraction",
    "entry_retracement_base_fraction", "close_retracement_base_fraction",
    *_TM_DECIMAL_MODIFIER_GROUPS[1], *_TM_DECIMAL_MODIFIER_GROUPS[3],
    "entry_threshold_log_range_1h_slope", "entry_threshold_log_range_1m_slope",
    "close_threshold_exposure_ratio_slope",
)
_EA_BRANCH_KEYS = (
    "offset_base_fraction",
    "offset_log_range_1h_slope",
    "offset_log_range_1m_slope",
)


def _preserve_branch_signs(packed, originals, keys, branch_keys):
    for key in branch_keys:
        if key not in keys:
            continue
        column = keys.index(key)
        values = originals[..., column]
        lost = np.isfinite(values) & (values != 0.0) & (packed[..., column] == 0.0)
        packed[..., column][lost] = np.copysign(np.finfo(np.float32).tiny, values[lost])


def _preserve_tm_branch_signs(packed, originals, keys):
    _preserve_branch_signs(packed, originals, keys, _TM_BRANCH_KEYS)


def _preserve_ea_branch_signs(packed, originals, keys):
    _preserve_branch_signs(packed, originals, keys, _EA_BRANCH_KEYS)


def _tm_modifier_masks(originals, keys, *, overrides=False):
    masks = []
    for group in _TM_DECIMAL_MODIFIER_GROUPS:
        values = originals[..., [keys.index(key) for key in group]]
        bits = 1 << np.arange(len(group), dtype=np.uint32)
        present = np.isfinite(values)
        nonzero = np.sum((present & (values != 0.0)) * bits, axis=-1)
        # Low three bits identify explicit pins; next three preserve their
        # original nonzero values, including values lost in float32 conversion.
        masks.append(np.sum(present * bits, axis=-1) + (nonzero << 3)
                     if overrides else nonzero)
    return np.stack(masks, axis=-1).astype(np.float32)


def _tm_decimal_metadata(values):
    import passivbot_rust

    flat = np.asarray(values, dtype=np.float64)
    metadata = passivbot_rust.gpu_decimal_metadata_array_py(flat.reshape(-1))
    return metadata.reshape(*flat.shape, 4)


def _pack_tm_parameter_matrix(
    params: np.ndarray, keys: tuple[str, ...], *, sides: int
) -> np.ndarray:
    """Pack TM rows while preserving each candidate's retracement mode sign."""

    matrix = np.ascontiguousarray(params, dtype=np.float32)
    side_width = len(keys)
    public = matrix.reshape(len(matrix), sides, side_width)
    originals = np.asarray(params, dtype=np.float64).reshape(len(matrix), sides, side_width)
    _preserve_tm_branch_signs(public, originals, keys)
    columns = [keys.index(key) for key in _TM_DECIMAL_KEYS]
    metadata = _tm_decimal_metadata(originals[:, :, columns]).reshape(len(matrix), sides, _TM_DECIMAL_VALUE_WORDS)
    flags = _tm_modifier_masks(originals, keys)
    return np.ascontiguousarray(np.concatenate((public, metadata, flags), axis=2).reshape(len(matrix), sides * (side_width + _TM_DECIMAL_WORDS)))
