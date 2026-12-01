"""Canonical TM metadata remains usable without the optional device runtime."""

from decimal import Decimal
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from optimization.gpu.decimal import _tm_decimal_metadata, _tm_modifier_masks
from optimization.gpu.model import TRAILING_MARTINGALE_MULTICOIN_PARAM_KEYS as KEYS


def test_decimal_metadata_preserves_authored_near_half_values_without_torch():
    subprocess.run(
        [sys.executable, "-c", """
import sys
sys.modules['torch'] = None
from optimization.gpu.decimal import _tm_decimal_metadata
values = _tm_decimal_metadata([1.15, 1.15 - 1e-12, 1.15 + 1e-12])
assert len({tuple(row) for row in values}) == 3
"""],
        check=True,
        env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[2] / "src")},
    )


def test_decimal_metadata_finite_limb_roundtrip_and_overflow_sentinel():
    values = [1.15, 1.15 - 1e-12, 1.15 + 1e-12, -0.044, 0.0]
    metadata = _tm_decimal_metadata(values)
    assert np.isfinite(metadata).all()
    for original, (low, middle, high, encoded) in zip(values, metadata):
        coefficient = int(low) | int(middle) << 20 | int(high) << 40
        negative = 512 <= encoded < 1536
        exponent = int(encoded) - (1024 if negative else 0)
        actual = Decimal(-coefficient if negative else coefficient).scaleb(exponent)
        assert actual == Decimal(str(original))
    assert _tm_decimal_metadata([1e-100, 1e100])[:, 3].tolist() == [2048, 2048]


def test_modifier_masks_distinguish_pinned_zero_inheritance_and_underflow():
    global_values = np.zeros((1, len(KEYS)), dtype=np.float64)
    global_values[0, KEYS.index("entry_threshold_exposure_ratio_slope")] = 0.25
    global_values[0, KEYS.index("entry_threshold_log_range_1h_slope")] = 1e-100
    inherited = np.full_like(global_values, np.nan)
    pinned = inherited.copy()
    pinned[0, KEYS.index("entry_threshold_exposure_ratio_slope")] = 0.0
    pinned[0, KEYS.index("entry_threshold_log_range_1h_slope")] = 0.0
    tiny_pin = pinned.copy()
    tiny_pin[0, KEYS.index("entry_threshold_log_range_1m_slope")] = 1e-100
    global_mask = int(_tm_modifier_masks(global_values, KEYS)[0, 0])
    assert global_mask == 3
    encoded = _tm_modifier_masks(np.concatenate((inherited, pinned, tiny_pin)), KEYS,
                                 overrides=True)[:, 0].astype(int)
    assert encoded.tolist() == [0, 3, 39]
    effective = [(global_mask & ~(value & 7)) | (value >> 3) for value in encoded]
    assert effective == [3, 0, 4]


def test_sub_ulp_compound_retracements_decline_the_bounded_metadata_domain():
    # These authored operands distinguish a fused-f64 cancellation boundary,
    # but require exponent -19, outside the GPU proof contract.
    values = [.0037499999999999994, .0006772903105311638]
    assert all(Decimal(str(value)).as_tuple().exponent == -19 for value in values)
    assert _tm_decimal_metadata(values)[:, 3].tolist() == [2048, 2048]


def test_zero_base_retracement_slope_survives_candidate_and_override_packing():
    from optimization.gpu.decimal import _pack_tm_parameter_matrix, _preserve_tm_branch_signs

    raw = np.zeros((1, 2, len(KEYS)))
    for side, key in enumerate(("entry_retracement_log_range_1m_slope", "close_retracement_log_range_1h_slope")):
        raw[0, side, KEYS.index(key)] = 1e-100
    actual = _pack_tm_parameter_matrix(raw.reshape(1, -1), KEYS, sides=2).reshape(1, 2, -1)
    pins = raw.copy()
    pins[:, :, KEYS.index("entry_threshold_base_fraction")] = np.nan
    packed_pins = pins.astype(np.float32)
    _preserve_tm_branch_signs(packed_pins, pins, KEYS)
    assert np.isnan(packed_pins[..., KEYS.index("entry_threshold_base_fraction")]).all()
    for side, (leg, horizon) in enumerate((("entry", "1m"), ("close", "1h"))):
        slope = KEYS.index(f"{leg}_retracement_log_range_{horizon}_slope")
        assert actual[0, side, KEYS.index(f"{leg}_retracement_base_fraction")] == 0.0
        assert actual[0, side, slope] == packed_pins[0, side, slope] == np.finfo(np.float32).tiny
    assert actual[0, :, -4:].tolist() == [[0, 4, 0, 0], [0, 0, 0, 1]]


def test_tiny_threshold_bases_and_ea_offset_branch_signs_survive_float32_packing():
    from optimization.gpu.decimal import (
        _pack_tm_parameter_matrix,
        _preserve_ea_branch_signs,
    )
    from optimization.gpu.model import EMA_ANCHOR_MULTICOIN_PARAM_KEYS

    tm_raw = np.zeros((1, 2, len(KEYS)), dtype=np.float64)
    tm_raw[0, 0, KEYS.index("entry_threshold_base_fraction")] = 1e-50
    tm_raw[0, 1, KEYS.index("close_threshold_base_fraction")] = 1e-50
    tm_packed = _pack_tm_parameter_matrix(tm_raw.reshape(1, -1), KEYS, sides=2).reshape(1, 2, -1)
    assert tm_packed[0, 0, KEYS.index("entry_threshold_base_fraction")] == np.finfo(np.float32).tiny
    assert tm_packed[0, 1, KEYS.index("close_threshold_base_fraction")] == np.finfo(np.float32).tiny

    ea_keys = EMA_ANCHOR_MULTICOIN_PARAM_KEYS
    ea_raw = np.zeros((1, len(ea_keys)), dtype=np.float64)
    for key in ("offset_base_fraction", "offset_log_range_1h_slope", "offset_log_range_1m_slope"):
        ea_raw[0, ea_keys.index(key)] = 1e-50
    ea_packed = ea_raw.astype(np.float32)
    _preserve_ea_branch_signs(ea_packed, ea_raw, ea_keys)
    for key in ("offset_base_fraction", "offset_log_range_1h_slope", "offset_log_range_1m_slope"):
        assert ea_packed[0, ea_keys.index(key)] == np.finfo(np.float32).tiny
