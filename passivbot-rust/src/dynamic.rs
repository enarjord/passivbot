#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct DynamicDistanceInputs {
    pub log_range_ema_1m: f64,
    pub log_range_ema_1h: f64,
    pub log_range_1m_slope: f64,
    pub log_range_1h_slope: f64,
    pub wallet_exposure_ratio: f64,
    pub exposure_ratio_slope: f64,
    pub base: f64,
}

pub fn calc_dynamic_distance(inputs: DynamicDistanceInputs) -> f64 {
    checked_dynamic_distance(inputs).expect("non-finite distance")
}

pub(crate) fn checked_dynamic_distance(inputs: DynamicDistanceInputs) -> Option<f64> {
    let we_term = inputs.wallet_exposure_ratio * inputs.exposure_ratio_slope;
    let vol_term = inputs.log_range_ema_1h * inputs.log_range_1h_slope
        + inputs.log_range_ema_1m * inputs.log_range_1m_slope;
    let adjustment = vol_term + we_term;
    let distance = inputs.base + adjustment.max(0.0);
    (adjustment.is_finite() && distance.is_finite()).then_some(distance)
}

/// True only when a zero-base distance collapses to <= 0 because every active
/// positive volatility slope sees a flat (<= 0) log-range EMA, not when a
/// positive volatility reading is offset by a negative sibling slope.
#[inline]
pub fn is_flat_volatility_zero_distance(
    base: f64,
    distance: f64,
    slope_1h: f64,
    slope_1m: f64,
    log_range_ema_1h: f64,
    log_range_ema_1m: f64,
) -> bool {
    let pos_1h = slope_1h > 0.0;
    let pos_1m = slope_1m > 0.0;
    base <= 0.0
        && distance <= 0.0
        && (pos_1h || pos_1m)
        && (!pos_1h || log_range_ema_1h <= 0.0)
        && (!pos_1m || log_range_ema_1m <= 0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn migrated_slopes_preserve_mixed_sign_adjustments() {
        for base in [0.001, 0.125] {
            for hour_weight in [-3.0, 0.0, 4.0] {
                for minute_weight in [-2.0, 5.0] {
                    let old = base
                        * (1.0_f64 + hour_weight * 0.08 + minute_weight * 0.01 - 0.12).max(1.0);
                    let distance = calc_dynamic_distance(DynamicDistanceInputs {
                        base,
                        log_range_ema_1h: 0.08,
                        log_range_ema_1m: 0.01,
                        log_range_1h_slope: base * hour_weight,
                        log_range_1m_slope: base * minute_weight,
                        exposure_ratio_slope: -base * 0.2,
                        wallet_exposure_ratio: 0.6,
                    });
                    assert!((distance - old).abs() < 1e-14);
                }
            }
        }
    }

    #[test]
    fn flat_volatility_zero_distance_distinguishes_flat_from_signed_cancellation() {
        assert!(is_flat_volatility_zero_distance(0.0, 0.0, 1.0, 0.0, 0.0, 0.0));
        assert!(is_flat_volatility_zero_distance(0.0, 0.0, 1.0, 2.0, 0.0, 0.0));
        // Positive 1h range cancelled by negative 1m slope is a moving market, not flat.
        assert!(!is_flat_volatility_zero_distance(0.0, 0.0, 1.0, -2.0, 0.01, 0.01));
        assert!(!is_flat_volatility_zero_distance(0.0, 0.0, 1.0, 0.0, 0.01, 0.0));
        // Positive base or positive distance never defers.
        assert!(!is_flat_volatility_zero_distance(1e-4, 1e-4, 1.0, 0.0, 0.0, 0.0));
        assert!(!is_flat_volatility_zero_distance(0.0, 0.05, 1.0, 0.0, 0.0, 0.0));
    }
}
