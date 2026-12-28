//! Exact ordered facts. A run starts at every discontinuity, including
//! off-grid observations. A gap costs one index entry, never padding.
use super::{reserve_history, trim_history};

#[derive(Clone, Debug, Default, PartialEq)]
pub(super) struct RetainedPrices {
    values: Vec<f64>,
    // (first timestamp, first index in values)
    runs: Vec<(i64, usize)>,
}

const MINUTE: i64 = 60_000;

impl RetainedPrices {
    pub(super) fn len(&self) -> usize {
        self.values.len()
    }

    pub(super) fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    pub(super) fn append_suffix(&mut self, suffix: &Self) {
        reserve_history(&mut self.values, suffix.len());
        // The first run may join the existing tail.
        reserve_history(&mut self.runs, suffix.runs.len());
        self.append(suffix.range(i64::MIN, i64::MAX));
    }

    // Only ordered, unique rows from a map, a merge, or a proven suffix.
    pub(super) fn append(&mut self, rows: impl Iterator<Item = (i64, f64)>) {
        let mut last = self
            .runs
            .last()
            .map(|&(first, offset)| first + (self.len() - offset - 1) as i64 * MINUTE);
        for (t, price) in rows {
            debug_assert!(last.is_none_or(|prev| prev < t));
            if last.and_then(|prev| prev.checked_add(MINUTE)) != Some(t) {
                self.runs.push((t, self.len()));
            }
            self.values.push(price);
            last = Some(t);
        }
    }

    pub(super) fn range(
        &self,
        start: i64,
        end: i64,
    ) -> impl DoubleEndedIterator<Item = (i64, f64)> + '_ {
        self.indices(start, end).map(|(t, i)| (t, self.values[i]))
    }

    pub(super) fn price(&self, index: usize) -> f64 {
        self.values[index]
    }

    // The timeline can carry this index just as it does for fills and
    // account reads, avoiding another search for every completed minute.
    pub(super) fn indices(
        &self,
        start: i64,
        end: i64,
    ) -> impl DoubleEndedIterator<Item = (i64, usize)> + '_ {
        let first = self
            .runs
            .partition_point(|&(t, _)| t <= start)
            .saturating_sub(1);
        let limit = self.runs.partition_point(|&(t, _)| t <= end);
        self.runs
            .iter()
            .enumerate()
            .take(limit)
            .skip(first)
            .flat_map(move |(i, &(t, offset))| {
                let next = self.runs.get(i + 1).map_or(self.len(), |&(_, index)| index);
                let skip = if t < start {
                    start.abs_diff(t).div_ceil(MINUTE as u64)
                } else {
                    0
                };
                let take = end.abs_diff(t) / MINUTE as u64 + 1;
                let len = (next - offset) as u64;
                (skip.min(len) as usize..take.min(len) as usize)
                    .map(move |j| (t + j as i64 * MINUTE, offset + j))
            })
    }

    /// Rebuild once on the cold path. Missing input keeps prior rows except
    /// inside the explicit invalidation interval. Incoming rows win ties.
    pub(super) fn merged(
        &self,
        incoming: impl Iterator<Item = (i64, f64)>,
        invalidate: Option<(i64, i64)>,
    ) -> Self {
        let mut old = self
            .range(i64::MIN, i64::MAX)
            .filter(|&(t, _)| invalidate.is_none_or(|(start, end)| t < start || t > end))
            .peekable();
        let mut incoming = incoming.peekable();
        let mut result = Self::default();
        result.append(std::iter::from_fn(|| match (old.peek(), incoming.peek()) {
            (Some((a, _)), Some((b, _))) if a == b => {
                old.next();
                incoming.next()
            }
            (Some((a, _)), Some((b, _))) if a < b => old.next(),
            (_, Some(_)) => incoming.next(),
            _ => old.next(),
        }));
        result.trim();
        result
    }

    pub(super) fn trim(&mut self) {
        trim_history(&mut self.values);
        trim_history(&mut self.runs);
    }

    #[cfg(test)]
    pub(super) fn assert_bounded_capacity(&self) {
        for (len, capacity) in [
            (self.values.len(), self.values.capacity()),
            (self.runs.len(), self.runs.capacity()),
        ] {
            assert!(
                capacity <= len + (len / 8).max(4),
                "{len} rows, {capacity} slots"
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    #[test]
    fn exact_ranges_across_gaps_off_grid_runs_and_extreme_clocks() {
        let times = [
            i64::MIN,
            i64::MIN + MINUTE,
            -1,
            0,
            MINUTE,
            3 * MINUTE,
            3 * MINUTE + 1,
            4 * MINUTE + 1,
            i64::MAX - MINUTE,
            i64::MAX,
        ];
        let reference: BTreeMap<_, _> = times
            .into_iter()
            .enumerate()
            .map(|(i, t)| (t, f64::from_bits(1.0f64.to_bits() + i as u64)))
            .collect();
        let mut prices = RetainedPrices::default();
        for (&t, &price) in &reference {
            let mut suffix = RetainedPrices::default();
            suffix.append(std::iter::once((t, price)));
            prices.append_suffix(&suffix);
        }
        let bounds = times
            .map(|t| [t.saturating_sub(1), t, t.saturating_add(1)])
            .concat();
        for &start in &bounds {
            for &end in bounds.iter().filter(|&&t| t >= start) {
                let expected = reference.range(start..=end).map(|(&t, &p)| (t, p));
                assert!(prices.range(start, end).eq(expected.clone()));
                assert!(prices.range(start, end).rev().eq(expected.rev()));
            }
        }
    }

    #[test]
    fn rolling_corrections_invalidations_and_pruning_match_map() {
        let mut prices = RetainedPrices::default();
        let mut reference = BTreeMap::new();
        for i in 1..=512 {
            let end = i * MINUTE;
            let start = end - 17 * MINUTE;
            let mut rows = BTreeMap::from([(end, 100.)]);
            if i % 3 == 0 {
                rows.insert(end - 5 * MINUTE, i as f64);
                rows.insert(end - 3 * MINUTE + 1, 101.);
            }
            let invalidate = (i % 7 == 0).then_some((start, end - 4 * MINUTE));
            if let Some((lo, hi)) = invalidate {
                reference.retain(|&t, _| t < lo || t > hi);
            }
            reference.extend(rows.iter().map(|(&t, &p)| (t, p)));
            prices = prices.merged(rows.into_iter(), invalidate);
            if i % 20 == 0 {
                reference.retain(|&t, _| t >= start);
                let mut suffix = RetainedPrices::default();
                suffix.append(prices.range(start, i64::MAX));
                prices = suffix;
            }
            assert!(prices
                .range(i64::MIN, i64::MAX)
                .eq(reference.iter().map(|(&t, &p)| (t, p))));
        }
    }

    #[test]
    fn merge_and_append_limit_spare_capacity_for_prices_and_discontinuous_runs() {
        let n = 131_073;
        let mut prices =
            RetainedPrices::default().merged((0..n).map(|i| (i * 2 * MINUTE, 100.)), None);
        assert_eq!(prices.len(), n as usize);
        assert_eq!(prices.runs.len(), prices.len());
        prices.assert_bounded_capacity();

        prices.values.shrink_to_fit();
        prices.runs.shrink_to_fit();
        let mut suffix = RetainedPrices::default();
        suffix.append(std::iter::once((n * 2 * MINUTE, 101.)));
        prices.append_suffix(&suffix);
        assert_eq!(prices.len(), n as usize + 1);
        assert_eq!(prices.runs.len(), prices.len());
        prices.assert_bounded_capacity();
        assert!(prices.values.capacity() > prices.len());
        assert!(prices.runs.capacity() > prices.runs.len());
    }

    #[test]
    fn dense_window_rejoins_after_gap_repair() {
        let mut prices = RetainedPrices::default();
        let n = 90 * 1440;
        prices.append((0..n).map(|i| (i * MINUTE, 100.)));
        assert_eq!(prices.runs.len(), 1);
        let t = n / 2 * MINUTE;
        let gap = prices.merged(std::iter::empty(), Some((t, t)));
        assert_eq!(gap.runs.len(), 2);
        assert!(gap.range(t, t).next().is_none());
        assert_eq!(gap.merged(std::iter::once((t, 100.)), None), prices);
    }
}
