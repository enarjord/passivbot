//! Source-ordered live account reads. Captures arrive in nondecreasing order,
//! so stable insertion after ties preserves receipt order without retaining a
//! capture timestamp per read. Only the newest capture can still be revised.
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Inventory {
    pub size: f64,
    pub basis: f64,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Capture {
    pub now: i64,
    pub inventory: Inventory,
    pub first: i64,
    pub latest: i64,
    pub mark_at: i64,
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Single,
    First,
    Latest,
}

// Freeze full blocks across transactional replay clones. A late insertion
// copies at most one block, never the entire clock history.
const BLOCK_SIZE: usize = 512;
#[derive(Clone)]
struct Block {
    inventory: Inventory,
    kind: Kind,
    // (position_at, mark_at). Quotes are previews, not historical valuations.
    clocks: Arc<Vec<(i64, i64)>>,
}

impl Block {
    fn end(&self) -> i64 {
        self.clocks.last().unwrap().0
    }
}

#[derive(Clone, Default)]
pub(super) struct PositionHistory {
    blocks: Vec<Block>,
    pub last: Option<Capture>,
}

impl PositionHistory {
    pub fn len(&self) -> usize {
        self.blocks.len()
    }
    pub fn clock_count(&self) -> usize {
        self.blocks.iter().map(|b| b.clocks.len()).sum()
    }
    pub fn is_empty(&self) -> bool {
        self.blocks.is_empty()
    }

    fn duplicate(&self, read: &Capture) -> bool {
        let start = self.blocks.partition_point(|b| b.end() < read.first);
        self.blocks[start..]
            .iter()
            .take_while(|b| b.clocks[0].0 <= read.first)
            .any(|b| {
                if b.kind != Kind::Single || b.inventory != read.inventory {
                    return false;
                }
                let i = b.clocks.partition_point(|c| c.0 < read.first);
                b.clocks[i..]
                    .iter()
                    .take_while(|c| c.0 == read.first)
                    .any(|c| c.1 == read.mark_at)
            })
    }

    /// A quote refresh at the same final position clock adds a real endpoint
    /// but cannot move the first crossing of a fill or improve provenance.
    pub fn repeats_latest(&self, inventory: Inventory, at: i64) -> bool {
        self.blocks
            .last()
            .is_some_and(|b| b.kind == Kind::Single && b.end() == at && b.inventory == inventory)
    }

    /// Returns whether this capture changed the retained observations.
    pub fn observe(&mut self, now: i64, inventory: Inventory, at: i64, mark_at: i64) -> bool {
        let mut read = Capture {
            now,
            inventory,
            first: at,
            latest: at,
            mark_at,
        };
        if self.duplicate(&read) {
            return false;
        }
        if let Some(old) = self.last.filter(|old| old.now == read.now) {
            self.remove_last_at(old.first);
            if old.latest != old.first {
                self.remove_last_at(old.latest);
            }
            if old.inventory == read.inventory {
                read.latest = old.latest.max(read.first);
                read.first = old.first.min(read.first);
                read.mark_at = old.mark_at;
            }
        }
        if read.first == read.latest {
            self.insert(read, read.first, Kind::Single);
        } else {
            self.insert(read, read.first, Kind::First);
            self.insert(read, read.latest, Kind::Latest);
        }
        self.last = Some(read);
        true
    }

    fn remove_last_at(&mut self, at: i64) {
        // Checkpointing may already have discarded the earlier endpoint.
        let n = self.blocks.partition_point(|b| b.clocks[0].0 <= at);
        if n == 0 {
            return;
        }
        let block = &mut self.blocks[n - 1];
        let i = block.clocks.partition_point(|c| c.0 <= at);
        if block.clocks[i - 1].0 == at {
            Arc::make_mut(&mut block.clocks).remove(i - 1);
            if block.clocks.is_empty() {
                self.blocks.remove(n - 1);
            }
        }
    }

    fn insert(&mut self, read: Capture, at: i64, kind: Kind) {
        let n = self.blocks.partition_point(|b| b.clocks[0].0 <= at);
        let clock = (at, read.mark_at);
        if n != 0 {
            let block = &mut self.blocks[n - 1];
            let i = block.clocks.partition_point(|c| c.0 <= at);
            if block.inventory == read.inventory
                && block.kind == kind
                && block.clocks.len() < BLOCK_SIZE
            {
                let clocks = Arc::make_mut(&mut block.clocks);
                clocks.insert(i, clock);
                if clocks.len() == BLOCK_SIZE {
                    clocks.shrink_to_fit();
                }
                return;
            }
            if i < block.clocks.len() {
                let tail = Arc::make_mut(&mut block.clocks).split_off(i);
                let right = Block {
                    clocks: Arc::new(tail),
                    ..*block
                };
                self.blocks.insert(n, right);
            }
        }
        // An older receipt can precede every retained clock.
        if let Some(next) = self.blocks.get_mut(n) {
            if next.inventory == read.inventory
                && next.kind == kind
                && next.clocks.len() < BLOCK_SIZE
            {
                Arc::make_mut(&mut next.clocks).insert(0, clock);
                return;
            }
        }
        self.blocks.insert(
            n,
            Block {
                inventory: read.inventory,
                kind,
                clocks: Arc::new(vec![clock]),
            },
        );
    }

    pub fn prune(&mut self, cutoff: i64) {
        let n = self.blocks.partition_point(|b| b.end() <= cutoff);
        self.blocks.drain(..n);
        if let Some(b) = self.blocks.first_mut() {
            let i = b.clocks.partition_point(|c| c.0 <= cutoff);
            if i > 0 {
                b.clocks = Arc::new(b.clocks[i..].to_vec());
            }
        }
        self.last = self.last.filter(|r| r.latest > cutoff);
    }

    pub fn earliest(&self, inventory: Inventory, oldest: i64) -> Option<i64> {
        // Bootstrap provenance uses only the first source per capture.
        let n = self.blocks.partition_point(|b| b.end() < oldest);
        self.blocks[n..]
            .iter()
            .filter(|b| b.kind != Kind::Latest && b.inventory == inventory)
            .find_map(|b| {
                b.clocks
                    .get(b.clocks.partition_point(|c| c.0 < oldest))
                    .map(|c| c.0)
            })
    }

    /// Resume from the last actual account read, which may precede the
    /// capture cut. A raw execution after that read still needs a crossing.
    pub fn last_read(&self) -> Option<(i64, Inventory)> {
        self.blocks.last().map(|b| (b.end(), b.inventory))
    }

    /// An unchanged block can contribute only its first read if inventory
    /// changed and the first actual read at or after each raw execution.
    pub fn reconciliations(
        &self,
        mut previous: Inventory,
        start: i64,
        boundary: Option<i64>,
        executions: impl IntoIterator<Item = i64>,
    ) -> Vec<(i64, Inventory)> {
        let first = boundary.map_or(0, |t| self.blocks.partition_point(|b| b.end() <= t));
        if first == self.blocks.len() {
            return Vec::new();
        }
        let mut fills: Vec<_> = executions.into_iter().filter(|&t| t > start).collect();
        fills.sort_unstable();
        let mut fills = fills.into_iter().peekable();
        let mut result = Vec::new();
        for block in &self.blocks[first..] {
            let mut i =
                boundary.map_or(0, |cutoff| block.clocks.partition_point(|c| c.0 <= cutoff));
            if i == block.clocks.len() {
                continue;
            }
            if block.inventory != previous {
                result.push((block.clocks[i].0, block.inventory));
            }
            while let Some(t) = fills.next_if(|&t| t <= block.end()) {
                i += block.clocks[i..].partition_point(|c| c.0 < t);
                let at = block.clocks[i].0;
                if result.last() != Some(&(at, block.inventory)) {
                    result.push((at, block.inventory));
                }
            }
            previous = block.inventory;
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    #[test]
    fn mixed_receipts_match_full_capture_ordered_reference() {
        let held = Inventory {
            size: 1.0,
            basis: 100.0,
        };
        let flat = Inventory {
            size: 0.0,
            basis: 0.0,
        };
        let mut history = PositionHistory::default();
        let mut reference = BTreeMap::<i64, Capture>::new();
        let mut boundary = None;
        for i in 0..900 {
            let now = 100 + 3 * (i / 3);
            // Equal capture revisions, regressing and tied sources, old
            // duplicates and identical source reads with different mark times.
            let at = now - (i * 13 % 31);
            let mark_at = now - (i * 5 % 7);
            let inventory = if i % 11 < 3 { flat } else { held };
            for (at, mark_at) in [(at, mark_at), (at, mark_at), (at, now)] {
                history.observe(now, inventory, at, mark_at);
                if !reference.values().any(|r| {
                    r.first == at
                        && r.latest == at
                        && r.inventory == inventory
                        && r.mark_at == mark_at
                }) {
                    match reference.get_mut(&now) {
                        Some(r) if r.inventory == inventory => {
                            r.first = r.first.min(at);
                            r.latest = r.latest.max(at);
                        }
                        _ => {
                            reference.insert(
                                now,
                                Capture {
                                    now,
                                    inventory,
                                    first: at,
                                    latest: at,
                                    mark_at,
                                },
                            );
                        }
                    }
                }
            }
            if i % 113 == 0 && i > 0 {
                let cutoff = now - 20;
                boundary = Some(cutoff);
                history.prune(cutoff);
                reference.retain(|_, r| r.latest > cutoff);
            }
            let mut endpoints = vec![];
            for r in reference.values() {
                endpoints.push((r.first, r.inventory));
                if r.first != r.latest {
                    endpoints.push((r.latest, r.inventory));
                }
            }
            endpoints.sort_by_key(|r| r.0);
            let fills = [now - 8, now - 7, now - 43, now - 8, at, 99];
            let start = boundary.unwrap_or(95);
            let mut previous = (start, held);
            let mut expected = vec![];
            for (source, inventory) in endpoints {
                if boundary.is_some_and(|cut| source <= cut) {
                    continue;
                }
                if previous.1 != inventory || fills.iter().any(|&t| previous.0 < t && t <= source) {
                    expected.push((source, inventory));
                }
                previous = (previous.0.max(source), inventory);
            }
            assert_eq!(
                history.reconciliations(held, start, boundary, fills),
                expected,
                "receipt {i}"
            );
            if boundary.is_none() {
                let expected = reference
                    .values()
                    .filter(|r| r.inventory == inventory && r.first >= 85)
                    .map(|r| r.first)
                    .min();
                assert_eq!(history.earliest(inventory, 85), expected);
            }
        }
    }

    #[test]
    fn failed_transaction_cannot_change_shared_clocks_or_duplicate_evidence() {
        let held = Inventory {
            size: 1.0,
            basis: 100.0,
        };
        let mut history = PositionHistory::default();
        for t in 1..=1024 {
            history.observe(t, held, t, t);
        }
        let mut next = history.clone();
        next.observe(1025, held, 515, 1025);
        assert!(Arc::ptr_eq(
            &history.blocks[0].clocks,
            &next.blocks[0].clocks
        ));
        next.prune(700);
        assert_eq!(next.clock_count(), 324);
        assert_eq!(history.clock_count(), 1024);
        // Original (source, mark) repeats are ignored even at a new capture.
        history.observe(1025, held, 515, 515);
        assert_eq!(history.clock_count(), 1024);
        history.observe(1025, held, 515, 1025);
        assert_eq!(history.clock_count(), 1025);
        assert_eq!(
            history.reconciliations(held, 1, None, [514, 516]),
            vec![(514, held), (516, held)]
        );
    }
}
