//! Recency belongs to the saved prefixes, not the lifetime of a server queue.
pub(crate) struct PrefixLru {
    last_save: Vec<u64>,
    clock: u64,
}

impl PrefixLru {
    pub(crate) fn new(slots: usize) -> Self {
        Self {
            last_save: vec![0; slots],
            clock: 0,
        }
    }

    /// Advance only after the snapshot copy has synchronized and the tag is visible.
    pub(crate) fn published(&mut self, slot: usize) {
        self.clock += 1;
        self.last_save[slot] = self.clock;
    }

    /// A short prompt or a failed prefill can invalidate a once-hot slot.
    /// Consult the actual tags, and ignore slots outside this snapshot arena.
    pub(crate) fn victim(
        &self,
        candidates: &[usize],
        valid: impl Fn(usize) -> bool,
    ) -> Option<usize> {
        candidates
            .iter()
            .filter_map(|&slot| {
                let stamp = *self.last_save.get(slot)?;
                Some((if valid(slot) { stamp } else { 0 }, slot))
            })
            .min()
            .map(|(_, slot)| slot)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn misses_after_idle_drains_keep_both_conversations() {
        let mut lru = PrefixLru::new(2);
        assert_eq!(lru.victim(&[1, 0], |_| false), Some(0));
        lru.published(0); // A
        assert_eq!(lru.victim(&[1, 0], |s| s == 0), Some(1));
        lru.published(1); // B
        assert_eq!(lru.victim(&[0, 1], |_| true), Some(0));
        lru.published(0); // A extended
        assert_eq!(lru.victim(&[1, 0], |_| true), Some(1));
        assert_eq!(lru.victim(&[0], |_| true), Some(0)); // B is busy
        assert_eq!(lru.victim(&[1, 0], |s| s == 1), Some(0)); // A invalidated
        assert_eq!(lru.victim(&[1, 0], |_| false), Some(0));
        assert_eq!(lru.victim(&[2], |_| panic!("outside the arena")), None);
        assert_eq!(
            PrefixLru::new(0).victim(&[0, 1], |_| panic!("disabled")),
            None
        );
    }
}
