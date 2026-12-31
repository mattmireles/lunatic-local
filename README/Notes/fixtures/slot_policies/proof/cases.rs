// Host scheduling only. Request payloads, snapshot publication, publication failure
// and available slots are simulated. Rows reserved differ from work actually saved.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Engine { Q35, Q4 }
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum Policy { Old, New }
type Prompt = (u32, usize);

fn requests(prompts: &[Prompt]) -> Vec<QueuedGenReq> {
    prompts.iter().enumerate().map(|(order, &(tag, len))|
        QueuedGenReq { ids: vec![tag; len], order }
    ).collect()
}

fn reusable(tag: &[u32], ids: &[u32]) -> usize {
    if (16..ids.len()).contains(&tag.len()) && tag.iter().eq(ids.iter().take(tag.len())) {
        tag.len()
    } else {
        0
    }
}

// Independent oracle. No clocks, min-age scoring, or solver callbacks. Process
// all eligible (request, slot) edges, longest tag first, then queue order. The
// engine's max_by_key on ties uses the last candidate still present.
fn reference(
    policy: Policy,
    snaps: &[Snap],
    oldest_first: &[usize],
    wave: &[QueuedGenReq],
    slots: &[usize],
) -> (Vec<usize>, Vec<usize>) {
    use std::cmp::Reverse;
    let mut edges = Vec::new();
    for (i, row) in wave.iter().enumerate() {
        for (j, &slot) in slots.iter().enumerate() {
            if let Some(snap) = snaps.get(slot) {
                let len = reusable(&snap.tokens, &row.ids);
                if len > 0 { edges.push((Reverse(len), i, Reverse(j), slot)); }
            }
        }
    }
    edges.sort_unstable();
    let mut assigned = vec![None; wave.len()];
    let mut unused = slots.to_vec();
    for (_, i, _, slot) in edges {
        if assigned[i].is_none() && unused.contains(&slot) {
            assigned[i] = Some(slot);
            unused.retain(|&s| s != slot);
        }
    }
    for dst in assigned.iter_mut().filter(|s| s.is_none()) {
        let slot = if policy == Policy::Old || snaps.is_empty() {
            *unused.last().unwrap()
        } else {
            (0..snaps.len())
                .find(|&s| unused.contains(&s) && snaps[s].tokens.len() < 16)
                .or_else(|| oldest_first.iter().copied().find(|s| unused.contains(s)))
                .expect("no eligible victim")
        };
        unused.retain(|&s| s != slot);
        *dst = Some(slot);
    }
    (assigned.into_iter().map(Option::unwrap).collect(), unused)
}

#[derive(Debug, PartialEq, Eq)]
struct Wave {
    assigned: Vec<usize>,
    reserved: Vec<usize>,
}

struct History {
    engine: Engine,
    policy: Policy,
    snaps: Vec<Snap>,
    ages: PrefixLru,
    oldest_first: Vec<usize>,
    checks: usize,
}

impl History {
    fn new(engine: Engine, policy: Policy, slots: usize, enabled: bool) -> Self {
        let n = if enabled { slots } else { 0 };
        Self {
            engine, policy, snaps: vec![Snap::default(); n],
            ages: PrefixLru::new(n), oldest_first: vec![], checks: 0,
        }
    }

    fn invalidate(&mut self, slot: usize) {
        if let Some(s) = self.snaps.get_mut(slot) {
            s.tokens.clear();
            // Only the oracle needs to modify its age list. Candidate validity
            // is determined by the real tag adapter despite an old timestamp.
            self.oldest_first.retain(|&s| s != slot);
        }
    }

    fn publish(&mut self, slot: usize, ids: &[u32]) {
        if ids.len() < 16 || self.snaps.is_empty() { return; }
        self.snaps[slot].tokens.extend_from_slice(ids);
        self.ages.published(slot);
        self.oldest_first.push(slot);
    }

    fn step(&mut self, slots: &[usize], prompts: &[Prompt], fail_at: Option<usize>) -> Wave {
        let wave = requests(prompts);
        assert!(wave.len() <= slots.len());
        let (want, remain) = reference(self.policy, &self.snaps, &self.oldest_first, &wave, slots);
        let q35 = Q35 { batch_cache: &self.snaps, prefix_lru: &self.ages };
        let q4 = Q4 { prefix_snaps: &self.snaps, prefix_lru: &self.ages };
        let hint = |ids: &[u32], c: &[usize]| match self.engine {
            Engine::Q35 => q35.batched_slot_hint(ids, c),
            Engine::Q4 => q4.batched_slot_hint(ids, c),
        };
        let victim = |c: &[usize]| match self.engine {
            Engine::Q35 => q35.batched_slot_victim(c),
            Engine::Q4 => q4.batched_slot_victim(c),
        };
        let mut free = slots.to_vec();
        let assigned = match self.policy {
            Policy::Old => old::assign(&mut free, wave, hint, victim),
            Policy::New => candidate::assign(&mut free, wave, hint, victim),
        };
        assert_eq!(assigned.len(), prompts.len());
        let selected: Vec<_> = assigned.iter().enumerate().map(|(i, (slot, row))| {
            assert_eq!(row.order, i);
            assert_eq!(row.ids.len(), prompts[i].1);
            assert!(row.ids.iter().all(|&id| id == prompts[i].0));
            *slot
        }).collect();
        assert_eq!(selected, want, "{:?} {:?}, free={slots:?}, prompts={prompts:?}, oldest={:?}",
                   self.engine, self.policy, self.oldest_first);
        assert_eq!(free, remain);
        self.checks += 1;

        let reserved = assigned.iter().map(|(s, row)| {
            self.snaps.get(*s).map_or(0, |snap| reusable(&snap.tokens, &row.ids))
        }).collect();
        // Mirror successful Q4 TP1 duplicate saves in leader then clone order.
        // Q35 publishes in row order. No GPU copy or kernel is executed here.
        let mut order = Vec::new();
        for i in 0..assigned.len() {
            if order.contains(&i) { continue; }
            order.push(i);
            if self.engine == Engine::Q4 {
                for j in i+1..assigned.len() {
                    if assigned[i].1.ids == assigned[j].1.ids { order.push(j); }
                }
            }
        }
        for (j, i) in order.into_iter().enumerate() {
            let (slot, row) = &assigned[i];
            self.invalidate(*slot);
            if Some(j) == fail_at { break; }
            self.publish(*slot, &row.ids);
        }
        Wave { assigned: selected, reserved }
    }
}

fn explicit(engine: Engine) {
    let mut old = History::new(engine, Policy::Old, 16, true);
    let mut new = History::new(engine, Policy::New, 16, true);
    let free: Vec<_> = (0..16).rev().collect();
    let mut traces = Vec::new();
    for h in [&mut old, &mut new] {
        let mut trace = Vec::new();
        for p in [(1, 16), (2, 16), (1, 17), (2, 17)] {
            let w = h.step(&free, &[p], None);
            trace.push((w.assigned[0], w.reserved[0]));
        }
        traces.push(trace);
    }
    assert_eq!(traces[0], vec![(0,0); 4]);
    assert_eq!(traces[1], [(0,0),(1,0),(0,16),(1,16)]);
    println!("{engine:?} 16-slot idle drains (slot, eligible rows) old={:?} new={:?}", traces[0], traces[1]);

    let mut lru = History::new(engine, Policy::New, 2, true);
    let mut trace = Vec::new();
    for p in [(1,16),(2,16),(1,17),(3,16),(1,18)] {
        let w = lru.step(&[1,0], &[p], None);
        trace.push((w.assigned[0], w.reserved[0]));
    }
    assert_eq!(trace, [(0,0),(1,0),(0,16),(1,0),(0,17)]);
    // Only the more recent slot is free. A failed publication clears its
    // old tag without changing the stored timestamp. Reuse it on a miss.
    lru.step(&[0], &[(4,16)], Some(0));
    assert_eq!(lru.step(&[0,1], &[(5,15)], None).assigned, [0]);
    assert_eq!(lru.step(&[0,1], &[(6,16)], None).assigned, [0]);
    assert_eq!(lru.step(&[1,0], &[(3,17)], None).reserved, [16]);

    let mut contested = History::new(engine, Policy::New, 4, true);
    contested.step(&[3,2,1,0], &[(1,16),(1,17),(1,18)], None);
    // Slot 2 would be the best match but is busy. The cold leader cannot
    // consume a hit, and the second extension must retry the next match.
    let b = contested.step(&[3,0,1], &[(9,16),(1,21),(1,19)], None);
    assert_eq!(b.assigned, [3,1,0]);
    assert_eq!(b.reserved, [0,17,16]);
    assert_eq!(contested.step(&[2], &[(1,19)], None).reserved, [18]);

    let mut dup = History::new(engine, Policy::New, 3, true);
    dup.step(&[2,1,0], &[(1,16),(2,16),(1,16)], None);
    let b = dup.step(&[0,2,1], &[(3,16),(4,16)], None);
    assert_eq!(b.assigned, if engine == Engine::Q4 { [0,2] } else { [0,1] });

    let mut no_cache = History::new(engine, Policy::New, 3, false);
    assert_eq!(no_cache.step(&[1,2,0], &[(1,16)], None).assigned, [0]);
    assert_eq!(no_cache.step(&[0,2,1], &[(1,17)], None).assigned, [1]);
    assert_eq!(no_cache.step(&[0,2,1], &[(1,18)], None).reserved, [0]);

    // Invalid callbacks cannot remove a busy slot or steal a later hit.
    let mut free = vec![1,0];
    let result = candidate::assign(&mut free, requests(&[(9,16),(8,16)]),
        |ids, _| Some(if ids[0] == 9 { 42 } else { 0 }),
        |c| { assert_eq!(c, &[1]); Some(0) });
    assert_eq!((result[0].0, result[1].0), (1,0));
    assert!(free.is_empty());
}

// Both policies receive identical requests every turn but evolve separate caches.
// Enumerate six choices per turn after an initial saturation wave. These are
// deliberately heterogeneous synthetic return intervals, not production weights.
fn compare_histories(engine: Engine) {
    let alphabet: [Prompt; 6] = [(1,17),(1,18),(2,65),(2,66),(3,16),(4,16)];
    let mut better = 0;
    let mut worse = 0;
    let mut ties = 0;
    let mut checks = 0;
    let mut old_rows = 0;
    let mut new_rows = 0;
    let mut witness = None;
    let mut hit_loss_witness = None;
    for mut code in 0..alphabet.len().pow(5) {
        let seed = [(1,16),(2,64)];
        let mut old = History::new(engine, Policy::Old, 2, true);
        let mut new = History::new(engine, Policy::New, 2, true);
        assert_eq!(old.step(&[1,0], &seed, None), new.step(&[1,0], &seed, None));
        let mut stream = Vec::new();
        let (mut a, mut b, mut ah, mut bh) = (0,0,0,0);
        for _ in 0..5 {
            let prompt = alphabet[code % alphabet.len()];
            code /= alphabet.len();
            stream.push(prompt);
            let x = old.step(&[1,0], &[prompt], None).reserved[0];
            let y = new.step(&[1,0], &[prompt], None).reserved[0];
            a += x;
            b += y;
            ah += usize::from(x != 0);
            bh += usize::from(y != 0);
        }
        old_rows += a;
        new_rows += b;
        checks += old.checks + new.checks;
        if b > a { better += 1; }
        else if a > b {
            worse += 1;
            if witness.is_none() { witness = Some((stream.clone(), a, b)); }
        } else { ties += 1; }
        if ah > bh && a > b && hit_loss_witness.is_none() {
            hit_loss_witness = Some((stream, (ah,a), (bh,b)));
        }
    }
    assert_eq!(better + worse + ties, 7776);
    assert_eq!(checks, 2 * 6 * 7776);
    assert!(better > 0 && worse > 0 && ties > 0);
    println!("{engine:?} histories=7776 scheduler_checks={checks} new_more_rows={better} equal={ties} new_fewer_rows={worse} old_rows={old_rows} new_rows={new_rows}");
    println!("{engine:?} seed=[(1,16),(2,64)] (requests, old rows, new rows) {:?}", witness.unwrap());
    println!("{engine:?} same seed (requests, old (hits, rows), new (hits, rows)) {:?}", hit_loss_witness.unwrap());

    // Shortest simple bad pattern. Keep stale B in slot 1 with the old
    // policy while C and D keep replacing slot 0. LRU instead evicts B.
    let mut results = Vec::new();
    for policy in [Policy::Old, Policy::New] {
        let mut h = History::new(engine, policy, 2, true);
        h.step(&[1,0], &[(1,16),(2,64)], None);
        h.step(&[1,0], &[(3,16)], None);
        h.step(&[1,0], &[(4,16)], None);
        results.push(h.step(&[1,0], &[(2,65)], None).reserved[0]);
    }
    assert_eq!(results, [64,0]);
    println!("{engine:?} saturated [A16,B64], C16, D16, B65 final reservation old=64 new=0");
}

// Explicit transitions already cover fixed adversarial examples. Stress the
// list oracle with long traces of arbitrary free sets, order and interruptions.
fn stress(engine: Engine) {
    let mut seed = 942_712_027u64;
    let mut draw = |limit: usize| {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((seed >> 32) as usize) % limit
    };
    let (mut checks, mut failures, mut invalidations, mut partial, mut full) = (0,0,0,0,0);
    for n in [2,3,4,16] {
        for enabled in [true,false] {
            let mut a = History::new(engine, Policy::Old, n, enabled);
            let mut b = History::new(engine, Policy::New, n, enabled);
            for round in 0..2048 {
                let mut free: Vec<_> = (0..n).collect();
                for i in (1..n).rev() { free.swap(i, draw(i+1)); }
                if round % 4 != 0 { free.truncate(draw(n+1)); }
                partial += usize::from(free.len() < n);
                if enabled && !free.is_empty() && round % 7 == 0 {
                    invalidations += 1;
                    let s = free[0];
                    a.invalidate(s);
                    b.invalidate(s);
                }
                let count = if round % 4 == 0 { free.len() } else { draw(free.len()+1) };
                full += usize::from(count == n);
                let wave: Vec<_> = (0..count).map(|_| {
                    (draw(4) as u32 + 1, [1,15,16,17,18,32,64,128][draw(8)])
                }).collect();
                let fail = if enabled && count > 0 && round % 11 == 0 {
                    failures += 1;
                    Some(draw(count))
                } else { None };
                let left = a.step(&free, &wave, fail);
                let right = b.step(&free, &wave, fail);
                if !enabled { assert_eq!(left, right); }
            }
            checks += a.checks + b.checks;
        }
    }
    assert_eq!(checks, 32768);
    assert!(failures > 0 && invalidations > 0 && partial > 0 && full >= 4096);
    println!("{engine:?} mixed_waves=16384 scheduler_checks={checks} injected_publish_failures={failures} out_of_band_invalidations={invalidations} partial_free_sets={partial} all_slots_assigned={full}");
}

fn main() {
    for backend in [Engine::Q35, Engine::Q4] {
        explicit(backend);
        compare_histories(backend);
        stress(backend);
    }
    println!("OK. Both host policies matched the independent assignment and recency oracles. No device work was measured.");
}
