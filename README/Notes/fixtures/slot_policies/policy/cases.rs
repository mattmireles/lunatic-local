// Policy::Old is PR 391. Policy::New is the earlier PrefixLru candidate.
// Policy::Empty is a host experiment using the same post-reservation hook.
// On a miss with no empty slots, declining to suggest a victim leaves the
// choice to the original last-free rule. No history of publications is read.
fn first_unused(snaps: &[Snap], free: &[usize]) -> Option<usize> {
    free.iter().copied()
        .filter(|&s| snaps.get(s).is_some_and(|p| p.tokens.len() < 16))
        .min()
}

const POLICIES: [Policy; 3] = [Policy::Old, Policy::Empty, Policy::New];

#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
struct Outcome { rows: u64, hits: u64 }

#[derive(Default, Clone, Debug, PartialEq, Eq)]
struct Aggregate {
    traces: u64,
    mass: u64,
    rows: [u64; 3],
    hits: [u64; 3],
    win: [u64; 3],
    loss: [u64; 3],
}

impl Aggregate {
    fn add(&mut self, outcomes: [Outcome; 3], weight: u64) {
        self.traces += 1;
        self.mass += weight;
        for (i, r) in outcomes.iter().enumerate() {
            self.rows[i] += weight * r.rows;
            self.hits[i] += weight * r.hits;
            self.win[i] += weight * u64::from(r.rows > outcomes[0].rows);
            self.loss[i] += weight * u64::from(r.rows < outcomes[0].rows);
        }
    }

    fn print(&self, engine: Engine, workload: &str, saturated: bool, shape: &str, seed: &str) {
        let start = if saturated { "saturated" } else { "fill" };
        print!("{engine:?},{workload},{start},{shape},{seed},{},{}", self.traces, self.mass);
        for x in self.rows.iter().chain(&self.hits).chain(&self.win[1..]).chain(&self.loss[1..]) {
            print!(",{x}");
        }
        println!();
    }
}

// Initial prompts are cold. A full seed publishes both tags in one wave.
// The fill control offers the very same prompts on separate idle drains.
// Only the subsequent six (or five for replay) requests contribute to metrics.
fn trace(engine: Engine, saturated: bool, reverse_write: bool, seed: [Prompt; 2], turns: &[Vec<Prompt>]) -> [Outcome; 3] {
    let mut histories = POLICIES.map(|policy| History::new(engine, policy, 2, true));
    let mut result = [Outcome::default(); 3];
    let free = [1,0];
    for h in &mut histories {
        if saturated {
            if reverse_write {
                // Pin each publication by making only its target slot available.
                // Slot 0 now holds the same tag as in the ordinary placement,
                // but it was written *last*. The post-seed free list is unchanged.
                for s in [1,0] {
                    assert_eq!(h.step(&[s], &[seed[s]], None).assigned, [s]);
                }
            } else {
                assert_eq!(h.step(&free, &seed, None).assigned, [0,1]);
            }
            for s in [0,1] {
                assert_eq!(h.snaps[s].tokens, vec![seed[s].0; seed[s].1]);
            }
        } else {
            for prompt in seed { h.step(&free, &[prompt], None); }
        }
    }
    for wave in turns {
        let mut old = None;
        for (i, history) in histories.iter_mut().enumerate() {
            let step = history.step(&free, wave, None);
            for &n in &step.reserved {
                result[i].rows += n as u64;
                result[i].hits += u64::from(n > 0);
            }
            if i == 0 {
                old = Some(step);
            } else if i == 1 && saturated {
                // Same initial cache, identical free lists, and no invalidating
                // lengths. Both policies must follow identical assignments.
                assert_eq!(Some(&step), old.as_ref());
            }
        }
    }
    result
}

fn replay(engine: Engine, saturated: bool, mirror: bool, reverse_write: bool) -> Aggregate {
    let seed = if mirror { [(2,64),(1,16)] } else { [(1,16),(2,64)] };
    let alphabet = [(1,17), (1,18), (2,65), (2,66), (3,16), (4,16)];
    let mut totals = Aggregate::default();
    for mut code in 0..alphabet.len().pow(5) {
        let turns: Vec<Vec<Prompt>> = (0..5).map(|_| {
            let p = alphabet[code % alphabet.len()];
            code /= alphabet.len();
            vec![p]
        }).collect();
        totals.add(trace(engine, saturated, reverse_write, seed, &turns), 1);
    }
    if saturated && !mirror && !reverse_write {
        // Direct numerical check against the saved original run.
        assert_eq!(totals.rows, [602928, 602928, 445776]);
        assert_eq!(totals.win[2], 287);
        assert_eq!(totals.loss[2], 2597);
    }
    totals
}

// Represent each distinct conversation by repeated copies of its tag. Every
// return is a strict extension by one. Fresh C/D start at 16 tokens. Mixed
// waves contain distinct conversations so no prefix can be credited to a
// concurrent copy. No partial, failed or invalid publications in these totals.
fn growth(engine: Engine, saturated: bool, mirror: bool, reverse_write: bool, long: bool, mixed: bool)
    -> [Aggregate; 2]
{
    let base_a = if long { 64 } else { 16 };
    let seed = if mirror { [(2,16),(1,base_a)] } else { [(1,base_a),(2,16)] };
    let widths: &[usize] = if mixed { &[2,1,2,1] } else { &[1,1,1,1,1,1] };
    let mut uniform = Aggregate::default();
    let mut hot = Aggregate::default();
    for mut code in 0..4usize.pow(6) {
        let mut labels = [0usize; 6];
        for t in &mut labels { *t = code % 4; code /= 4; }
        if mixed && (labels[0] == labels[1] || labels[3] == labels[4]) { continue; }
        let mut lengths = [base_a, 16, 15, 15];
        let mut cursor = 0;
        let mut weight = 1;
        let mut turns = Vec::new();
        for &width in widths {
            let mut wave = Vec::new();
            for &tag in &labels[cursor..cursor+width] {
                lengths[tag] += 1;
                wave.push(((tag+1) as u32, lengths[tag]));
                if tag == 0 { weight *= 4; }
            }
            turns.push(wave);
            cursor += width;
        }
        let outcome = trace(engine, saturated, reverse_write, seed, &turns);
        uniform.add(outcome, 1);
        hot.add(outcome, weight);
    }
    assert_eq!(uniform.mass, if mixed { 12*4*12*4 } else { 4u64.pow(6) });
    // Distinct ordered two-letter pairs with weights 4,1,1,1 have mass
    // 7^2 - (4^2 + 1 + 1 + 1) = 30. Each singleton contributes 7.
    assert_eq!(hot.mass, if mixed { 30*7*30*7 } else { 7u64.pow(6) });
    [uniform, hot]
}

fn validate_empty(engine: Engine) {
    let mut h = History::new(engine, Policy::Empty, 16, true);
    let free: Vec<_> = (0..16).rev().collect();
    for (p, slot, rows) in [((1,16),0,0), ((2,16),1,0), ((1,17),0,16), ((2,17),1,16)] {
        let w = h.step(&free, &[p], None);
        assert_eq!((w.assigned[0], w.reserved[0]), (slot, rows));
    }
    // Keep slot 1 busy despite holding a match. Choose a lower empty ID
    // even if that ID would be last in the old eviction order.
    assert_eq!(h.step(&[2,3,0], &[(2,18)], None).assigned, [2]);
    h.step(&[0], &[(3,19)], Some(0)); // impossible to reuse this slot's old tag
    assert_eq!(h.step(&[0,1,2], &[(4,15)], None).assigned, [0]);
    assert_eq!(h.step(&[0,1,2], &[(5,16)], None).assigned, [0]);
    assert_eq!(h.step(&[0,1,2], &[(6,16)], None).assigned, [2]);
    let mut disabled = History::new(engine, Policy::Empty, 3, false);
    assert_eq!(disabled.step(&[0,1,2], &[(6,16)], None).assigned, [2]);

    // Cold A, B in separate drains leaves different physical locations for B.
    // A mixed B+, C wave then puts C in slot 1 on old, slot 0 on empty-first.
    // A later D replaces slot 0 in both. Returning C favors old, B favors Empty.
    for (last, old, empty) in [((3,17),32,16),((2,18),16,33)] {
        let outcomes = trace(engine, false, false, [(1,16),(2,16)],
            &[vec![(2,17),(3,16)], vec![(4,16)], vec![last]]);
        assert_eq!((outcomes[0].rows, outcomes[1].rows), (old, empty));
    }
}

fn warm_slots(engine: Engine) {
    let initial: Vec<Prompt> = (100..116).map(|id| (id,16)).collect();
    let free: Vec<_> = (0..16).rev().collect();
    for policy in POLICIES {
        let mut h = History::new(engine, policy, 16, true);
        let seeded = h.step(&free, &initial, None);
        assert_eq!(seeded.assigned, (0..16).collect::<Vec<_>>());
        assert_eq!(seeded.reserved, [0;16]);
        let mut trace = Vec::new();
        for prompt in [(5,16),(6,16),(5,17),(6,17)] {
            let step = h.step(&free, &[prompt], None);
            trace.push((step.assigned[0], step.reserved[0]));
        }
        if policy == Policy::New {
            assert_eq!(trace, [(0,0),(1,0),(0,16),(1,16)]);
        } else {
            assert_eq!(trace, [(0,0);4]);
        }
        eprintln!("{engine:?} {policy:?} 16 warm one-shots then E16 F16 E17 F17 (slot,rows) {trace:?}");

        // A different failure mode within a live queue. Slot 2 keeps decoding.
        // Slot 0 has just snapshotted A17 and finishes after slot 1. With 0
        // pushed last, slot 0 gets evicted despite being the freshest snapshot.
        let mut active = History::new(engine, policy, 3, true);
        active.step(&[2,1,0], &[(1,16),(2,16),(3,16)], None);
        let a = active.step(&[0], &[(1,17)], None);
        assert_eq!(a.reserved, [16]);
        let mut queue = vec![1];
        queue.push(0);
        let d = active.step(&queue, &[(4,16)], None);
        let available = [1-d.assigned[0]];
        let returned = active.step(&available, &[(1,18)], None);
        let pair = (d.assigned[0],returned.reserved[0]);
        assert_eq!(pair, if policy == Policy::New { (1,17) } else { (0,0) });
        eprintln!("{engine:?} {policy:?} busy peer plus release order 1,0 (victim, A return rows) {pair:?}");
    }
}

fn main() {
    if std::env::args().nth(1).as_deref() == Some("--prior") {
        prior_main();
        return;
    }
    println!("engine,workload,start,shape,placement,published,traces,weight,old_rows,empty_rows,lru_rows,old_hits,empty_hits,lru_hits,empty_wins,lru_wins,empty_losses,lru_losses");
    let mut results = [Vec::new(), Vec::new()];
    for (e, engine) in [Engine::Q35, Engine::Q4].into_iter().enumerate() {
        validate_empty(engine);
        warm_slots(engine);
        for (saturated, reverse_write) in [(true,false), (true,true), (false,false)] {
            for mirror in [false,true] {
                let placement = if !saturated { "dynamic" } else if mirror { "BA" } else { "AB" };
                let published = if mirror ^ reverse_write { "BA" } else { "AB" };
                let seed_owned = format!("{placement},{published}");
                let seed = &seed_owned;
                let replayed = replay(engine, saturated, mirror, reverse_write);
                replayed.print(engine, "fixed_replay", saturated, "single", seed);
                results[e].push(replayed);
                for mixed in [false,true] {
                    let shape = if mixed { "mixed" } else { "single" };
                    for long in [false,true] {
                        let labels = if long { ["long_A","long_hot_A"] } else { ["symmetric","hot_A"] };
                        for (agg, name) in growth(engine, saturated, mirror, reverse_write, long, mixed).into_iter().zip(labels) {
                            agg.print(engine, name, saturated, shape, seed);
                            results[e].push(agg);
                        }
                    }
                }
            }
        }
    }
    assert_eq!(results[0].len(), 54);
    assert_eq!(results[0], results[1]);
}
