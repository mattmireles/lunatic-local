// check_slots.py inserts the original functions ahead of this fixture.
// Only the queue payload and snapshot storage are simulated.
#[derive(Clone)]
struct QueuedGenReq {
    ids: Vec<u32>,
    order: usize,
}
#[derive(Clone)]
struct Snap {
    tokens: Vec<u32>,
}
struct Cuda35 {
    batch_cache: Vec<Snap>,
}
struct Cuda4 {
    prefix_snaps: Vec<Snap>,
}
struct Gpu35 {
    slot_prefix_snaps: Vec<Snap>,
}
struct Gpu4 {
    slot_prefix_snaps: Vec<Snap>,
}
struct Inkling {
    slot_prefix_snaps: Vec<()>,
    slot_prefix_tokens: std::cell::RefCell<Vec<Vec<u32>>>,
}

// Order all eligible pairs independently. Equal lengths favor the
// earlier request, then the later slot in the current free list.
fn reference(wave: &[QueuedGenReq], cache: &[Snap], free: &[usize]) -> (Vec<usize>, Vec<usize>) {
    let mut edges = Vec::new();
    for req in wave {
        for (j, &slot) in free.iter().enumerate() {
            let p = &cache[slot].tokens;
            if p.len() >= 16 && p.len() < req.ids.len() && p == &req.ids[..p.len()] {
                edges.push((
                    std::cmp::Reverse(p.len()),
                    req.order,
                    std::cmp::Reverse(j),
                    slot,
                ));
            }
        }
    }
    edges.sort_unstable();
    let mut left = free.to_vec();
    let mut assigned = vec![None; wave.len()];
    for (_, row, _, slot) in edges {
        if assigned[row].is_none() && left.contains(&slot) {
            assigned[row] = Some(slot);
            left.retain(|&x| x != slot);
        }
    }
    let plan = assigned
        .into_iter()
        .map(|s| s.unwrap_or_else(|| left.pop().unwrap()))
        .collect();
    (plan, left)
}

fn main() {
    let mut branch = vec![1; 17];
    branch[16] = 3;
    let tags = [
        vec![],
        vec![1; 15],
        vec![1; 16],
        vec![1; 17],
        vec![2; 16],
        branch.clone(),
    ];
    branch.push(1);
    let prompts = [
        vec![1; 15],
        vec![1; 16],
        vec![1; 17],
        vec![1; 18],
        vec![2; 17],
        branch,
        vec![9; 22],
    ];
    let disabled = Inkling {
        slot_prefix_snaps: vec![],
        slot_prefix_tokens: std::cell::RefCell::new(vec![vec![1; 16]]),
    };
    assert_eq!(disabled.batched_slot_hint(&[1; 17], &[0]), None);
    let mut waves = vec![];
    for n in 0..=3 {
        for mut code in 0..prompts.len().pow(n) {
            let wave: Vec<_> = (0..n as usize)
                .map(|order| {
                    let ids = prompts[code % prompts.len()].clone();
                    code /= prompts.len();
                    QueuedGenReq { ids, order }
                })
                .collect();
            waves.push(wave);
        }
    }
    let (mut more, mut same, mut fewer, mut checks) = (0, 0, 0, 0);
    for mut code in 0..tags.len().pow(3) {
        // Slot 2 is busy and holds a matching prefix.
        let cache: Vec<_> = (0..4)
            .map(|slot| {
                let index = if slot == 2 {
                    3
                } else {
                    let i = code % tags.len();
                    code /= tags.len();
                    i
                };
                Snap {
                    tokens: tags[index].clone(),
                }
            })
            .collect();
        let a = Cuda35 {
            batch_cache: cache.clone(),
        };
        let b = Cuda4 {
            prefix_snaps: cache.clone(),
        };
        let c = Gpu35 {
            slot_prefix_snaps: cache.clone(),
        };
        let d = Gpu4 {
            slot_prefix_snaps: cache.clone(),
        };
        let e = Inkling {
            slot_prefix_snaps: vec![(); 4],
            slot_prefix_tokens: std::cell::RefCell::new(
                cache.iter().map(|s| s.tokens.clone()).collect(),
            ),
        };
        for free in [
            [0, 1, 3],
            [0, 3, 1],
            [1, 0, 3],
            [1, 3, 0],
            [3, 0, 1],
            [3, 1, 0],
        ] {
            for wave in &waves {
                let want = reference(wave, &cache, &free);
                let mut old_free = free.to_vec();
                let old: Vec<_> = wave
                    .iter()
                    .map(|r| {
                        let hint = a.batched_slot_hint(&r.ids, &old_free);
                        pick_batched_slot(&mut old_free, hint)
                    })
                    .collect();
                macro_rules! check {
                    ($engine:expr) => {{
                        let mut left = free.to_vec();
                        let plan = assign_batched_slots(&mut left, wave.clone(), |ids, slots| {
                            $engine.batched_slot_hint(ids, slots)
                        });
                        let chosen: Vec<_> = plan
                            .into_iter()
                            .enumerate()
                            .map(|(j, (s, r))| {
                                assert_eq!(j, r.order);
                                s
                            })
                            .collect();
                        assert_eq!((chosen, left), want);
                        checks += 1;
                    }};
                }
                check!(a);
                check!(b);
                check!(c);
                check!(d);
                check!(e);
                let mut delta = 0;
                for ((req, &before), &after) in wave.iter().zip(&old).zip(&want.0) {
                    let eligible = |slot: usize| {
                        let p = &cache[slot].tokens;
                        if p.len() >= 16 && p.len() < req.ids.len() && req.ids.starts_with(p) {
                            p.len() as i32
                        } else {
                            0
                        }
                    };
                    let gain = eligible(after) - eligible(before);
                    assert!(gain >= 0, "an individual request lost eligible rows");
                    delta += gain;
                }
                use std::cmp::Ordering::*;
                match delta.cmp(&0) {
                    Greater => more += 1,
                    Equal => same += 1,
                    Less => fewer += 1,
                }
            }
        }
    }
    println!("{checks} checks across five hints. Against upstream Qwen3.5, {more} waves gained eligible rows, {same} tied and {fewer} lost rows.");
    assert_eq!((checks, more, same, fewer), (2_592_000, 73_812, 444_588, 0));
}
