fn visit(ticks: &mut [usize], pos: usize, totals: &mut [u64; 3], recent: &mut [u64; 3]) {
    if pos < ticks.len() {
        for j in pos..ticks.len() {
            ticks.swap(pos, j);
            visit(ticks, pos + 1, totals, recent);
            ticks.swap(pos, j);
        }
        return;
    }
    let n = ticks.len();
    for pin in 0..n {
        let mut eligible: Vec<_> = (0..n).filter(|i| *i != pin).collect();
        eligible.sort_by_key(|&i| ticks[i]);
        for need in 0..n {
            let victims = &eligible[..need];
            let survivors: Vec<_> = (0..n).filter(|i| !victims.contains(i)).collect();
            let index = survivors.iter().position(|i| *i == pin).unwrap();
            let new = patched::evaluate(ticks, pin, need);
            assert_eq!(new.0, index);
            assert_eq!(new.1, survivors);
            let old = stock::evaluate(ticks, pin, need);
            let lost = !old.1.contains(&pin);
            let misplaced = !lost && old.1[old.0] != pin;
            let counts = [1, u64::from(lost), u64::from(misplaced)];
            for i in 0..3 {
                totals[i] += counts[i];
                if ticks[pin] == n - 1 {
                    recent[i] += counts[i];
                }
            }
        }
    }
}
fn main() {
    let mut recent = [0; 3];
    let mut all = [0; 3];
    for n in 1..=8 {
        let mut counts = [0; 3];
        visit(&mut (0..n).collect::<Vec<_>>(), 0, &mut counts, &mut recent);
        println!(
            "banks={n} cases={} stock-evicted-pin={} stock-wrong-index-with-surviving-pin={} patch-errors=0",
            counts[0], counts[1], counts[2]
        );
        for i in 0..3 {
            all[i] += counts[i];
        }
    }
    assert!(all[1] > 0 && all[2] > 0);
    println!(
        "total cases={} stock-evicted-pin={} stock-wrong-index-with-surviving-pin={} patch-errors=0",
        all[0], all[1], all[2]
    );
    assert!(recent[1] > 0 && recent[2] > 0);
    println!(
        "most-recent-pin cases={} stock-evicted-pin={} stock-wrong-index-with-surviving-pin={} patch-errors=0",
        recent[0], recent[1], recent[2]
    );
}
