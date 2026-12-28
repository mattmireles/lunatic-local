# lunatic-local contributor workspace

Start with the [project README](../README.md), [hardware recipes](../recipes/), [benchmark results](../docs/BENCHMARKS.md) and [agent reference](../AGENTS.md).

## Research and development

- [Guides](Guides/): external research and implementation references.
- [Papers](Papers/): source papers and their provenance.
- [Notes](Notes/): measurements, decisions and failed experiments in this checkout.
- [Plans](Plans/): implementation work and acceptance criteria.
- [Templates](Templates/): starting points for guides, notes, research briefs and plans.
- [Coordination ledger](../COORD.md): completed work and evidence.

## Contributing upstream

Start each contribution from LunaRoute’s current `main`. Push the topic branch to your fork and open a pull request against `lunaroute/lunatic-local:main`. Keep fork-only workspace files out of upstream patches.

```sh
git fetch upstream
git switch -c perf/short-description upstream/main --no-track
```

On macOS, check the Metal build and test targets with `cargo check --workspace --tests --locked --features metal`. Run the affected tests separately. For performance changes, compare the same checkpoint, hardware, prompt, sampling settings and cache state. Report time to first token separately from decode throughput and check output quality.
