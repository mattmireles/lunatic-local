# lunatic-local contributor workspace

Start with the [project README](../README.md), [hardware recipes](../recipes/), [benchmark results](../docs/BENCHMARKS.md) and [agent reference](../AGENTS.md).

## Research and development

- [Guides](Guides/): external research and implementation references.
- [Papers](Papers/): source papers and their provenance.
- [Notes](Notes/): measurements, decisions and failed experiments in this checkout.
- [Plans](Plans/): implementation work and acceptance criteria.
- [Templates](Templates/): starting points for guides, notes, research briefs and plans.
- [Coordination ledger](../COORD.md): completed work and evidence.

## Working on the fork

Develop on [mattmireles/lunatic-local](https://github.com/mattmireles/lunatic-local). Local `main` tracks `origin/main`. Pushes and GitHub CLI operations default to the fork. No upstream pull request is needed.

Keep [LunaRoute](https://github.com/lunaroute/lunatic-local) as a fetch-only remote. To configure a fresh clone of the fork:

```sh
git remote add upstream https://github.com/lunaroute/lunatic-local.git
git remote set-url --push upstream /dev/null
git config remote.pushDefault origin
gh repo set-default mattmireles/lunatic-local
```

Review upstream changes separately. Fetching does not merge them into `main`.

```sh
git fetch upstream
git log --oneline main..upstream/main
```

On macOS, check the Metal build and test targets with `cargo check --workspace --tests --locked --features metal`. Run the affected tests separately. For performance changes, compare the same checkpoint, hardware, prompt, sampling settings and cache state. Report time to first token separately from decode throughput and check output quality.
