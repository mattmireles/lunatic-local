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

Develop on [mattmireles/lunatic-local](https://github.com/mattmireles/lunatic-local). Local `main` tracks `origin/main`. Push branches to the fork. Open focused pull requests against [LunaRoute’s main branch](https://github.com/lunaroute/lunatic-local/pulls) for changes intended for the original project.

Keep [LunaRoute](https://github.com/lunaroute/lunatic-local) as a fetch-only remote. To configure a fresh clone of the fork:

```sh
git remote add upstream https://github.com/lunaroute/lunatic-local.git
git remote set-url --push upstream /dev/null
git config remote.pushDefault origin
gh repo set-default mattmireles/lunatic-local
```

Review upstream changes before merging into the fork. Start each contribution from the latest upstream commit so it includes only the relevant code, tests and documentation. Keep fork research and coordination files out of these branches.

```sh
git fetch upstream
git log --oneline main..upstream/main
git switch --no-track -c fix/topic upstream/main
# After committing and verifying the change
git diff --stat upstream/main...HEAD
git push -u origin HEAD
gh pr create --repo lunaroute/lunatic-local --base main --head mattmireles:fix/topic
```

On macOS, check the Metal build and test targets with `cargo check --workspace --tests --locked --features metal`. Run the affected tests separately. For performance changes, compare the same checkpoint, hardware, prompt, sampling settings and cache state. Report time to first token separately from decode throughput and check output quality.
