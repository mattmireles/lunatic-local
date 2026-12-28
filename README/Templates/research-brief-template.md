# [Topic] — Research Brief

**Kind:** create-guide | find-papers
**Date:** YYYY-MM-DD
**Status:** Draft
**Destination:** ingested guide `README/Guides/...` or paper
`README/Papers/`
**Brief file:** `README/Guides/.briefs/<slug>-create-guide-brief.md` or
`README/Guides/.briefs/<slug>-find-papers-brief.md`

## Topic

One-line domain subject. Pass as `--topic`.

## Context

Ground truth the external researcher cannot see: pinned versions, hardware,
closed hypotheses, measured numbers that are facts. Not a request for advice.

For **find-papers**, also list existing `README/Papers/` titles, DOIs, and
normalized arXiv ids, plus obvious corpus gaps, so the researcher returns new
papers instead of duplicates.

## Primary research goal

What external knowledge to synthesize. Not a go/no-go for this repo.

- **create-guide:** a reusable implementation and debugging field guide.
- **find-papers:** every paper that clears the relevance bar, for full-text
  ingestion, not a literature review. Never cap the count.

## Questions

- [Factual / practice question. Not "should we ship X?"]
- [More only where the ask splits into useful independent questions]

## Source priorities

Optional. Docs, repos, papers, issue trackers. Travels with this file as
`--context-file`; do not also pass `--source-hints`.

## Avoid or treat skeptically

Optional. Travels with this file as `--context-file`; do not also pass
`--avoid-sources`.

## Launch

Pass only the flags for this Kind. Extra Kind flags make the runner reject
the run.

- `--context-file`: this file
- `--questions-file`: the questions above, one per line, in a `.txt` beside it
  (omit when there is none)
- `--target-repo`: Borg
- `--target-guide-path`: `README/Guides/...` (create-guide only)
- `--target-paper-directory`: `README/Papers` (find-papers only)
- `--accelerated`: only when the owner asks

## Do not ask

- Should we ship, launch, promote, or run this campaign arm?
- Is this the right next experiment given our numbers?
- Write a literature review (find-papers) or a product roadmap (create-guide)
- UX, copy, API-shape, timeout, or policy judgment
