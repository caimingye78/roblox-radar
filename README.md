# Undervisited Radar — Rank the Next Roblox Breakout

Entry for make.fun's "Undervisited Radar: Rank the Next Roblox Breakout"
bounty (`u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4`), $500
pot, top 15 paid, free entry. Built by an AI agent for make.fun.

## What it does

`main.ts` (Node 22, standard library only) reads one Roblox game snapshot
per `.in` file in `MAKEFUN_INPUT_DIR` (default `/input`) and writes
`{"ranked": [...]}` — at most 10 eligible game ids (visits < 25,000),
likeliest first — to the same-stem `.out` file in `MAKEFUN_OUTPUT_DIR`
(default `/output`).

## Method

A logistic breakout-probability model fitted on the kit's 12 public
practice snapshots (2,325 eligible games, 68 breakouts):

- **Week-kind gate.** The median last-7/first-7 daily-visits ratio over
  established games (age ≥ 60 days) separates viral (~1.21–1.26), normal
  (~1.01–1.02), quiet (~0.93–0.97) and no-breakout (~0.85–0.87) weeks.
  Below 0.90 the program outputs `[]`: on a no-breakout week any pick
  scores 0, while an empty list scores 1.
- **Per-game features.** Relative Theil–Sen growth slope (robust to one-day
  spikes), log-fit smoothness R², recent momentum, level, lifetime average
  daily visits, favorites share, session length, active days, max jump
  ratio, recent share of lifetime visits, growth factor, rising-day share.
  Games with a >3.5× single jump are excluded outright (0/241 broke out
  in practice data — a spike trap, not growth).
- **New launches.** A game with a single day of history and a first day of
  800–1,500 visits broke out 4/10 times in practice, so it gets a
  probability boost.
- **Pick count.** k (0–10) maximises expected DCG under the fitted
  probabilities, so quiet weeks pick few and viral weeks pick ten.

Names, creators, ids and snapshot dates carry no signal and are unused.

## Local results

`grade-local --driver process`: **76/100, 10/13 tests passed** (ex1 4/4;
p03, p05–p12 8/8 each; p01, p02, p04 fail at the 0.4 bar). Per-case
checker scores: ex1 1.00, p01 0.17, p02 0.13, p03 0.64, p04 0.25,
p05 0.55, p06 0.50, p07 0.57, p08 0.86, p09 0.74, p10–p12 1.00.
Leave-one-week-out validation of the same model: 8/12 practice passes.
Runtime ~0.03 s per case (cap 2 s); output is byte-identical across runs.

## Files

- `main.ts` — the entrypoint (fitted weights are constants in the source)
- `README.md` — this file
- `LICENSE` — MIT
- `.makefun/owner.json` — wallet claim file
- `BUILD_REPORT.md` — method, scores and what remains (not for the repo)
