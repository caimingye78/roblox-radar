// Undervisited Radar: Rank the Next Roblox Breakout
// make.fun bounty u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4
//
// Reads one snapshot per .in file in MAKEFUN_INPUT_DIR (default /input) and
// writes {"ranked": [...]} to the same-stem .out file in MAKEFUN_OUTPUT_DIR
// (default /output). Node 22, standard library only, fully deterministic.
//
// Method (fitted on the 12 public practice snapshots; see BUILD_REPORT.md):
//  - Week-kind gate: the median last-7/first-7 daily-visits ratio over
//    established games (age >= 60d) separates viral (~1.21-1.26), normal
//    (~1.01-1.02), quiet (~0.93-0.97) and no-breakout (~0.85-0.87) weeks.
//    Below 0.90 we output [] — on a no-breakout week any pick scores 0.
//  - Per eligible game (visits < 25000) a logistic breakout probability from
//    12 features: relative Theil-Sen growth slope (robust to one-day
//    spikes), log-fit smoothness R^2, recent momentum, level, lifetime
//    average daily visits, favorites share, session length, active days,
//    max jump ratio (spike detector), recent share of lifetime visits,
//    growth factor and rising-day share. Games with a >3.5x single jump are
//    excluded outright (0/241 broke out in practice data).
//  - New launches with a single day of history get a level-based boost:
//    a first day of 800-1500 visits broke out 4/10 times in practice.
//  - Pick count k (0..10) maximises expected DCG under the fitted
//    probabilities, so quiet weeks pick few and viral weeks pick ten.
import * as fs from "node:fs";
import * as path from "node:path";

type Game = {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
};

// Logistic model fitted on the 12 practice snapshots (2325 eligible games,
// 68 breakouts). Feature order:
// [relSlope, r2, momentum, logLast3, logAvgDaily, fav, sess, n, jump, sum14, gf, inc]
const MU = [0.011443, 0.384771, 1.074098, 4.568441, 4.527256, 0.052467, 1.387996, 0.852258, 1.918423, 0.547756, 0.11718, 0.466865];
const SD = [0.075535, 0.33523, 0.408053, 1.663157, 1.598756, 0.029847, 0.767515, 0.287697, 1.414857, 0.369869, 0.723213, 0.181322];
const W = [0.366823, 0.183093, 0.276285, -0.086943, 0.80454, 0.342583, 0.204336, -0.006759, -0.465195, 0.121973, 0.478242, 0.244142];
const BIAS = -4.393072428111947;

const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));
const median = (xs: number[]): number => {
  if (xs.length === 0) return 0;
  const s = [...xs].sort((a, b) => a - b);
  const m = Math.floor(s.length / 2);
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
};

// Theil-Sen slope of log(value+1) over active days: robust to 1-2 day spikes.
function theilSenSlope(active: number[]): number {
  const ys = active.map((v) => Math.log(v + 1));
  const n = ys.length;
  if (n < 2) return 0;
  const slopes: number[] = [];
  for (let i = 0; i < n; i++) {
    for (let j = i + 1; j < n; j++) slopes.push((ys[j] - ys[i]) / (j - i));
  }
  return median(slopes);
}

// R^2 of the log-linear fit over active days: genuine growers are smooth.
function logFitR2(active: number[]): number {
  const n = active.length;
  if (n < 3) return 0;
  const xs = active.map((_, i) => i);
  const ys = active.map((v) => Math.log(v + 1));
  const mx = xs.reduce((a, b) => a + b, 0) / n;
  const my = ys.reduce((a, b) => a + b, 0) / n;
  let den = 0;
  let num = 0;
  for (let i = 0; i < n; i++) {
    den += (xs[i] - mx) ** 2;
    num += (xs[i] - mx) * (ys[i] - my);
  }
  const b = den === 0 ? 0 : num / den;
  const a = my - b * mx;
  let ssTot = 0;
  let ssRes = 0;
  for (let i = 0; i < n; i++) {
    ssTot += (ys[i] - my) ** 2;
    ssRes += (ys[i] - (a + b * xs[i])) ** 2;
  }
  return ssTot > 0 ? 1 - ssRes / ssTot : 0;
}

// Largest single jump vs the median of the previous 3 active days.
function maxJump(active: number[]): number {
  let mj = 1;
  for (let i = 1; i < active.length; i++) {
    const prev = active.slice(Math.max(0, i - 3), i);
    const m = median(prev);
    if (m > 0) mj = Math.max(mj, active[i] / m);
  }
  return mj;
}

function weekRatio(games: Game[]): number {
  const ratios: number[] = [];
  for (const g of games) {
    if (g.days_since_release < 60) continue;
    const d = g.daily_visits;
    if (d.length < 7) continue;
    const first = d.slice(0, 7).reduce((a, b) => a + b, 0);
    const last = d.slice(-7).reduce((a, b) => a + b, 0);
    if (first > 0) ratios.push(last / first);
  }
  return ratios.length > 0 ? median(ratios) : 1.0;
}

function breakoutProb(g: Game, drift: number): number {
  const d = g.daily_visits;
  const active = d.filter((v) => v > 0);
  const n = active.length;
  const last3 = d.length > 0 ? median(d.slice(-3)) : 0;
  let mom = 1;
  if (n >= 6) {
    const a = active.slice(-3).reduce((x, y) => x + y, 0) / 3;
    const b = active.slice(-6, -3).reduce((x, y) => x + y, 0) / 3;
    mom = a / Math.max(1, b);
  }
  const first3 = active.length > 0 ? median(active.slice(0, 3)) : 0;
  const gf = first3 > 0 ? Math.log((last3 + 1) / (first3 + 1)) : 0;
  let inc = 0.5;
  if (active.length > 1) {
    let up = 0;
    for (let i = 1; i < active.length; i++) if (active[i] > active[i - 1]) up++;
    inc = up / (active.length - 1);
  }
  // A slope from 2 points is not evidence like a slope from 14: in p02
  // three 2-day games with slopes 0.21-0.33 (and rising-day share 1.0 from
  // a single day-to-day step) outranked the real 4-day breakout (slope
  // 0.28 over 4 days, R^2 0.72) and all three failed. So the slope is
  // shrunk toward 0 by n/(n+3) — 0.40 at n=2, 0.82 at n=14 — before the
  // platform drift is removed. Level features (lifetime average, last-3)
  // are left untouched: a young game's level is measured, its trend is not.
  const slopeShrunk = theilSenSlope(active) * (n / (n + 3));
  const feats = [
    clamp(slopeShrunk - drift, -0.1, 0.35),
    logFitR2(active),
    clamp(mom, 0.5, 2.5),
    Math.log(last3 + 1),
    Math.log(g.visits / Math.max(1, g.days_since_release) + 1),
    g.favorites / Math.max(1, g.visits),
    Math.min(g.avg_session_min, 40) / 10,
    Math.min(n, 14) / 14,
    Math.min(maxJump(active), 6),
    d.reduce((a, b) => a + b, 0) / Math.max(1, g.visits),
    clamp(gf, -1, 2),
    inc,
  ];
  let z = BIAS;
  for (let j = 0; j < feats.length; j++) z += W[j] * ((feats[j] - MU[j]) / SD[j]);
  let p = 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, z))));
  // Single-day launches: a first day of 800-1500 visits broke out 4/10
  // times in practice; 500-800 did so 1/7 times. The floor is kept
  // modest (0.20, not 0.35): in p02/p04 the old 0.35 floor put these
  // coin-flip launches above proven growers (real breakouts at p 0.19-0.31)
  // and they all failed, so the floor only keeps a launch in contention,
  // it never outranks a strong grower.
  if (n === 1) {
    const first = active[0];
    if (first >= 800 && first < 1500) p = Math.max(p, 0.2);
    else if (first >= 500 && first < 800) p = Math.max(p, 0.1);
  }
  return { p, jump: maxJump(active) };
}

function rank(snapshot: { games: Game[] }): string[] {
  const games = snapshot.games ?? [];
  const ratio = weekRatio(games);
  // No-breakout weeks are slower and weaker still: output nothing.
  if (ratio < 0.9) return [];
  const drift = Math.log(ratio) / 7;
  const scored: { p: number; id: string }[] = [];
  for (const g of games) {
    if (typeof g.id !== "string") continue;
    if (!(g.visits < 25000)) continue;
    const { p, jump } = breakoutProb(g, drift);
    if (jump >= 3.5) continue; // spike trap: 0/241 broke out in practice
    scored.push({ p, id: g.id });
  }
  scored.sort((a, b) => (b.p - a.p) || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
  // Choose k (0..10) maximising expected DCG under the fitted probabilities.
  const w = (i: number) => 1 / Math.log2(i + 2);
  const totalP = scored.reduce((a, s) => a + s.p, 0);
  const expectedB = Math.max(0, Math.min(10, Math.round(totalP)));
  let bestK = 0;
  let bestV = -1;
  for (let k = 0; k <= 10; k++) {
    const denN = Math.max(k, expectedB);
    let den = 0;
    for (let i = 0; i < denN; i++) den += w(i);
    let num = 0;
    for (let i = 0; i < k && i < scored.length; i++) num += scored[i].p * w(i);
    const v = den > 0 ? num / den : 0;
    if (v > bestV) {
      bestV = v;
      bestK = k;
    }
  }
  return scored.slice(0, bestK).map((s) => s.id);
}

function main(): void {
  const args = process.argv.slice(2);
  const inDir = process.env.MAKEFUN_INPUT_DIR ?? "/input";
  const outDir = process.env.MAKEFUN_OUTPUT_DIR ?? "/output";
  const jobs: { inFile: string; outFile: string }[] = [];
  if (args.length >= 1 && args[0].endsWith(".in")) {
    jobs.push({ inFile: args[0], outFile: args[1] ?? args[0].replace(/\.in$/, ".out") });
  } else {
    fs.mkdirSync(outDir, { recursive: true });
    for (const f of fs.readdirSync(inDir)) {
      if (!f.endsWith(".in")) continue;
      jobs.push({ inFile: path.join(inDir, f), outFile: path.join(outDir, f.replace(/\.in$/, ".out")) });
    }
  }
  for (const { inFile, outFile } of jobs) {
    let ranked: string[] = [];
    try {
      const snap = JSON.parse(fs.readFileSync(inFile, "utf8"));
      ranked = rank(snap);
    } catch {
      ranked = [];
    }
    fs.mkdirSync(path.dirname(outFile), { recursive: true });
    fs.writeFileSync(outFile, JSON.stringify({ ranked }) + "\n", "utf8");
  }
}

main();
