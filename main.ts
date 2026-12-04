// Undervisited Radar: rank the Roblox games under 25,000 visits most likely to
// pass 100,000 visits within the 30 days after the snapshot.
//
// Method (fitted offline on the kit's 12 public practice snapshots, 2,325
// eligible games, 68 breakouts; leave-one-week-out CV mean score 0.599, 10/12
// cases pass at bar 0.4):
//   - A logistic model scores every eligible game from 24 features of its
//     14-day history: spike-cleaned recent level, log-linear growth slope,
//     second-half/first-half ratio, recency, favorites share, session length,
//     age, week drift, spike size, a geometric growth projection against the
//     visits still needed, new-launch flags, and their interactions.
//   - A one-day spike (a single huge day that fades) is cleaned out before any
//     level or slope is measured, so spike games do not crowd out steady
//     growers. Flat games that only start rising after the snapshot are
//     unpredictable by design and are not chased.
//   - The week's platform drift is the median last-3/first-3 daily ratio over
//     the established (>=25k visits) games. In the practice set, weeks where
//     nothing broke out drift 0.75-0.79 while quiet weeks drift 0.89+; below
//     0.85 the entry answers an empty list (an empty list scores 1 when
//     nothing broke out, and any pick scores 0).
//   - Otherwise the list length is chosen by expected score under the
//     competition's own DCG-style formula, using the calibrated expected
//     breakout count (0.7 x the summed probabilities), and at least the single
//     likeliest game is always listed in a non-gated week.
// Node 22, standard library only. Deterministic: no randomness, no clock, no
// network, no environment reads beyond the input/output directories.
// For every <id>.in in the input directory it writes <id>.out.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Logistic weights, fitted on the 12 public practice snapshots (see header).
// Feature order: level, slope10, half, recency, fav, session, logDays, drift,
// nz, logSpike, proj, newLaunch, levelXSlope, levelXHalf, slopeX Fav,
// slopeXSession, newLaunchXDrift, projXDrift, logVisits, logFavorites,
// consistency, slope2, momentum, levelX Fav.
const MU = [1.583495, 0.324427, 0.110861, -0.028333, 0.052467, 1.389871, 3.572775, 1.006029, 0.852258, 1.128804, -4.051646, 0.127312, 0.771616, 0.26008, 0.167234, 0.431431, 0.126335, -4.033861, 3.50054, 2.15799, 0.467134, 0.022274, -0.034952, 0.832655];
const SD = [0.886865, 0.871694, 0.449871, 0.248787, 0.029847, 0.774814, 1.581743, 0.212625, 0.287697, 1.078531, 2.607418, 0.333322, 2.096018, 0.998068, 0.527722, 1.359875, 0.338616, 2.745541, 0.571093, 0.614314, 0.125845, 0.639431, 0.342429, 0.714807];
const COEF = [0.191773, -0.259347, 0.299037, 0.32464, 0.212619, 0.227541, -0.439685, 0.576509, 0.267315, 0.154361, 0.036576, 0.227184, -0.191416, 0.739065, 0.01603, -0.006444, 0.503174, -0.035674, 0.215912, 0.407245, 0.468143, -0.218409, -0.186546, 0.03679];
const BIAS = -4.561812;
const DRIFT_GATE = 0.85;
const BHAT_SCALE = 0.7;

interface Game {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
}

const clamp = (x: number, lo: number, hi: number): number => Math.min(hi, Math.max(lo, x));

/** Median with Python statistics.median semantics (average of the two middles). */
function median(xs: number[]): number {
  if (xs.length === 0) return 0;
  const s = [...xs].sort((a, b) => a - b);
  const m = Math.floor(s.length / 2);
  return s.length % 2 === 1 ? s[m] as number : ((s[m - 1] as number) + (s[m] as number)) / 2;
}

const mean = (xs: number[]): number => (xs.length === 0 ? 0 : xs.reduce((a, b) => a + b, 0) / xs.length);

/** Log-linear slope of log(d+1) on the day index. */
function logSlope(ys: number[]): number {
  const n = ys.length;
  if (n < 2) return 0;
  const xs = ys.map((_, i) => i);
  const mx = mean(xs);
  const my = mean(ys);
  let num = 0;
  let den = 0;
  for (let i = 0; i < n; i++) {
    num += (xs[i] as number - mx) * (ys[i] as number - my);
    den += (xs[i] as number - mx) ** 2;
  }
  return den === 0 ? 0 : num / den;
}

/**
 * Spike-cleaned daily series: a day more than 3x the median of the other days
 * (and over 50) is replaced by that median, so one viral day cannot fake a
 * level or a trend.
 */
function clean(d: number[]): number[] {
  return d.map((v, i) => {
    const others = d.filter((_, j) => j !== i);
    const m = median(others);
    return v > 3 * Math.max(m, 1) && v > 50 ? m : v;
  });
}

function features(g: Game, drift: number): number[] {
  const d = g.daily_visits;
  const dc = clean(d);
  const n = d.length;
  const level = mean(dc.slice(-3));
  const last1 = dc[n - 1] ?? 0;
  const slope = clamp(logSlope(dc.map((v) => Math.log(v + 1))), -0.05, 0.3);
  const half = clamp(Math.log((mean(dc.slice(-7)) + 1) / (mean(dc.slice(0, 7)) + 1)), -1, 1.5);
  const fav = g.favorites / Math.max(g.visits, 1);
  const sess = g.avg_session_min;
  const days = Math.max(g.days_since_release, 1);
  const nz = d.filter((v) => v > 0).length;
  const need = (100000 - g.visits) / 30;
  // Geometric projection: the slope keeps compounding (decaying 3%/day) for
  // up to 20 days, then the level holds flat for the rest of the 30 days.
  let tot = 0;
  let lv = 1;
  let r = slope;
  for (let t = 1; t <= 30; t++) {
    if (t <= 20) {
      lv *= 1 + r;
      r *= 0.97;
    }
    tot += lv;
  }
  const proj = Math.log(Math.max(level * (tot / 30), 1) / Math.max(need, 1));
  const spike = Math.max(...d) / Math.max(median(d), 1);
  const newLaunch = nz <= 4 ? 1 : 0;
  // Consistency: share of day-over-day rises among nonzero consecutive pairs.
  let ups = 0;
  let pairs = 0;
  for (let i = 1; i < dc.length; i++) {
    const a = dc[i - 1] as number;
    const b = dc[i] as number;
    if (a > 0 && b > 0) {
      pairs++;
      if (b > a) ups++;
    }
  }
  const consistency = pairs === 0 ? 0.5 : ups / pairs;
  const slope2 = clamp(logSlope(dc.slice(-7).map((v) => Math.log(v + 1))), -0.2, 0.5);
  const momentum = Math.log((last1 + 1) / (mean(dc.slice(-4, -1)) + 1));
  const l3 = Math.log10(level + 1);
  const s10 = slope * 10;
  return [
    l3, s10, half, Math.log((last1 + 1) / (level + 1)), fav, sess / 10,
    Math.log(days), drift, nz / 14, Math.log(Math.min(spike, 20)),
    proj, newLaunch,
    l3 * s10, l3 * half, s10 * fav * 10, s10 * (sess / 10),
    newLaunch * drift, proj * drift,
    Math.log10(g.visits + 1), Math.log10(g.favorites + 1), consistency,
    slope2 * 10, momentum, l3 * fav * 10,
  ];
}

function probability(g: Game, drift: number): number {
  const f = features(g, drift);
  let z = BIAS;
  for (let j = 0; j < f.length; j++) {
    z += COEF[j] as number * ((f[j] as number - MU[j] as number) / SD[j] as number);
  }
  const c = clamp(z, -30, 30);
  return 1 / (1 + Math.exp(-c));
}

/** Platform drift: median last-3/first-3 daily ratio over established games. */
function weekDrift(games: Game[]): number {
  const big = games.filter((g) => g.visits >= 25000);
  if (big.length === 0) return 1;
  return median(big.map((g) => {
    const first = mean(g.daily_visits.slice(0, 3));
    const last = mean(g.daily_visits.slice(-3));
    return first > 0 ? last / first : 1;
  }));
}

const W = (i: number): number => 1 / Math.log2(i + 2); // rank i (0-based) weight

function rank(snapshot: { games: Game[] }): string[] {
  const games = snapshot.games.filter((g) => typeof g.id === 'string' && Number.isFinite(g.visits));
  const drift = weekDrift(games);
  if (drift < DRIFT_GATE) return [];
  const scored = games
    .filter((g) => g.visits < 25000 && Array.isArray(g.daily_visits) && g.daily_visits.length > 0)
    .map((g) => ({ id: g.id, p: probability(g, drift) }))
    .sort((a, b) => (b.p - a.p) || (a.id < b.id ? -1 : a.id > b.id ? 1 : 0));
  if (scored.length === 0) return [];
  const bhat = scored.reduce((s, c) => s + c.p, 0) * BHAT_SCALE;
  // Pick the list length maximising the expected score under the
  // competition's own formula; never answer empty in a non-gated week.
  const top = scored.slice(0, 10);
  let bestK = 1;
  let bestE = -1;
  for (let k = 1; k <= top.length; k++) {
    const denN = Math.max(k, Math.min(10, Math.round(bhat)));
    let den = 0;
    for (let i = 0; i < denN; i++) den += W(i);
    let gain = 0;
    for (let i = 0; i < k; i++) gain += (top[i] as { p: number }).p * W(i);
    const e = den === 0 ? 0 : gain / den;
    if (e > bestE) {
      bestE = e;
      bestK = k;
    }
  }
  return top.slice(0, bestK).map((c) => c.id);
}

function processFile(inPath: string, outPath: string): void {
  let text = readFileSync(inPath, 'utf8');
  if (text.charCodeAt(0) === 0xfeff) text = text.slice(1);
  let ranked: string[] = [];
  try {
    const snap = JSON.parse(text) as { games?: unknown };
    if (snap && Array.isArray(snap.games)) {
      const games: Game[] = (snap.games as Record<string, unknown>[])
        .map((g) => ({
          id: String(g.id ?? ''),
          visits: Number(g.visits ?? 0),
          favorites: Number(g.favorites ?? 0),
          avg_session_min: Number(g.avg_session_min ?? 0),
          days_since_release: Number(g.days_since_release ?? 1),
          daily_visits: (Array.isArray(g.daily_visits) ? g.daily_visits : []).map((v) => Number(v ?? 0)),
        }))
        .filter((g) => g.id !== '' && g.daily_visits.every((v) => Number.isFinite(v)));
      ranked = rank({ games });
    }
  } catch {
    ranked = [];
  }
  writeFileSync(outPath, `${JSON.stringify({ ranked })}\n`);
}

function main(): void {
  mkdirSync(OUTPUT_DIR, { recursive: true });
  let files: string[] = [];
  try {
    files = readdirSync(INPUT_DIR).filter((f) => f.endsWith('.in')).sort();
  } catch {
    return;
  }
  for (const f of files) {
    processFile(join(INPUT_DIR, f), join(OUTPUT_DIR, f.replace(/\.in$/, '.out')));
  }
}

main();
