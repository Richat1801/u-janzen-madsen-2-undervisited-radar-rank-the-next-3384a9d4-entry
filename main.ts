// SPDX-License-Identifier: MIT
// Undervisited Radar: rank the Roblox games most likely to break out.
//
// Reads one snapshot from /input/<id>.in and writes {"ranked": [...]} to
// /output/<id>.out. A game is eligible below 25,000 visits; it breaks out
// when its visits plus the next 30 days reach 100,000.
//
// Model: a logistic regression fitted offline on the 12 public practice
// snapshots (weights embedded below). Features per game: recent level
// (spike-cleaned), log-linear growth slope and its recent-window variant,
// a geometric 30-day projection relative to the visits still needed,
// favorites share and session length (staying power), age, spike size, and
// within-snapshot z-scores so games are judged against their week's peers.
// The week's platform drift (regression slope of log total daily visits)
// gates the answer: in a week with no platform growth the model returns an
// empty list, which is the only correct answer when nothing breaks out.

import { readdirSync, readFileSync, writeFileSync, mkdirSync } from "node:fs";
import { basename, join } from "node:path";

interface Game {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min?: number;
  days_since_release?: number;
  daily_visits: number[];
}

const FNAMES = [
  "logVisits", "favShare", "sess", "logAge", "logLast7", "logLast3",
  "slope", "slopeRecent", "ratio", "logSpike", "logProjRatio", "projRatio",
  "zSlope", "zLast7", "zProj", "zFav", "zSess", "slopeXfav", "slopeXsess",
];
const W = [
  -0.7962, -0.2248, -0.8221, 0.3031, -0.3716, 1.946, 0.7102, 0.1696,
  0.9469, -0.8106, 3.0325, -0.5351, -1.8574, 0.7972, -1.064, 0.6024,
  1.23, 0.2052, -0.2069,
];
const BIAS = -4.171;
const MEAN = [
  8.0603, 0.0525, 13.8987, 3.6517, 4.5268, 4.6331, 0.1181, 0.1868,
  2.9015, 1.9607, -2.1211, 3.2214, 0, 0, 0, 0, 0, 0.0622, 0.1587,
];
const SD = [
  1.315, 0.0298, 7.7481, 1.4809, 1.4219, 1.4679, 0.2036, 0.462, 3.3535,
  1.905, 2.8974, 9.5654, 1, 1, 1, 1, 1, 0.1308, 0.3296,
];
const TAU = 0.5;
const DRIFT_GATE = 0.004;

function median(a: number[]): number {
  const s = [...a].sort((x, y) => x - y);
  return s[Math.floor(s.length / 2)];
}
function mean(a: number[]): number {
  return a.reduce((x, y) => x + y, 0) / Math.max(1, a.length);
}

function rawFeatures(g: Game): Record<string, number> {
  const d = g.daily_visits;
  const n = d.length;
  const med = median(d);
  const mx = Math.max(...d);
  const clean = med > 0 ? d.map((v) => Math.min(v, 3 * med)) : [...d];
  const last3 = mean(clean.slice(-3));
  const last7 = mean(clean.slice(-7));
  const half = Math.floor(n / 2);
  const ratio = Math.min(10, mean(clean.slice(half)) / Math.max(1, mean(clean.slice(0, half))));
  const ys = clean.map((v) => Math.log1p(v));
  const xm = (n - 1) / 2;
  const ym = mean(ys);
  let num = 0;
  let den = 0;
  for (let i = 0; i < n; i++) {
    num += (i - xm) * (ys[i] - ym);
    den += (i - xm) ** 2;
  }
  const slope = den > 0 ? num / den : 0;
  const r = Math.max(-0.05, Math.min(0.25, Math.exp(slope) - 1));
  let proj = 0;
  let lvl = last7;
  for (let t = 0; t < 30; t++) {
    proj += lvl;
    lvl *= 1 + r;
  }
  const need = Math.max(1, 100000 - g.visits);
  const ys6 = clean.slice(-6).map((v) => Math.log1p(v));
  const ym6 = mean(ys6);
  let n3 = 0;
  let d3 = 0;
  for (let i = 0; i < ys6.length; i++) {
    n3 += (i - 2.5) * (ys6[i] - ym6);
    d3 += (i - 2.5) ** 2;
  }
  const slopeRecent = d3 > 0 ? n3 / d3 : 0;
  return {
    logVisits: Math.log1p(g.visits),
    favShare: g.visits > 0 ? g.favorites / g.visits : 0,
    sess: g.avg_session_min ?? 0,
    logAge: Math.log1p(g.days_since_release ?? 1),
    logLast7: Math.log1p(last7),
    logLast3: Math.log1p(last3),
    slope,
    slopeRecent,
    ratio,
    logSpike: Math.log1p(mx / Math.max(1, med)),
    logProjRatio: Math.log(Math.max(1e-6, proj / need)),
    projRatio: proj / need,
  };
}

function driftSlope(games: Game[]): number {
  const T = Math.max(...games.map((g) => g.daily_visits.length));
  const tot = new Array<number>(T).fill(0);
  for (const g of games) {
    for (let t = 0; t < g.daily_visits.length; t++) tot[t] += g.daily_visits[t];
  }
  const ys = tot.map((v) => Math.log1p(v));
  const xm = (T - 1) / 2;
  const ym = mean(ys);
  let num = 0;
  let den = 0;
  for (let i = 0; i < T; i++) {
    num += (i - xm) * (ys[i] - ym);
    den += (i - xm) ** 2;
  }
  return den > 0 ? num / den : 0;
}

function findInput(): { id: string; path: string } {
  const arg = process.argv[2];
  if (arg) {
    if (arg.endsWith(".in")) return { id: basename(arg, ".in"), path: arg };
    const p = join("/input", `${arg}.in`);
    return { id: arg, path: p };
  }
  const files = readdirSync("/input").filter((f) => f.endsWith(".in")).sort();
  if (files.length === 0) throw new Error("no .in file in /input");
  return { id: basename(files[0], ".in"), path: join("/input", files[0]) };
}

function main(): void {
  const { id, path } = findInput();
  const snap = JSON.parse(readFileSync(path, "utf8")) as { games: Game[] };
  const games = snap.games;
  const drift = driftSlope(games);
  const elig = games.filter((g) => g.visits < 25000);
  const raws = elig.map(rawFeatures);
  const rel: Record<string, { m: number; s: number }> = {};
  for (const fn of ["slope", "logLast7", "logProjRatio", "favShare", "sess"]) {
    const vals = raws.map((r) => r[fn]);
    const m = mean(vals);
    const s = Math.sqrt(mean(vals.map((v) => (v - m) ** 2))) || 1;
    rel[fn] = { m, s };
  }
  const scored = elig.map((g, i) => {
    const f: Record<string, number> = { ...raws[i] };
    f.zSlope = (f.slope - rel.slope.m) / rel.slope.s;
    f.zLast7 = (f.logLast7 - rel.logLast7.m) / rel.logLast7.s;
    f.zProj = (f.logProjRatio - rel.logProjRatio.m) / rel.logProjRatio.s;
    f.zFav = (f.favShare - rel.favShare.m) / rel.favShare.s;
    f.zSess = (f.sess - rel.sess.m) / rel.sess.s;
    f.slopeXfav = f.slope * f.favShare * 10;
    f.slopeXsess = (f.slope * f.sess) / 10;
    let z = BIAS;
    for (let j = 0; j < FNAMES.length; j++) {
      z += (W[j] * (f[FNAMES[j]] - MEAN[j])) / SD[j];
    }
    return { id: g.id, p: 1 / (1 + Math.exp(-z)) };
  });
  scored.sort((a, b) => b.p - a.p || (a.id < b.id ? -1 : 1));
  let picks = scored.filter((s) => s.p >= TAU).slice(0, 10).map((s) => s.id);
  if (drift < DRIFT_GATE) picks = [];
  mkdirSync("/output", { recursive: true });
  writeFileSync(join("/output", `${id}.out`), JSON.stringify({ ranked: picks }));
}

main();
