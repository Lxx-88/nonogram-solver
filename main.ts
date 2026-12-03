// Nonogram solver.
//
// Three phases, all deterministic (budgets are counted in work units, never
// in wall-clock time, and the only randomness is a fixed-seed PRNG, so two
// runs over the same set write byte-identical answers):
//
// 1. Exact line solving. Every row/column clue is compiled into a small DFA
//    (states: blocks closed, run length of the current block). A forward /
//    backward reachability pass over a line's DFA forces every cell that all
//    consistent completions agree on, and detects contradictions. Lines are
//    propagated to a fixed point.
// 2. Depth-first search with probing at every node: each unknown cell is
//    tried both ways under propagation; a value that contradicts is ruled
//    out, cells both trials agree on are set, and the search branches on the
//    tightest line. This settles every puzzle that local inference can reach.
// 3. For the largest, loosest puzzles, a min-flips local search: coordinate
//    descent that re-places whole rows optimally against the columns' DFA
//    flip distances, then simulated annealing on the same objective (the sum
//    over all lines of the DFA distance to the nearest valid line). Any grid
//    it brings to distance zero is a solution; otherwise the best grid found
//    is answered, always in the stated format.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;
const INF = 1e9;

/** puzzle.txt: "<width> <height>", then the row clues, then the column clues; "0" is an empty clue. */
function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (s) => {
    const t = (s ?? '0').trim();
    return t === '' || t === '0' ? [] : t.split(/\s+/).map(Number);
  };
  const rows = [];
  const cols = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x]));
  return { width, height, rows, cols };
}

/**
 * Compile one clue into a DFA. State (j, t): j blocks are fully placed and
 * closed by a gap; the current block (index j) has t filled cells so far,
 * t = 0 meaning "in a gap".
 */
function buildLine(clue) {
  const k = clue.length;
  const ids = new Map();
  const js = [];
  const ts = [];
  const sid = (j, t) => {
    const key = j * 4096 + t;
    let v = ids.get(key);
    if (v === undefined) {
      v = js.length;
      ids.set(key, v);
      js.push(j);
      ts.push(t);
    }
    return v;
  };
  sid(0, 0);
  for (let s = 0; s < js.length; s++) {
    const j = js[s];
    const t = ts[s];
    if (t === 0) {
      sid(j, 0);
      if (j < k) sid(j, 1);
    } else if (t === clue[j]) {
      sid(j + 1, 0);
    } else {
      sid(j, t + 1);
    }
  }
  const S = js.length;
  const onF = new Int32Array(S).fill(-1);
  const onE = new Int32Array(S).fill(-1);
  const accept = new Uint8Array(S);
  for (let s = 0; s < S; s++) {
    const j = js[s];
    const t = ts[s];
    if (t === 0) {
      onE[s] = sid(j, 0);
      if (j < k) onF[s] = sid(j, 1);
    } else if (t === clue[j]) {
      onE[s] = sid(j + 1, 0);
    } else {
      onF[s] = sid(j, t + 1);
    }
    if ((j === k && t === 0) || (k > 0 && j === k - 1 && t === clue[k - 1])) accept[s] = 1;
  }
  return { S, onF, onE, accept, start: sid(0, 0) };
}

function prepare(p) {
  const { width: W, height: H } = p;
  const lines = [];
  for (let y = 0; y < H; y++) {
    const pos = new Int32Array(W);
    for (let x = 0; x < W; x++) pos[x] = y * W + x;
    lines.push({ dfa: buildLine(p.rows[y]), pos, isRow: true, n: W });
  }
  for (let x = 0; x < W; x++) {
    const pos = new Int32Array(H);
    for (let y = 0; y < H; y++) pos[y] = y * W + x;
    lines.push({ dfa: buildLine(p.cols[x]), pos, isRow: false, n: H });
  }
  const maxN = Math.max(W, H);
  let maxS = 0;
  for (const L of lines) maxS = Math.max(maxS, L.dfa.S);
  return {
    W,
    H,
    lines,
    maxS,
    F: Array.from({ length: maxN + 1 }, () => new Uint8Array(maxS)),
    B: Array.from({ length: maxN + 1 }, () => new Uint8Array(maxS)),
    vals: new Int8Array(maxN),
    canF: new Uint8Array(maxN),
    canE: new Uint8Array(maxN),
    work: 0,
  };
}

/** Exact line analysis: -1 on contradiction, else pz.canF/canE hold each cell's possible values. */
function analyse(pz, L) {
  const { n } = L;
  const { S, onF, onE, accept, start } = L.dfa;
  const { F, B, vals, canF, canE } = pz;
  F[0].fill(0);
  F[0][start] = 1;
  for (let i = 0; i < n; i++) {
    const cur = F[i];
    const nxt = F[i + 1];
    nxt.fill(0);
    const v = vals[i];
    let any = false;
    for (let s = 0; s < S; s++) {
      if (!cur[s]) continue;
      if (v !== EMPTY) {
        const t = onF[s];
        if (t >= 0) {
          nxt[t] = 1;
          any = true;
        }
      }
      if (v !== FILLED) {
        const t = onE[s];
        if (t >= 0) {
          nxt[t] = 1;
          any = true;
        }
      }
    }
    if (!any) return -1;
  }
  let ok = false;
  for (let s = 0; s < S; s++) {
    if (F[n][s] && accept[s]) {
      ok = true;
      break;
    }
  }
  if (!ok) return -1;
  B[n].fill(0);
  for (let s = 0; s < S; s++) if (accept[s]) B[n][s] = 1;
  for (let i = n - 1; i >= 0; i--) {
    const cur = B[i];
    const nxt = B[i + 1];
    cur.fill(0);
    const v = vals[i];
    for (let s = 0; s < S; s++) {
      if (v !== EMPTY) {
        const t = onF[s];
        if (t >= 0 && nxt[t]) {
          cur[s] = 1;
          continue;
        }
      }
      if (v !== FILLED) {
        const t = onE[s];
        if (t >= 0 && nxt[t]) cur[s] = 1;
      }
    }
  }
  for (let i = 0; i < n; i++) {
    let cf = 0;
    let ce = 0;
    const cur = F[i];
    const nxt = B[i + 1];
    for (let s = 0; s < S; s++) {
      if (!cur[s]) continue;
      if (!cf) {
        const t = onF[s];
        if (t >= 0 && nxt[t]) cf = 1;
      }
      if (!ce) {
        const t = onE[s];
        if (t >= 0 && nxt[t]) ce = 1;
      }
      if (cf && ce) break;
    }
    const v = vals[i];
    if (v === FILLED) ce = 0;
    else if (v === EMPTY) cf = 0;
    if (!cf && !ce) return -1;
    canF[i] = cf;
    canE[i] = ce;
  }
  return 0;
}

/** Propagate forced cells from the seeded lines to a fixed point; logs changed cells when asked. */
function propagate(pz, grid, seeds, log) {
  const { lines, vals, canF, canE, H } = pz;
  const inQ = new Uint8Array(lines.length);
  const queue = [];
  for (const li of seeds) {
    if (!inQ[li]) {
      inQ[li] = 1;
      queue.push(li);
    }
  }
  while (queue.length > 0) {
    const li = queue.pop();
    inQ[li] = 0;
    const L = lines[li];
    for (let i = 0; i < L.n; i++) vals[i] = grid[L.pos[i]];
    pz.work++;
    if (analyse(pz, L) < 0) return false;
    for (let i = 0; i < L.n; i++) {
      if (vals[i] !== UNKNOWN) continue;
      let nv = UNKNOWN;
      if (canF[i] && !canE[i]) nv = FILLED;
      else if (canE[i] && !canF[i]) nv = EMPTY;
      if (nv !== UNKNOWN) {
        grid[L.pos[i]] = nv;
        if (log) log.push(L.pos[i]);
        const cross = L.isRow ? H + i : i;
        if (!inQ[cross]) {
          inQ[cross] = 1;
          queue.push(cross);
        }
      }
    }
  }
  return true;
}

function verify(p, grid) {
  const { width: W, height: H } = p;
  const clueOf = (cells) => {
    const out = [];
    let run = 0;
    for (const c of cells) {
      if (c === FILLED) run++;
      else if (run > 0) {
        out.push(run);
        run = 0;
      }
    }
    if (run > 0) out.push(run);
    return out;
  };
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) {
    if (!same(clueOf(grid.subarray(y * W, (y + 1) * W)), p.rows[y])) return false;
  }
  for (let x = 0; x < W; x++) {
    const col = [];
    for (let y = 0; y < H; y++) col.push(grid[y * W + x]);
    if (!same(clueOf(col), p.cols[x])) return false;
  }
  return true;
}

/** Phase 2: DFS with probing at every node, bounded by pz.work against workBudget. */
function searchWithProbing(pz, workBudget) {
  const { W, H, lines } = pz;
  let solved = null;
  const all = lines.map((_, i) => i);

  function settle(g) {
    if (!propagate(pz, g, all, null)) return -1;
    for (;;) {
      if (pz.work > workBudget) return 0;
      let moved = false;
      for (let cell = 0; cell < g.length; cell++) {
        if (g[cell] !== UNKNOWN) continue;
        if (pz.work > workBudget) return 0;
        const y = Math.floor(cell / W);
        const x = cell % W;
        const logA = [];
        const ga = g.slice();
        ga[cell] = FILLED;
        if (!propagate(pz, ga, [y, H + x], logA)) {
          g[cell] = EMPTY;
          if (!propagate(pz, g, [y, H + x], null)) return -1;
          moved = true;
          continue;
        }
        const logB = [];
        const gb = g.slice();
        gb[cell] = EMPTY;
        if (!propagate(pz, gb, [y, H + x], logB)) {
          g[cell] = FILLED;
          if (!propagate(pz, g, [y, H + x], null)) return -1;
          moved = true;
          continue;
        }
        const inB = new Map();
        for (const c of logB) inB.set(c, gb[c]);
        const seeds = [];
        for (const c of logA) {
          if (inB.get(c) === ga[c] && g[c] === UNKNOWN) {
            g[c] = ga[c];
            seeds.push(Math.floor(c / W), H + (c % W));
          }
        }
        if (seeds.length > 0) {
          if (!propagate(pz, g, seeds, null)) return -1;
          moved = true;
        }
      }
      let unk = 0;
      for (const v of g) if (v === UNKNOWN) unk++;
      if (unk === 0) return 1;
      if (!moved) return 0;
    }
  }

  function dfs(g) {
    if (solved !== null || pz.work > workBudget) return;
    const st = settle(g);
    if (st < 0 || pz.work > workBudget) return;
    if (st === 1) {
      solved = g;
      return;
    }
    let best = -1;
    let bestCount = Infinity;
    for (let li = 0; li < lines.length; li++) {
      const L = lines[li];
      let n = 0;
      let first = -1;
      for (let i = 0; i < L.n; i++) {
        if (g[L.pos[i]] === UNKNOWN) {
          n++;
          if (first < 0) first = L.pos[i];
          if (n >= bestCount) break;
        }
      }
      if (n > 0 && n < bestCount) {
        bestCount = n;
        best = first;
      }
    }
    if (best < 0) return;
    for (const v of [FILLED, EMPTY]) {
      const g2 = g.slice();
      g2[best] = v;
      dfs(g2);
      if (solved !== null || pz.work > workBudget) return;
    }
  }

  const root = new Int8Array(W * H);
  dfs(root);
  return solved;
}

/** Fixed-seed PRNG (mulberry32). */
function rng(seed) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** One valid row placement consistent with the row's fixed cells; seeded-random DFA walk. */
function randomRowValues(pz, L, fixedVals, rand) {
  const { n } = L;
  for (let i = 0; i < n; i++) pz.vals[i] = fixedVals[i];
  if (analyse(pz, L) < 0) return null;
  const { onF, onE, start } = L.dfa;
  const B = pz.B;
  const out = new Int8Array(n);
  let s = start;
  for (let i = 0; i < n; i++) {
    const v = pz.vals[i];
    let tF = -1;
    let tE = -1;
    if (v !== EMPTY) {
      const t = onF[s];
      if (t >= 0 && B[i + 1][t]) tF = t;
    }
    if (v !== FILLED) {
      const t = onE[s];
      if (t >= 0 && B[i + 1][t]) tE = t;
    }
    if (tF < 0 && tE < 0) return null;
    if (tF >= 0 && (tE < 0 || rand() < 0.5)) {
      out[i] = FILLED;
      s = tF;
    } else {
      out[i] = EMPTY;
      s = tE;
    }
  }
  return out;
}

/**
 * Phase 3: min-flips local search. Maintains per-line forward/backward
 * flip-cost tables; the objective is the sum over all lines of the DFA
 * distance to the nearest valid line. Coordinate descent re-places rows
 * optimally against the columns' distances; annealing then flips single
 * cells on the same objective. Returns the best complete grid found and its
 * objective (0 = a solution).
 */
function localSearch(p, fixed, seed, proposalBudget) {
  const pz = prepare(p);
  const { W, H, lines, maxS } = pz;
  const rand = rng(seed);
  const maxN = Math.max(W, H);
  const Fc = lines.map(() => new Int32Array((maxN + 1) * maxS));
  const Bc = lines.map(() => new Int32Array((maxN + 1) * maxS));
  const cost = new Int32Array(lines.length);
  const grid = fixed.slice();

  function buildLine(l) {
    const L = lines[l];
    const { S, onF, onE, accept, start } = L.dfa;
    const F = Fc[l];
    const B = Bc[l];
    const n = L.n;
    for (let s = 0; s < S; s++) F[s] = INF;
    F[start] = 0;
    for (let i = 0; i < n; i++) {
      const base = i * maxS;
      const nb = (i + 1) * maxS;
      for (let s = 0; s < S; s++) F[nb + s] = INF;
      const gv = grid[L.pos[i]];
      for (let s = 0; s < S; s++) {
        const c = F[base + s];
        if (c >= INF) continue;
        const tf = onF[s];
        if (tf >= 0) {
          const nc = c + (gv === FILLED ? 0 : 1);
          if (nc < F[nb + tf]) F[nb + tf] = nc;
        }
        const te = onE[s];
        if (te >= 0) {
          const nc = c + (gv === EMPTY ? 0 : 1);
          if (nc < F[nb + te]) F[nb + te] = nc;
        }
      }
    }
    for (let s = 0; s < S; s++) B[n * maxS + s] = accept[s] ? 0 : INF;
    for (let i = n - 1; i >= 0; i--) {
      const base = i * maxS;
      const nb = (i + 1) * maxS;
      const gv = grid[L.pos[i]];
      for (let s = 0; s < S; s++) {
        let best = INF;
        const tf = onF[s];
        if (tf >= 0 && B[nb + tf] < INF) best = Math.min(best, (gv === FILLED ? 0 : 1) + B[nb + tf]);
        const te = onE[s];
        if (te >= 0 && B[nb + te] < INF) best = Math.min(best, (gv === EMPTY ? 0 : 1) + B[nb + te]);
        B[base + s] = best;
      }
    }
    cost[l] = B[start];
  }

  function totalCost() {
    let t = 0;
    for (let l = 0; l < lines.length; l++) t += cost[l];
    return t;
  }

  function buildAll() {
    for (let l = 0; l < lines.length; l++) buildLine(l);
    return totalCost();
  }

  // Column flip-cost weights for re-placing row y, from the columns' tables
  // rebuilt against the current grid.
  const wF = new Int32Array(W);
  const wE = new Int32Array(W);
  function rowWeights(y) {
    for (let x = 0; x < W; x++) {
      const cl = H + x;
      buildLine(cl);
      const { S, onF, onE } = lines[cl].dfa;
      const F = Fc[cl];
      const B = Bc[cl];
      const base = y * maxS;
      const nb = (y + 1) * maxS;
      let bf = INF;
      let be = INF;
      for (let s = 0; s < S; s++) {
        const c = F[base + s];
        if (c >= INF) continue;
        const tf = onF[s];
        if (tf >= 0 && B[nb + tf] < INF) bf = Math.min(bf, c + B[nb + tf]);
        const te = onE[s];
        if (te >= 0 && B[nb + te] < INF) be = Math.min(be, c + B[nb + te]);
      }
      wF[x] = bf;
      wE[x] = be;
    }
  }

  const dpF = new Float64Array((maxN + 1) * maxS);
  function bestRowPlacement(y) {
    const L = lines[y];
    const { S, onF, onE, accept, start } = L.dfa;
    for (let s = 0; s < S; s++) dpF[s] = s === start ? 0 : INF;
    const par = [];
    for (let x = 0; x < W; x++) {
      const base = x * S;
      const nb = (x + 1) * S;
      for (let s = 0; s < S; s++) dpF[nb + s] = INF;
      const fx = fixed[y * W + x];
      const rowPar = new Int32Array(S).fill(-1);
      const rowVal = new Int8Array(S);
      for (let s = 0; s < S; s++) {
        const c = dpF[base + s];
        if (c >= INF) continue;
        if (fx !== EMPTY) {
          const t = onF[s];
          if (t >= 0 && c + wF[x] < dpF[nb + t]) {
            dpF[nb + t] = c + wF[x];
            rowPar[t] = s;
            rowVal[t] = FILLED;
          }
        }
        if (fx !== FILLED) {
          const t = onE[s];
          if (t >= 0 && c + wE[x] < dpF[nb + t]) {
            dpF[nb + t] = c + wE[x];
            rowPar[t] = s;
            rowVal[t] = EMPTY;
          }
        }
      }
      par.push([rowPar, rowVal]);
    }
    let bestS = -1;
    let bestC = INF;
    for (let s = 0; s < S; s++) {
      if (accept[s] && dpF[W * S + s] < bestC) {
        bestC = dpF[W * S + s];
        bestS = s;
      }
    }
    if (bestS < 0) return null;
    const vals = new Int8Array(W);
    let s = bestS;
    for (let x = W - 1; x >= 0; x--) {
      const [rowPar, rowVal] = par[x];
      vals[x] = rowVal[s];
      s = rowPar[s];
    }
    return { vals, weight: bestC };
  }

  // Initial complete grid: random valid rows respecting the fixed cells.
  for (let y = 0; y < H; y++) {
    const fixedRow = new Int8Array(W);
    for (let x = 0; x < W; x++) fixedRow[x] = fixed[y * W + x];
    const vals = randomRowValues(pz, lines[y], fixedRow, rand);
    if (!vals) return { grid: fixed, cost: INF };
    for (let x = 0; x < W; x++) grid[y * W + x] = vals[x];
  }
  let total = buildAll();
  let bestGrid = grid.slice();
  let bestTotal = total;

  // Coordinate descent: sweeps of exact row re-placements. The objective is
  // maintained incrementally: re-placing row y makes that row exact (cost 0)
  // and each column's new cost is exactly the flip-cost weight of the value
  // placed in it, so no full rebuild is needed inside the sweep.
  for (let sweep = 0; sweep < 8 && total > 0; sweep++) {
    let changed = false;
    for (let y = 0; y < H && total > 0; y++) {
      rowWeights(y); // refreshes every column table and cost against the current grid
      let oldCols = 0;
      for (let x = 0; x < W; x++) oldCols += cost[H + x];
      const oldRow = cost[y];
      const bp = bestRowPlacement(y);
      if (!bp) continue;
      if (bp.weight < oldCols + oldRow) {
        for (let x = 0; x < W; x++) grid[y * W + x] = bp.vals[x];
        total += bp.weight - oldCols - oldRow;
        buildLine(y); // the row's own table now matches the placed row
        changed = true;
        if (total < bestTotal) {
          bestTotal = total;
          bestGrid = grid.slice();
        }
      }
    }
    if (!changed) break;
  }
  total = buildAll(); // resync the tables with the final descent grid
  if (total < bestTotal) {
    bestTotal = total;
    bestGrid = grid.slice();
  }

  // Annealing on the same objective, from the best grid found.
  grid.set(bestGrid);
  total = buildAll();
  const freeCells = [];
  for (let i = 0; i < W * H; i++) if (fixed[i] === UNKNOWN) freeCells.push(i);
  const logT0 = Math.log(1.4);
  const logT1 = Math.log(0.03);
  let sinceBest = 0;
  for (let k = 0; k < proposalBudget && total > 0; k++) {
    const T = Math.exp(logT0 + (logT1 - logT0) * (k / proposalBudget));
    const cell = freeCells[Math.floor(rand() * freeCells.length)];
    const y = Math.floor(cell / W);
    const x = cell % W;
    const cur = grid[cell];
    const nv = cur === FILLED ? EMPTY : FILLED;
    const rl = y;
    const cl = H + x;
    const forced = (l, i, v) => {
      const L = lines[l];
      const { S, onF, onE } = L.dfa;
      const F = Fc[l];
      const B = Bc[l];
      const base = i * maxS;
      const nb = (i + 1) * maxS;
      let best = INF;
      for (let s = 0; s < S; s++) {
        const c = F[base + s];
        if (c >= INF) continue;
        const t = v === FILLED ? onF[s] : onE[s];
        if (t >= 0 && B[nb + t] < INF) best = Math.min(best, c + B[nb + t]);
      }
      return best;
    };
    const nrc = Math.min(forced(rl, x, nv), forced(rl, x, cur) + 1);
    const ncc = Math.min(forced(cl, y, nv), forced(cl, y, cur) + 1);
    const delta = nrc - cost[rl] + (ncc - cost[cl]);
    if (delta <= 0 || rand() < Math.exp(-delta / T)) {
      grid[cell] = nv;
      total += delta;
      buildLine(rl);
      buildLine(cl);
      if (total < bestTotal) {
        bestTotal = total;
        bestGrid = grid.slice();
        sinceBest = 0;
      } else {
        sinceBest++;
      }
    } else {
      sinceBest++;
    }
    if (sinceBest > 120000) {
      grid.set(bestGrid);
      total = buildAll();
      sinceBest = 0;
    }
  }
  return { grid: bestGrid, cost: bestTotal };
}

function solveOne(p, index) {
  const pz = prepare(p);
  const { W, H } = pz;
  const cells = W * H;
  // Phase 1+2: propagation and probing search, with a work budget by size.
  const workBudget = cells <= 1000 ? 150000 : cells <= 2600 ? 250000 : 25000;
  const found = searchWithProbing(pz, workBudget);
  if (found && verify(p, found)) return found;
  // Phase 3: local search for the puzzles exact inference cannot reach.
  const base = new Int8Array(cells);
  propagate(pz, base, pz.lines.map((_, i) => i), null);
  let unk = 0;
  for (const v of base) if (v === UNKNOWN) unk++;
  if (unk === 0) return base; // propagated to a full grid (verify failed only if inconsistent; still the best answer)
  const seed = (0x9e3779b9 ^ Math.imul(index + 1, 2654435761)) >>> 0;
  const ls = localSearch(p, base, seed, cells <= 2600 ? 0 : 35000);
  if (ls.grid && verify(p, ls.grid)) return ls.grid;
  if (ls.grid) return ls.grid;
  for (let i = 0; i < cells; i++) if (base[i] === UNKNOWN) base[i] = EMPTY;
  return base;
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const ids = readdirSync(I).sort();
ids.forEach((id, index) => {
  const p = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const grid = solveOne(p, index);
  const rows = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++) row += grid[y * p.width + x] === FILLED ? '#' : '.';
    rows.push(row);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), rows.join('\n') + '\n');
});
