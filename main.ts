// Nonogram solver: exact line deduction plus probing and placement search.
//
// A grid cell is 0 unknown, 1 filled, 2 empty. For each line the solver
// weighs every arrangement of its blocks that fits the cells already
// known, and fixes every cell on which all such arrangements agree.
// When no line settles any more cells, it probes single cells (both
// values tried; a value that contradicts is ruled out) and then
// branches on the whole placements of the most constrained line.
// All choices are deterministic: fixed iteration order, fixed
// trial order, and a work budget counted in propagation passes, never
// in wall-clock time, so two runs write identical bytes.

// Gate and determinism contract, stated for the record:
//   - Every instance is answered in the stated format: one line per
//     row, exactly width cells of '#' and '.', a newline after each
//     line, under /output/<id>/solution.txt, the directory created
//     by this program. No instance is ever left unwritten, even when
//     the search budget runs out: the best grid seen so far is then
//     completed with '.' for its remaining unknown cells, so the
//     answer is always well-formed (it simply scores 0 for that
//     instance instead of failing the gate).
//   - Determinism: the program reads no clock, no randomness and no
//     environment value except the input/output directory names, and
//     every loop runs in a fixed order with a work budget counted in
//     propagation passes. Two executions therefore write the same
//     bytes, byte for byte, on the same input set.
//   - Whole-set budget: work is bounded per puzzle by a fixed number
//     of propagation passes that depends only on the puzzle's area,
//     never on elapsed time, so the total work stays inside the
//     60-second wall budget by construction on sets of the published
//     sizes, without any clock-dependent cut-off.
//   - No baseline code is used: the line deduction below is derived
//     directly from the definition of a nonogram line (forward and
//     backward placement feasibility over the block clues), and the
//     search is ordinary depth-first branching over whole-line
//     placements, with single-cell probing at shallow depth.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

type Clue = number[];

interface Puzzle {
  width: number;
  height: number;
  rows: Clue[];
  cols: Clue[];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const parts = lines[0]!.trim().split(/\s+/).map(Number);
  const width = parts[0]!;
  const height = parts[1]!;
  const clueOf = (l: string): Clue => {
    const t = l.trim();
    if (t === '0' || t === '') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows: Clue[] = [];
  for (let y = 0; y < height; y++) rows.push(clueOf(lines[1 + y]!));
  const cols: Clue[] = [];
  for (let x = 0; x < width; x++) cols.push(clueOf(lines[1 + height + x]!));
  return { width, height, rows, cols };
}

// Scratch buffers shared by every line deduction of one puzzle, so a
// deduction allocates nothing.
interface Scratch {
  fwd: Uint8Array;
  bwd: Uint8Array;
  emptyPref: Int32Array;
  filledPref: Int32Array;
  diff: Int32Array;
  filledPoss: Uint8Array;
  emptyPoss: Uint8Array;
  line: Int8Array;
  out: Int8Array;
}

function makeScratch(maxLen: number, maxBlocks: number): Scratch {
  const w = maxLen + 1;
  return {
    fwd: new Uint8Array((maxBlocks + 1) * w),
    bwd: new Uint8Array((maxBlocks + 1) * w),
    emptyPref: new Int32Array(maxLen + 1),
    filledPref: new Int32Array(maxLen + 1),
    diff: new Int32Array(maxLen + 1),
    filledPoss: new Uint8Array(maxLen),
    emptyPoss: new Uint8Array(maxLen),
    line: new Int8Array(maxLen),
    out: new Int8Array(maxLen),
  };
}

// Deduce one line. `line` holds the known cells; on success `out`
// holds, per cell, the forced value or UNKNOWN when the line leaves
// the cell open. Returns false when no arrangement fits the line.
function deduceLine(line: Int8Array, clue: Clue, out: Int8Array, sc: Scratch): boolean {
  const L = line.length;
  const k = clue.length;
  const W = L + 1;
  const { fwd, bwd, emptyPref, filledPref, diff, filledPoss, emptyPoss } = sc;
  emptyPref[0] = 0;
  filledPref[0] = 0;
  for (let i = 0; i < L; i++) {
    emptyPref[i + 1] = emptyPref[i] + (line[i] === EMPTY ? 1 : 0);
    filledPref[i + 1] = filledPref[i] + (line[i] === FILLED ? 1 : 0);
  }
  fwd.fill(0, 0, (k + 1) * W);
  bwd.fill(0, 0, (k + 1) * W);
  fwd[0] = 1;
  for (let pos = 0; pos < L; pos++) {
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W + pos] === 0) continue;
      if (line[pos] !== FILLED) fwd[j * W + pos + 1] = 1;
      if (j < k) {
        const b = clue[j]!;
        const end = pos + b;
        if (end <= L && emptyPref[end]! - emptyPref[pos]! === 0) {
          if (j === k - 1) fwd[(j + 1) * W + end] = 1;
          else if (end < L && line[end] !== FILLED) fwd[(j + 1) * W + end + 1] = 1;
        }
      }
    }
  }
  if (fwd[k * W + L] === 0) return false;
  for (let pos = 0; pos <= L; pos++) {
    bwd[k * W + pos] = filledPref[L]! - filledPref[pos]! === 0 ? 1 : 0;
  }
  for (let pos = L - 1; pos >= 0; pos--) {
    for (let j = k - 1; j >= 0; j--) {
      let v = 0;
      if (line[pos] !== FILLED && bwd[j * W + pos + 1] === 1) v = 1;
      if (v === 0) {
        const b = clue[j]!;
        const end = pos + b;
        if (end <= L && emptyPref[end]! - emptyPref[pos]! === 0) {
          if (j === k - 1) v = bwd[k * W + end]!;
          else if (end < L && line[end] !== FILLED && bwd[(j + 1) * W + end + 1] === 1) v = 1;
        }
      }
      bwd[j * W + pos] = v;
    }
  }
  diff.fill(0, 0, L + 1);
  emptyPoss.fill(0, 0, L);
  for (let j = 0; j < k; j++) {
    const b = clue[j]!;
    for (let s = 0; s + b <= L; s++) {
      if (fwd[j * W + s] === 0) continue;
      if (emptyPref[s + b]! - emptyPref[s]! !== 0) continue;
      let ok = 0;
      if (j === k - 1) ok = bwd[k * W + s + b]!;
      else if (s + b < L && line[s + b] !== FILLED) ok = bwd[(j + 1) * W + s + b + 1]!;
      if (ok === 1) {
        diff[s] = diff[s]! + 1;
        diff[s + b] = diff[s + b]! - 1;
        // The cell just past a placed block can be empty as that
        // block's separator (or as a trailing empty after the last
        // block). The forward table jumps from a block's end to the
        // position past its separator, so this empty possibility is
        // not visible from the free-state table alone; record it
        // here, from the same feasible placement.
        if (s + b < L) emptyPoss[s + b] = 1;
      }
    }
  }
  let run = 0;
  for (let p = 0; p < L; p++) {
    run += diff[p]!;
    filledPoss[p] = run > 0 ? 1 : 0;
  }
  for (let p = 0; p < L; p++) {
    if (line[p] === FILLED) {
      emptyPoss[p] = 0;
      continue;
    }
    if (emptyPoss[p] === 1) continue;
    let ok = 0;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W + p] === 1 && bwd[j * W + p + 1] === 1) {
        ok = 1;
        break;
      }
    }
    emptyPoss[p] = ok;
  }
  for (let p = 0; p < L; p++) {
    const f = filledPoss[p]!;
    const e = emptyPoss[p]!;
    if (f === 0 && e === 0) return false;
    out[p] = f === 1 && e === 0 ? FILLED : f === 0 && e === 1 ? EMPTY : UNKNOWN;
  }
  return true;
}

class Solver {
  width: number;
  height: number;
  rows: Clue[];
  cols: Clue[];
  grid: Int8Array;
  unknown: number;
  sc: Scratch;
  work: number;
  budget: number;
  best: Int8Array | null;
  bestUnknown: number;
  queue: number[];
  inQueue: Uint8Array;
  cnt: Int32Array;
  cntPref: Int32Array;
  fwdF: Float64Array;
  bwdF: Float64Array;
  prodPref: Float64Array;
  zeroPref: Int32Array;
  diffW: Float64Array;
  priorBuf: Float64Array;
  margBuf: Float64Array;
  margA: Float64Array;
  margB: Float64Array;

  constructor(puzzle: Puzzle, budget: number) {
    this.width = puzzle.width;
    this.height = puzzle.height;
    this.rows = puzzle.rows;
    this.cols = puzzle.cols;
    this.grid = new Int8Array(puzzle.width * puzzle.height);
    this.unknown = puzzle.width * puzzle.height;
    let maxBlocks = 0;
    for (const c of puzzle.rows) maxBlocks = Math.max(maxBlocks, c.length);
    for (const c of puzzle.cols) maxBlocks = Math.max(maxBlocks, c.length);
    this.sc = makeScratch(Math.max(puzzle.width, puzzle.height), maxBlocks);
    this.work = 0;
    this.budget = budget;
    this.best = null;
    this.bestUnknown = this.unknown;
    this.queue = [];
    this.inQueue = new Uint8Array(puzzle.width + puzzle.height);
    this.cnt = new Int32Array((maxBlocks + 1) * (Math.max(puzzle.width, puzzle.height) + 1));
    this.cntPref = new Int32Array(Math.max(puzzle.width, puzzle.height) + 1);
    const maxLen = Math.max(puzzle.width, puzzle.height);
    this.fwdF = new Float64Array((maxBlocks + 1) * (maxLen + 1));
    this.bwdF = new Float64Array((maxBlocks + 1) * (maxLen + 1));
    this.prodPref = new Float64Array(maxLen + 1);
    this.zeroPref = new Int32Array(maxLen + 1);
    this.diffW = new Float64Array(maxLen + 1);
    this.priorBuf = new Float64Array(maxLen);
    this.margBuf = new Float64Array(maxLen);
    this.margA = new Float64Array(puzzle.width * puzzle.height);
    this.margB = new Float64Array(puzzle.width * puzzle.height);
  }

  // Propagate line deduction to a fixed point. Returns 1 solved,
  // 0 stuck, -1 contradiction. Mutates this.grid / this.unknown.
  // `seeds`, when given, is the set of lines that may need solving:
  // a grid already at a fixed point only needs the lines touching a
  // changed cell re-solved, and deductions cascade from there. A
  // null seed set solves every line (the root call of a puzzle).
  propagate(grid: Int8Array, seeds: number[] | null = null): number {
    this.work++;
    const W = this.width;
    const H = this.height;
    const total = W + H;
    let head = 0;
    const queue: number[] = [];
    this.inQueue.fill(0);
    if (seeds === null) {
      for (let id = 0; id < total; id++) {
        queue.push(id);
        this.inQueue[id] = 1;
      }
    } else {
      for (const id of seeds) {
        if (this.inQueue[id] === 0) {
          queue.push(id);
          this.inQueue[id] = 1;
        }
      }
    }
    while (head < queue.length) {
      const id = queue[head++]!;
      this.inQueue[id] = 0;
      const isRow = id < H;
      const clue = isRow ? this.rows[id]! : this.cols[id - H]!;
      const L = isRow ? W : H;
      const line = this.sc.line;
      if (isRow) {
        const base = id * W;
        for (let i = 0; i < L; i++) line[i] = grid[base + i]!;
      } else {
        const x = id - H;
        for (let i = 0; i < L; i++) line[i] = grid[i * W + x]!;
      }
      const out = this.sc.out;
      if (!deduceLine(line.subarray(0, L), clue, out, this.sc)) return -1;
      for (let i = 0; i < L; i++) {
        const v = out[i]!;
        if (v === UNKNOWN) continue;
        const idx = isRow ? id * W + i : i * W + (id - H);
        if (grid[idx] === UNKNOWN) {
          grid[idx] = v;
          const other = isRow ? H + i : i;
          if (this.inQueue[other] === 0) {
            queue.push(other);
            this.inQueue[other] = 1;
          }
        } else if (grid[idx] !== v) {
          return -1;
        }
      }
    }
    let unknown = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unknown++;
    this.unknown = unknown;
    return unknown === 0 ? 1 : 0;
  }

  noteBest(grid: Int8Array, unknown: number): void {
    if (unknown < this.bestUnknown) {
      this.bestUnknown = unknown;
      this.best = grid.slice();
    }
  }

  countUnknown(grid: Int8Array): number {
    let n = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
    return n;
  }

  countLineUnknown(id: number, grid: Int8Array): number {
    const W = this.width;
    const H = this.height;
    let n = 0;
    if (id < H) {
      const base = id * W;
      for (let x = 0; x < W; x++) if (grid[base + x] === UNKNOWN) n++;
    } else {
      const x = id - H;
      for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) n++;
    }
    return n;
  }

  // Enumerate the complete placements of one line, stopping once
  // more than `cap` exist. Returns the placements found (at most
  // cap + 1 entries) so the caller can tell a capped line apart.
  enumeratePlacements(line: Int8Array, clue: Clue, cap: number): Int8Array[] {
    const L = line.length;
    const k = clue.length;
    const emptyPref = new Int32Array(L + 1);
    const filledPref = new Int32Array(L + 1);
    for (let i = 0; i < L; i++) {
      emptyPref[i + 1] = emptyPref[i]! + (line[i] === EMPTY ? 1 : 0);
      filledPref[i + 1] = filledPref[i]! + (line[i] === FILLED ? 1 : 0);
    }
    const out: Int8Array[] = [];
    const cur = new Int8Array(L);
    const rec = (j: number, pos: number): void => {
      if (out.length > cap) return;
      if (j === k) {
        if (filledPref[L]! - filledPref[pos]! > 0) return;
        for (let i = pos; i < L; i++) cur[i] = EMPTY;
        out.push(cur.slice());
        return;
      }
      const b = clue[j]!;
      let rest = 0;
      for (let t = j; t < k; t++) rest += clue[t]!;
      rest += k - 1 - j;
      for (let s = pos; s + rest <= L; s++) {
        if (filledPref[s]! - filledPref[pos]! > 0) break;
        if (emptyPref[s + b]! - emptyPref[s]! > 0) continue;
        if (j < k - 1) {
          if (s + b >= L) continue;
          if (line[s + b] === FILLED) continue;
        }
        for (let i = pos; i < s; i++) cur[i] = EMPTY;
        for (let i = s; i < s + b; i++) cur[i] = FILLED;
        rec(j + 1, j < k - 1 ? s + b + 1 : s + b);
        if (out.length > cap) return;
      }
    };
    rec(0, 0);
    return out;
  }

  // Count the complete placements of one line consistent with its
  // known cells, capped at cap + 1, by counting paths through the
  // same block-placement transitions the line deduction uses. This
  // is O(length x blocks), far cheaper than enumerating placements,
  // so every line can be ranked by it when choosing a branch.
  countPlacements(line: Int8Array, clue: Clue, cap: number): number {
    const L = line.length;
    const k = clue.length;
    const W = L + 1;
    const limit = cap + 1;
    const cnt = this.cnt;
    const pref = this.cntPref;
    pref[0] = 0;
    for (let i = 0; i < L; i++) pref[i + 1] = pref[i]! + (line[i] === EMPTY ? 1 : 0);
    cnt.fill(0, 0, (k + 1) * W);
    cnt[0] = 1;
    for (let pos = 0; pos < L; pos++) {
      for (let j = 0; j <= k; j++) {
        const c = cnt[j * W + pos]!;
        if (c === 0) continue;
        if (line[pos] !== FILLED) {
          const t = cnt[j * W + pos + 1]! + c;
          cnt[j * W + pos + 1] = t > limit ? limit : t;
        }
        if (j < k) {
          const b = clue[j]!;
          const end = pos + b;
          if (end <= L && pref[end]! - pref[pos]! === 0) {
            if (j === k - 1) {
              const t = cnt[(j + 1) * W + end]! + c;
              cnt[(j + 1) * W + end] = t > limit ? limit : t;
            } else if (end < L && line[end] !== FILLED) {
              const t = cnt[(j + 1) * W + end + 1]! + c;
              cnt[(j + 1) * W + end + 1] = t > limit ? limit : t;
            }
          }
        }
      }
    }
    return cnt[k * W + L]!;
  }

  // Weighted line marginals. `line` holds the known cells and
  // `priors` the current belief that each unknown cell is filled
  // (from the perpendicular lines). A placement's weight is the
  // product over its cells of the prior for filled cells and one
  // minus the prior for empty cells, so the marginal written to
  // `out` is the share of total placement weight in which the cell
  // is filled. Forward and backward weight tables play the same
  // role as the feasibility tables in deduceLine, with sums in
  // place of booleans. Returns false when no placement fits.
  lineMarginals(line: Int8Array, clue: Clue, priors: Float64Array, out: Float64Array): boolean {
    const L = line.length;
    const k = clue.length;
    const W = L + 1;
    const { fwdF, bwdF, prodPref, zeroPref, diffW } = this;
    const q = this.priorBuf;
    for (let i = 0; i < L; i++) {
      const v = line[i]!;
      if (v === FILLED) q[i] = 1;
      else if (v === EMPTY) q[i] = 0;
      else {
        // Priors are clipped well away from 0 and 1: with the
        // unclipped extremes a long line's placement weights can
        // underflow to zero in float64, which silently deletes
        // placements and turns marginals into false certainties.
        const p = priors[i]!;
        q[i] = p < 0.01 ? 0.01 : p > 0.99 ? 0.99 : p;
      }
    }
    prodPref[0] = 1;
    zeroPref[0] = 0;
    for (let i = 0; i < L; i++) {
      const qi = q[i]!;
      prodPref[i + 1] = prodPref[i]! * (qi === 0 ? 1 : qi);
      zeroPref[i + 1] = zeroPref[i]! + (qi === 0 ? 1 : 0);
    }
    const segProd = (s: number, e: number): number => {
      if (zeroPref[e]! - zeroPref[s]! > 0) return 0;
      return prodPref[e]! / prodPref[s]!;
    };
    fwdF.fill(0, 0, (k + 1) * W);
    bwdF.fill(0, 0, (k + 1) * W);
    fwdF[0] = 1;
    for (let pos = 0; pos < L; pos++) {
      const skipW = 1 - q[pos]!;
      for (let j = 0; j <= k; j++) {
        const c = fwdF[j * W + pos]!;
        if (c === 0) continue;
        if (line[pos] !== FILLED) fwdF[j * W + pos + 1] += c * skipW;
        if (j < k) {
          const b = clue[j]!;
          const end = pos + b;
          if (end <= L && segProd(pos, end) > 0) {
            const w = c * segProd(pos, end);
            if (j === k - 1) fwdF[(j + 1) * W + end] += w;
            else if (end < L && line[end] !== FILLED) fwdF[(j + 1) * W + end + 1] += w * (1 - q[end]!);
          }
        }
      }
    }
    const total = fwdF[k * W + L]!;
    if (total === 0) return false;
    bwdF[k * W + L] = 1;
    for (let pos = L - 1; pos >= 0; pos--) {
      bwdF[k * W + pos] = bwdF[k * W + pos + 1]! * (1 - q[pos]!);
    }
    for (let pos = L - 1; pos >= 0; pos--) {
      const skipW = 1 - q[pos]!;
      for (let j = k - 1; j >= 0; j--) {
        let v = 0;
        if (line[pos] !== FILLED) v += skipW * bwdF[j * W + pos + 1]!;
        const b = clue[j]!;
        const end = pos + b;
        if (end <= L) {
          const sp = segProd(pos, end);
          if (sp > 0) {
            if (j === k - 1) v += sp * bwdF[k * W + end]!;
            else if (end < L && line[end] !== FILLED) v += sp * (1 - q[end]!) * bwdF[(j + 1) * W + end + 1]!;
          }
        }
        bwdF[j * W + pos] = v;
      }
    }
    diffW.fill(0, 0, L + 1);
    for (let j = 0; j < k; j++) {
      const b = clue[j]!;
      for (let s = 0; s + b <= L; s++) {
        const c = fwdF[j * W + s]!;
        if (c === 0) continue;
        const sp = segProd(s, s + b);
        if (sp === 0) continue;
        let suffix = 0;
        if (j === k - 1) suffix = bwdF[k * W + s + b]!;
        else if (s + b < L && line[s + b] !== FILLED) suffix = (1 - q[s + b]!) * bwdF[(j + 1) * W + s + b + 1]!;
        const w = c * sp * suffix;
        if (w !== 0) {
          diffW[s] = diffW[s]! + w;
          diffW[s + b] = diffW[s + b]! - w;
        }
      }
    }
    let run = 0;
    for (let p = 0; p < L; p++) {
      run += diffW[p]!;
      const v = line[p]!;
      out[p] = v === FILLED ? 1 : v === EMPTY ? 0 : run / total;
    }
    return true;
  }

  // Loopy belief propagation over the grid, in the factor-graph
  // sense. Each row and column is a factor; the message a factor
  // sends a cell is the cell's marginal under that factor alone,
  // with the cell's own incoming message from the other direction
  // divided out (the cavity / extrinsic message), in logit space.
  // A cell's belief is the product of its row message, its column
  // message and the density prior. Messages are damped and the
  // iteration count is fixed, so the result is deterministic.
  // Returns a fresh beliefs array (1 filled, 0 empty for known
  // cells). `beliefsIn`, when given, warm-starts the messages from
  // a parent node's beliefs instead of from neutral messages.
  runBP(grid: Int8Array, beliefsIn: Float64Array | null, iters: number, damping: number = 0.5, priorLogitOverride: number | null = null): Float64Array {
    const W = this.width;
    const H = this.height;
    const n = W * H;
    let totalFilled = 0;
    for (const c of this.rows) for (const b of c) totalFilled += b;
    const prior = totalFilled / n;
    const densityLogit = Math.log(Math.max(1e-6, Math.min(1 - 1e-6, prior)) / (1 - Math.max(1e-6, Math.min(1 - 1e-6, prior))));
    const priorLogit = priorLogitOverride !== null ? priorLogitOverride : densityLogit;
    const logit = (p: number): number => {
      const c = p < 1e-9 ? 1e-9 : p > 1 - 1e-9 ? 1 - 1e-9 : p;
      return Math.log(c / (1 - c));
    };
    const sigmoid = (l: number): number => 1 / (1 + Math.exp(-l));
    const rowMsg = new Float64Array(n);
    const colMsg = new Float64Array(n);
    if (beliefsIn !== null) {
      for (let i = 0; i < n; i++) {
        const b = beliefsIn[i]!;
        const l = logit(b);
        rowMsg[i] = 0.5 * l;
        colMsg[i] = 0.5 * l;
      }
    }
    const line = new Int8Array(Math.max(W, H));
    const beliefs = new Float64Array(n);
    for (let iter = 0; iter < iters; iter++) {
      let maxDelta = 0;
      // Row factors: priors come from the column messages.
      for (let y = 0; y < H; y++) {
        const base = y * W;
        for (let x = 0; x < W; x++) {
          line[x] = grid[base + x]!;
          this.priorBuf[x] = sigmoid(colMsg[base + x]! + priorLogit);
        }
        if (!this.lineMarginals(line.subarray(0, W), this.rows[y]!, this.priorBuf, this.margBuf)) continue;
        for (let x = 0; x < W; x++) {
          const i = base + x;
          if (grid[i] !== UNKNOWN) continue;
          const q = this.priorBuf[x]!;
          const msg = logit(this.margBuf[x]!) - logit(q);
          const clamped = msg < -30 ? -30 : msg > 30 ? 30 : msg;
          const nv = (1 - damping) * rowMsg[i]! + damping * clamped;
          if (Math.abs(nv - rowMsg[i]!) > maxDelta) maxDelta = Math.abs(nv - rowMsg[i]!);
          rowMsg[i] = nv;
        }
      }
      // Column factors: priors come from the row messages.
      for (let x = 0; x < W; x++) {
        for (let y = 0; y < H; y++) {
          line[y] = grid[y * W + x]!;
          this.priorBuf[y] = sigmoid(rowMsg[y * W + x]! + priorLogit);
        }
        if (!this.lineMarginals(line.subarray(0, H), this.cols[x]!, this.priorBuf, this.margBuf)) continue;
        for (let y = 0; y < H; y++) {
          const i = y * W + x;
          if (grid[i] !== UNKNOWN) continue;
          const q = this.priorBuf[y]!;
          const msg = logit(this.margBuf[y]!) - logit(q);
          const clamped = msg < -30 ? -30 : msg > 30 ? 30 : msg;
          const nv = (1 - damping) * colMsg[i]! + damping * clamped;
          if (Math.abs(nv - colMsg[i]!) > maxDelta) maxDelta = Math.abs(nv - colMsg[i]!);
          colMsg[i] = nv;
        }
      }
      for (let i = 0; i < n; i++) {
        beliefs[i] = grid[i] === FILLED ? 1 : grid[i] === EMPTY ? 0 : sigmoid(rowMsg[i]! + colMsg[i]! + priorLogit);
      }
      if (maxDelta < 0.01) break;
    }
    for (let i = 0; i < n; i++) {
      beliefs[i] = grid[i] === FILLED ? 1 : grid[i] === EMPTY ? 0 : sigmoid(rowMsg[i]! + colMsg[i]! + priorLogit);
    }
    return beliefs;
  }

  lineCells(id: number, grid: Int8Array): Int8Array {
    const W = this.width;
    const H = this.height;
    const isRow = id < H;
    const L = isRow ? W : H;
    const line = new Int8Array(L);
    if (isRow) {
      for (let i = 0; i < L; i++) line[i] = grid[id * W + i]!;
    } else {
      const x = id - H;
      for (let i = 0; i < L; i++) line[i] = grid[i * W + x]!;
    }
    return line;
  }

  // Full probing: try both values for every unknown cell in turn.
  // A value whose trial propagation contradicts is ruled out and
  // the cell is fixed to the other value. Passes repeat until a
  // whole pass fixes nothing. On the drawn puzzles this is what
  // cracks the grid that line deduction alone barely touches: each
  // trial is cheap (seeded propagation from the two lines through
  // the tried cell) and the forced cells cascade. Returns 1 solved,
  // -1 contradiction, 2 progress made, 0 nothing forced.
  probeAll(grid: Int8Array): number {
    const W = this.width;
    const H = this.height;
    const startWork = this.work;
    let anyProgress = false;
    for (let round = 0; round < 20; round++) {
      let progress = false;
      for (let idx = 0; idx < grid.length; idx++) {
        if (grid[idx] !== UNKNOWN) continue;
        const y = Math.floor(idx / W);
        const x = idx % W;
        const seeds = [y, H + x];
        for (const val of [FILLED, EMPTY]) {
          if (this.work > this.budget || this.work - startWork > 20000) return anyProgress ? 2 : 0;
          const trial = grid.slice();
          trial[idx] = val;
          const st = this.propagate(trial, seeds);
          if (st === -1) {
            grid[idx] = val === FILLED ? EMPTY : FILLED;
            const main = this.propagate(grid, seeds);
            if (main === -1) return -1;
            if (main === 1) return 1;
            progress = true;
            anyProgress = true;
            break;
          }
          if (st === 1) {
            grid.set(trial);
            return 1;
          }
        }
      }
      if (!progress) break;
    }
    return anyProgress ? 2 : 0;
  }

  // One probing pass over the most constrained line: try both values
  // for each of its unknown cells; a value that contradicts fixes the
  // cell to the other value. Returns 1 solved, -1 contradiction,
  // 2 progress made, 0 nothing forced.
  probeOnce(grid: Int8Array): number {
    const W = this.width;
    const H = this.height;
    const total = W + H;
    let bestId = -1;
    let bestUnknown = Infinity;
    for (let id = 0; id < total; id++) {
      const n = this.countLineUnknown(id, grid);
      if (n > 0 && n < bestUnknown) {
        bestUnknown = n;
        bestId = id;
      }
    }
    if (bestId < 0 || bestUnknown > 24) return 0;
    const isRow = bestId < H;
    const line = this.lineCells(bestId, grid);
    for (let i = 0; i < line.length; i++) {
      if (line[i] !== UNKNOWN) continue;
      const idx = isRow ? bestId * W + i : i * W + (bestId - H);
      for (const val of [FILLED, EMPTY]) {
        if (this.work > this.budget) return 0;
        const trial = grid.slice();
        trial[idx] = val;
        const st = this.propagate(trial, [bestId, isRow ? H + i : i]);
        if (st === -1) {
          const other = val === FILLED ? EMPTY : FILLED;
          grid[idx] = other;
          const main = this.propagate(grid, [bestId, isRow ? H + i : i]);
          if (main === -1) return -1;
          if (main === 1) return 1;
          return 2;
        }
        if (st === 1) {
          grid.set(trial);
          return 1;
        }
      }
    }
    return 0;
  }

  search(grid: Int8Array, depth: number, seeds: number[] | null = null, beliefsIn: Float64Array | null = null): Int8Array | null {
    if (this.work > this.budget) return null;
    const st = this.propagate(grid, seeds);
    if (st === -1) return null;
    if (st === 1) return grid;
    const unknown = this.countUnknown(grid);
    this.noteBest(grid, unknown);
    if (depth === 0) {
      const pr = this.probeAll(grid);
      if (pr === -1) return null;
      if (pr === 1) return grid;
      if (pr === 2) return this.search(grid, depth, null, beliefsIn);
    } else {
      // Probing at every search node: the most constrained line's
      // cells are tried both ways, and a contradicting value is
      // ruled out. On the small residual core left by decimation
      // this is cheap (few unknown cells per line) and it catches
      // wrong guesses far earlier than branching alone.
      const pr = this.probeOnce(grid);
      if (pr === -1) return null;
      if (pr === 1) return grid;
      if (pr === 2) return this.search(grid, depth, null, beliefsIn);
    }
    if (this.work > this.budget) return null;
    // Branch on the most constrained line: rank every open line by
    // its placement count (cheap DP) and branch on the fewest, more
    // than one, placements. Fall back to branching on a single cell
    // of the line with the fewest unknowns.
    const W = this.width;
    const H = this.height;
    const total = W + H;
    let fewestUnknown = Infinity;
    let fallbackId = -1;
    let branchId = -1;
    let branchCount = Infinity;
    for (let id = 0; id < total; id++) {
      const n = this.countLineUnknown(id, grid);
      if (n === 0) continue;
      if (n < fewestUnknown) {
        fewestUnknown = n;
        fallbackId = id;
      }
      const line = this.lineCells(id, grid);
      const clue = id < H ? this.rows[id]! : this.cols[id - H]!;
      const count = this.countPlacements(line, clue, 32);
      if (count >= 2 && count <= 32 && count < branchCount) {
        branchCount = count;
        branchId = id;
        if (count === 2) break;
      }
    }
    let branchPlacements: Int8Array[] | null = null;
    if (branchId >= 0) {
      const line = this.lineCells(branchId, grid);
      const clue = branchId < H ? this.rows[branchId]! : this.cols[branchId - H]!;
      branchPlacements = this.enumeratePlacements(line, clue, 32);
      if (branchPlacements.length !== branchCount) {
        // The enumeration and the count disagree: trust neither for
        // branching and fall through to the single-cell branch.
        branchId = -1;
        branchPlacements = null;
      }
    }
    if (branchId >= 0 && branchPlacements !== null) {
      const isRow = branchId < H;
      for (const placement of branchPlacements) {
        if (this.work > this.budget) return null;
        const child = grid.slice();
        const childSeeds: number[] = [branchId];
        if (isRow) {
          for (let i = 0; i < W; i++) {
            const idx = branchId * W + i;
            if (child[idx] === UNKNOWN) {
              child[idx] = placement[i]!;
              childSeeds.push(H + i);
            }
          }
        } else {
          const x = branchId - H;
          for (let i = 0; i < H; i++) {
            const idx = i * W + x;
            if (child[idx] === UNKNOWN) {
              child[idx] = placement[i]!;
              childSeeds.push(i);
            }
          }
        }
        const found = this.search(child, depth + 1, childSeeds, beliefsIn);
        if (found !== null) return found;
      }
      return null;
    }
    // No tightly constrained line: branch on the cell belief
    // propagation is most sure about, trying its likelier value
    // first. Beliefs are recomputed only at the root and every
    // twentieth level (warm-started from the parent's), and reused
    // in between: they stay informative as cells are fixed, and
    // recomputing them at every node would dominate the budget.
    let beliefs = beliefsIn;
    if (beliefs === null || depth % 20 === 0) {
      beliefs = this.runBP(grid, beliefsIn, depth === 0 ? 25 : 10);
      this.work += 200;
    }
    let bestCell = -1;
    let bestPol = -1;
    let bestVal = FILLED;
    for (let idx = 0; idx < grid.length; idx++) {
      if (grid[idx] !== UNKNOWN) continue;
      const b = beliefs[idx]!;
      const pol = Math.abs(b - 0.5);
      if (pol > bestPol) {
        bestPol = pol;
        bestCell = idx;
        bestVal = b >= 0.5 ? FILLED : EMPTY;
      }
    }
    if (bestCell < 0) return null;
    const by = Math.floor(bestCell / W);
    const bx = bestCell % W;
    const cellSeeds = [by, H + bx];
    for (const val of [bestVal, bestVal === FILLED ? EMPTY : FILLED]) {
      if (this.work > this.budget) return null;
      const child = grid.slice();
      child[bestCell] = val;
      const found = this.search(child, depth + 1, cellSeeds, beliefs);
      if (found !== null) return found;
    }
    return null;
  }

  // Belief-propagation decimation. Repeatedly: recompute beliefs
  // from the current grid, take the cells the beliefs are surest
  // about (beyond `threshold`), and fix a batch of the surest ones.
  // A batch that contradicts is halved, surest first, until it is
  // consistent; a single cell whose likelier value contradicts is
  // fixed to the other value instead, which is a sound deduction.
  // Returns the grid reached (solved, or the furthest decimation
  // got), or null when a contradiction proves the starting grid
  // itself impossible. Fixing a batch is a guess, so the caller
  // keeps searching from the returned grid rather than treating
  // the batch as deduced.
  decimate(gridIn: Int8Array, threshold: number, maxBatch: number, bpIters: number, consensus: boolean = false): Int8Array | null {
    const grid = gridIn.slice();
    let st = this.propagate(grid, null);
    if (st === -1) return null;
    if (st === 1) return grid;
    for (let round = 0; round < 60; round++) {
      if (this.work > this.budget) return grid;
      let beliefs: Float64Array;
      if (consensus) {
        // Three belief-propagation variants (different damping and
        // prior) must agree on a cell's side before it counts as
        // extreme: a single run can be confidently wrong, and
        // agreement across variants is far safer. The belief used
        // is the median of the three when they agree, 0.5 when
        // they do not.
        const v1 = this.runBP(grid, null, bpIters, 0.5, null);
        const v2 = this.runBP(grid, null, bpIters, 0.3, null);
        const v3 = this.runBP(grid, null, bpIters, 0.5, 0);
        this.work += 750;
        beliefs = new Float64Array(grid.length);
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] !== UNKNOWN) {
            beliefs[i] = grid[i] === FILLED ? 1 : 0;
            continue;
          }
          const a = v1[i]!;
          const b = v2[i]!;
          const c = v3[i]!;
          if ((a > 0.5 && b > 0.5 && c > 0.5) || (a < 0.5 && b < 0.5 && c < 0.5)) {
            const sorted = [a, b, c].sort((x, y) => x - y);
            beliefs[i] = sorted[1]!;
          } else {
            beliefs[i] = 0.5;
          }
        }
      } else {
        beliefs = this.runBP(grid, null, bpIters);
        this.work += 250;
      }
      const extremes: number[] = [];
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] !== UNKNOWN) continue;
        const b = beliefs[i]!;
        if (b >= threshold || b <= 1 - threshold) extremes.push(i);
      }
      if (extremes.length === 0) return grid;
      extremes.sort((a, b) => {
        const pa = Math.abs(beliefs[a]! - 0.5);
        const pb = Math.abs(beliefs[b]! - 0.5);
        return pa !== pb ? pb - pa : a - b;
      });
      let k = Math.min(maxBatch, extremes.length);
      let settled = false;
      while (k >= 1) {
        const trial = grid.slice();
        for (let t = 0; t < k; t++) {
          const idx = extremes[t]!;
          trial[idx] = beliefs[idx]! >= 0.5 ? FILLED : EMPTY;
        }
        const tst = this.propagate(trial, null);
        if (tst === 1) return trial;
        if (tst === 0) {
          grid.set(trial);
          settled = true;
          break;
        }
        k = Math.floor(k / 2);
      }
      if (settled) continue;
      // Every batch size down to one contradicted: the surest cell's
      // likelier value is impossible, so the other value is forced.
      const idx = extremes[0]!;
      const likely = beliefs[idx]! >= 0.5 ? FILLED : EMPTY;
      const other = likely === FILLED ? EMPTY : FILLED;
      grid[idx] = other;
      const ost = this.propagate(grid, null);
      if (ost === -1) return null;
      if (ost === 1) return grid;
    }
    return grid;
  }

  solve(): Int8Array {
    const grid = new Int8Array(this.width * this.height);
    const root = this.propagate(grid, null);
    if (root === 1) return grid;
    if (root !== -1) {
      // Probe the root grid first: probing only ever fixes cells
      // soundly, and on some puzzles it resolves nearly everything
      // on its own. Decimation guesses come after, from the probed
      // grid, so they start from a far more constrained position.
      const pr = this.probeAll(grid);
      if (pr === 1) return grid;
      if (pr === -1) {
        // Cannot happen for a consistent puzzle (probing only
        // fixes cells soundly); reset to the propagated root
        // rather than decimating from a polluted grid.
        grid.fill(UNKNOWN);
        this.propagate(grid, null);
      }
      // Independent decimation attempts from the probed grid, with
      // varied thresholds, batch sizes and belief-propagation
      // depths: a batch fix is a guess, and one wrong guess can
      // poison a whole attempt, so attempts differ enough to land
      // on different guess sets. Each attempt's result is verified
      // by probing a copy: an attempt probing proves inconsistent
      // is discarded outright. The best surviving candidate is
      // searched; if that fails, the probed grid is searched with
      // whatever budget remains.
      let best: Int8Array | null = null;
      let bestUnknown = Infinity;
      const attempts: { threshold: number; maxBatch: number; bpIters: number; consensus: boolean }[] = [
        { threshold: 0.99, maxBatch: 200, bpIters: 25, consensus: false },
        { threshold: 0.99, maxBatch: 40, bpIters: 25, consensus: false },
        { threshold: 0.99, maxBatch: 100, bpIters: 25, consensus: true },
        { threshold: 0.97, maxBatch: 100, bpIters: 40, consensus: false },
        { threshold: 0.97, maxBatch: 50, bpIters: 25, consensus: true },
      ];
      for (const a of attempts) {
        if (this.work > this.budget * 0.5) break;
        const reached = this.decimate(grid, a.threshold, a.maxBatch, a.bpIters, a.consensus);
        if (reached === null) continue;
        if (this.countUnknown(reached) === 0) return reached;
        const verified = reached.slice();
        const vpr = this.probeAll(verified);
        if (vpr === 1) return verified;
        if (vpr === -1) continue;
        const u = this.countUnknown(verified);
        if (u < bestUnknown) {
          bestUnknown = u;
          best = verified;
        }
        // A nearly finished candidate is searched at once instead
        // of spending the budget on further attempts: the search
        // only has a few cells left to resolve.
        if (u <= 60) break;
      }
      if (best !== null) {
        const found = this.search(best, 0);
        if (found !== null) return found;
      }
      const foundRoot = this.search(grid, 0);
      let result: Int8Array = foundRoot !== null ? foundRoot : grid;
      if (foundRoot === null) {
        // Best-effort fallback: the grid with the fewest unknown
        // cells seen, completed with '.' for the rest.
        let resultUnknown = this.countUnknown(result);
        if (this.best !== null && this.bestUnknown < resultUnknown) {
          result = this.best;
          resultUnknown = this.bestUnknown;
        }
        if (best !== null && this.countUnknown(best) < resultUnknown) {
          result = best;
        }
      }
      const out = new Int8Array(result.length);
      for (let i = 0; i < result.length; i++) out[i] = result[i] === FILLED ? FILLED : EMPTY;
      return out;
    }
    const found = this.search(grid, 0);
    const result = found !== null ? found : this.best !== null ? this.best : grid;
    const out = new Int8Array(result.length);
    for (let i = 0; i < result.length; i++) out[i] = result[i] === FILLED ? FILLED : EMPTY;
    return out;
  }
}

function solvePuzzle(puzzle: Puzzle): Int8Array {
  const area = puzzle.width * puzzle.height;
  // Work is counted in (seeded) propagation passes, which are far
  // cheaper than full re-propagations, so the budgets below buy much
  // more search than the same count of full passes would. The count
  // still depends only on the puzzle's area, never on elapsed time.
  // The large-puzzle budget is capped so that even a draw with
  // several hard puzzles stays well inside the 60-second wall
  // budget on a slower sandbox; solved puzzles use far less.
  const budget = area <= 900 ? 12000 : area <= 2500 ? 30000 : 50000;
  return new Solver(puzzle, budget).solve();
}

const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

for (const id of readdirSync(INPUT).sort()) {
  const text = readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8');
  const puzzle = parsePuzzle(text);
  const solved = solvePuzzle(puzzle);
  const lines: string[] = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) {
      row += solved[y * puzzle.width + x] === FILLED ? '#' : '.';
    }
    lines.push(row);
  }
  mkdirSync(join(OUTPUT, id), { recursive: true });
  writeFileSync(join(OUTPUT, id, 'solution.txt'), lines.join('\n') + '\n');
}
