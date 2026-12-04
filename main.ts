// Nonogram solver for make.fun nonogram-solver-01-run-20261202.
// Node 22, erasable TypeScript only, no dependencies, deterministic:
// work is budgeted in line solves, never by the clock.
//
// Method: exact per-line dynamic programming (automaton forward/backward
// reachability) with queue propagation, full probing (every unknown cell
// tried both ways; contradictions and intersection deductions applied),
// and depth-first search branching on the probed cell whose trials leave
// the fewest unknowns.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const U = 0, F = 1, E = 2, CAP = 1e9;

interface Puzzle { w: number; h: number; rows: number[][]; cols: number[][]; }
interface Info { clues: number[]; S: number; init: number; eNext: Int16Array; fNext: Int16Array; accept: Uint8Array; }

function makeInfo(clues: number[]): Info {
  const k = clues.length;
  const offsets: number[] = [];
  let total = 0;
  for (let b = 0; b < k; b++) { offsets.push(total); total += clues[b] + 1; }
  const finalState = total, S = total + 1;
  const eNext = new Int16Array(S).fill(-1), fNext = new Int16Array(S).fill(-1), accept = new Uint8Array(S);
  const st = (b: number, r: number) => offsets[b] + r;
  for (let b = 0; b < k; b++) {
    const c = clues[b];
    eNext[st(b, 0)] = st(b, 0);
    fNext[st(b, 0)] = st(b, 1);
    for (let r = 1; r < c; r++) fNext[st(b, r)] = st(b, r + 1);
    eNext[st(b, c)] = b + 1 < k ? st(b + 1, 0) : finalState;
  }
  eNext[finalState] = finalState;
  accept[finalState] = 1;
  if (k > 0) accept[st(k - 1, clues[k - 1])] = 1;
  return { clues, S, init: k > 0 ? st(0, 0) : finalState, eNext, fNext, accept };
}

class Solver {
  w: number; h: number;
  rowInfos: Info[]; colInfos: Info[];
  rowCells: Int32Array[]; colCells: Int32Array[];
  work = 0;
  workLimit = Infinity;
  best: Uint8Array | null = null;
  bestUnknowns = Infinity;
  fwdB = new Uint8Array(40 * 82);
  bwdB = new Uint8Array(40 * 82);
  lineBuf = new Uint8Array(80);
  prefixA = new Int32Array(82);
  prefixB = new Int32Array(82);
  fillMark = new Int32Array(82);
  canF = new Uint8Array(80);
  canE = new Uint8Array(80);

  constructor(p: Puzzle) {
    this.w = p.w; this.h = p.h;
    this.rowInfos = p.rows.map(makeInfo);
    this.colInfos = p.cols.map(makeInfo);
    this.rowCells = [];
    for (let r = 0; r < p.h; r++) { const a = new Int32Array(p.w); for (let c = 0; c < p.w; c++) a[c] = r * p.w + c; this.rowCells.push(a); }
    this.colCells = [];
    for (let c = 0; c < p.w; c++) { const a = new Int32Array(p.h); for (let r = 0; r < p.h; r++) a[r] = r * p.w + c; this.colCells.push(a); }
  }

  lineBool(grid: Uint8Array, cellsIdx: Int32Array, clues: number[]): boolean {
    this.work++;
    const L = cellsIdx.length, k = clues.length;
    const line = this.lineBuf;
    for (let i = 0; i < L; i++) line[i] = grid[cellsIdx[i]];
    const emptyBefore = this.prefixA, filledBefore = this.prefixB;
    emptyBefore[0] = 0; filledBefore[0] = 0;
    for (let i = 0; i < L; i++) {
      emptyBefore[i + 1] = emptyBefore[i] + (line[i] === E ? 1 : 0);
      filledBefore[i + 1] = filledBefore[i] + (line[i] === F ? 1 : 0);
    }
    const noEmpty = (a: number, b: number) => emptyBefore[b] - emptyBefore[a] === 0;
    const noFilled = (a: number, b: number) => filledBefore[b] - filledBefore[a] === 0;
    const W1 = L + 1;
    const fwd = this.fwdB;
    fwd.fill(0, 0, (k + 1) * W1);
    this.bwdB.fill(0, 0, (k + 1) * (L + 2));
    for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clues[j - 1];
      for (let i = 1; i <= L; i++) {
        let ok = fwd[j * W1 + i - 1] === 1 && line[i - 1] !== F;
        const s0 = i - len;
        if (!ok && s0 >= 0 && noEmpty(s0, i)) {
          ok = j === 1 ? fwd[s0] === 1 : s0 >= 1 && line[s0 - 1] !== F && fwd[(j - 1) * W1 + s0 - 1] === 1;
        }
        fwd[j * W1 + i] = ok ? 1 : 0;
      }
    }
    if (fwd[k * W1 + L] !== 1) return false;
    const W2 = L + 2;
    const bwd = this.bwdB;
    for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clues[j];
      for (let i = L - 1; i >= 0; i--) {
        let ok = line[i] !== F && bwd[j * W2 + i + 1] === 1;
        const e = i + len;
        if (!ok && e <= L && noEmpty(i, e)) {
          ok = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== F && bwd[(j + 1) * W2 + e + 1] === 1;
        }
        bwd[j * W2 + i] = ok ? 1 : 0;
      }
    }
    this.canF.fill(0); this.canE.fill(0);
    for (let c = 0; c < L; c++) {
      if (line[c] === F) { this.canF[c] = 1; continue; }
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) { this.canE[c] = 1; break; }
      }
    }
    const fillMark = this.fillMark;
    fillMark.fill(0, 0, L + 1);
    for (let j = 0; j < k; j++) {
      const len = clues[j];
      for (let s0 = 0; s0 + len <= L; s0++) {
        if (!noEmpty(s0, s0 + len)) continue;
        const left = j === 0 ? fwd[s0] === 1 : s0 >= 1 && line[s0 - 1] !== F && fwd[j * W1 + s0 - 1] === 1;
        if (!left) continue;
        const e = s0 + len;
        const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== F && bwd[(j + 1) * W2 + e + 1] === 1;
        if (!right) continue;
        fillMark[s0]++; fillMark[e]--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) { run += fillMark[c]; if (run > 0) this.canF[c] = 1; }
    return true;
  }

  propagate(grid: Uint8Array, dirty?: number[]): number {
    const H = this.h, W = this.w;
    const inQ = new Uint8Array(H + W);
    const q: number[] = [];
    const init = dirty ?? Array.from({ length: H + W }, (_, i) => i);
    for (const i of init) if (!inQ[i]) { q.push(i); inQ[i] = 1; }
    let head = 0;
    let setCount = 0;
    while (head < q.length) {
      const lineId = q[head++]; inQ[lineId] = 0;
      const isRow = lineId < H;
      const index = isRow ? lineId : lineId - H;
      const cellsIdx = isRow ? this.rowCells[index] : this.colCells[index];
      const clues = isRow ? this.rowInfos[index].clues : this.colInfos[index].clues;
      let hasU = false;
      for (let i = 0; i < cellsIdx.length; i++) if (grid[cellsIdx[i]] === U) { hasU = true; break; }
      if (!hasU) continue;
      if (!this.lineBool(grid, cellsIdx, clues)) return -1;
      for (let pos = 0; pos < cellsIdx.length; pos++) {
        const idx = cellsIdx[pos];
        if (grid[idx] !== U) continue;
        let v = U;
        if (this.canF[pos] && !this.canE[pos]) v = F;
        else if (this.canE[pos] && !this.canF[pos]) v = E;
        if (v !== U) {
          grid[idx] = v;
          setCount++;
          const perp = isRow ? H + pos : pos;
          if (!inQ[perp]) { q.push(perp); inQ[perp] = 1; }
        }
      }
    }
    return setCount;
  }

  unknowns(grid: Uint8Array): number { let c = 0; for (let i = 0; i < grid.length; i++) if (grid[i] === U) c++; return c; }

  verify(grid: Uint8Array): boolean {
    const check = (cellsIdx: Int32Array, clues: number[]): boolean => {
      let run = 0, ci = 0;
      for (let i = 0; i <= cellsIdx.length; i++) {
        const v = i < cellsIdx.length ? grid[cellsIdx[i]] : E;
        if (v === F) run++;
        else if (run > 0) { if (clues[ci++] !== run) return false; run = 0; }
      }
      return ci === clues.length;
    };
    for (let r = 0; r < this.h; r++) if (!check(this.rowCells[r], this.rowInfos[r].clues)) return false;
    for (let c = 0; c < this.w; c++) if (!check(this.colCells[c], this.colInfos[c].clues)) return false;
    return true;
  }

  trial(grid: Uint8Array, cell: number, value: number, unk: number): { grid: Uint8Array; unk: number } | null {
    const g = Uint8Array.from(grid);
    g[cell] = value;
    const d = [Math.floor(cell / this.w), this.h + (cell % this.w)];
    const set = this.propagate(g, d);
    if (set < 0) return null;
    return { grid: g, unk: unk - 1 - set };
  }

  probe(grid: Uint8Array, branch: { children: { grid: Uint8Array; unk: number }[] | null }): string {
    const set0 = this.propagate(grid);
    if (set0 < 0) return 'contradiction';
    let unk = this.unknowns(grid);
    if (unk === 0) return this.verify(grid) ? 'solved' : 'contradiction';
    for (let moved = true; moved;) {
      moved = false;
      let bestScore = Infinity;
      branch.children = null;
      for (let cell = 0; cell < grid.length; cell++) {
        if (grid[cell] !== U) continue;
        if (this.work > this.workLimit) return 'budget';
        const a = this.trial(grid, cell, F, unk);
        const b = this.trial(grid, cell, E, unk);
        if (a === null && b === null) return 'contradiction';
        if (a !== null && a.unk === 0 && this.verify(a.grid)) { grid.set(a.grid); return 'solved'; }
        if (b !== null && b.unk === 0 && this.verify(b.grid)) { grid.set(b.grid); return 'solved'; }
        if (a === null || b === null) {
          const keep = (a ?? b) as { grid: Uint8Array; unk: number };
          grid.set(keep.grid);
          unk = keep.unk;
          moved = true;
          continue;
        }
        let changed = false;
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === U && a.grid[i] !== U && a.grid[i] === b.grid[i]) { grid[i] = a.grid[i]; changed = true; }
        }
        if (changed) {
          const set = this.propagate(grid);
          if (set < 0) return 'contradiction';
          unk = this.unknowns(grid);
          if (unk === 0) return this.verify(grid) ? 'solved' : 'contradiction';
          moved = true;
          continue;
        }
        const score = Math.max(a.unk, b.unk) * 2 + Math.min(a.unk, b.unk);
        if (score < bestScore) { bestScore = score; branch.children = [a, b]; }
      }
    }
    return 'stuck';
  }

  search(grid: Uint8Array): Uint8Array | null {
    const branch: { children: { grid: Uint8Array; unk: number }[] | null } = { children: null };
    const status = this.probe(grid, branch);
    const unk = this.unknowns(grid);
    if (unk < this.bestUnknowns) { this.bestUnknowns = unk; this.best = Uint8Array.from(grid); }
    if (status === 'solved') return grid;
    if (status !== 'stuck' || !branch.children) return null;
    branch.children.sort((a, b) => a.unk - b.unk);
    for (const ch of branch.children) {
      const solved = this.search(ch.grid);
      if (solved) return solved;
      if (this.work > this.workLimit) return null;
    }
    return null;
  }

  solve(workLimit: number): { grid: Uint8Array; solved: boolean } {
    this.workLimit = workLimit;
    const grid = new Uint8Array(this.w * this.h);
    const solved = this.search(grid);
    if (solved && this.verify(solved)) return { grid: solved, solved: true };
    const out = Uint8Array.from(this.best ?? grid);
    for (let i = 0; i < out.length; i++) if (out[i] === U) out[i] = E;
    return { grid: out, solved: false };
  }
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.split(/\r?\n/).map((l) => l.trim()).filter((l) => l.length > 0);
  const [w, h] = lines[0].split(/\s+/).map(Number);
  const parse = (line: string): number[] => line.split(/\s+/).map(Number).filter((n) => n > 0);
  const rows: number[][] = [];
  for (let i = 0; i < h; i++) rows.push(parse(lines[1 + i]));
  const cols: number[][] = [];
  for (let i = 0; i < w; i++) cols.push(parse(lines[1 + h + i]));
  return { w, h, rows, cols };
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const ids = readdirSync(I).sort();
const puzzles = ids.map((id) => ({ id, puzzle: parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8')) }));
const TOTAL_WORK = 700000;
const results = new Map<string, { grid: Uint8Array; solved: boolean; puzzle: Puzzle; work: number }>();
let spent = 0;
const order = [...puzzles].sort((a, b) => a.puzzle.w * a.puzzle.h - b.puzzle.w * b.puzzle.h);
for (const { id, puzzle } of order) {
  const area = puzzle.w * puzzle.h;
  const tierCap = area <= 1000 ? 40000 : area <= 2500 ? 180000 : 140000;
  const solver = new Solver(puzzle);
  const res = solver.solve(Math.max(10000, Math.min(tierCap, TOTAL_WORK - spent)));
  spent += solver.work;
  results.set(id, { ...res, puzzle, work: solver.work });
}
// second pass: any leftover work goes to unsolved small/medium puzzles first
for (const { id, puzzle } of order) {
  if (spent >= TOTAL_WORK) break;
  const prev = results.get(id)!;
  if (prev.solved || puzzle.w * puzzle.h > 2500) continue;
  const solver = new Solver(puzzle);
  const res = solver.solve(TOTAL_WORK - spent);
  spent += solver.work;
  if (res.solved) results.set(id, { ...res, puzzle, work: prev.work + solver.work });
}
for (const { id, puzzle } of puzzles) {
  const { grid } = results.get(id)!;
  const rows: string[] = [];
  for (let r = 0; r < puzzle.h; r++) { let row = ''; for (let c = 0; c < puzzle.w; c++) row += grid[r * puzzle.w + c] === F ? '#' : '.'; rows.push(row); }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), rows.join('\n') + '\n');
}
