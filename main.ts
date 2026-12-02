// Nonogram solver: exact line solving by dynamic programming, queue-based
// propagation to a fixed point, single-cell probing at the root, then a
// deterministic depth-first search. Any grid that satisfies every clue
// counts, so the search stops at the first fully consistent grid it finds.
// Work is budgeted by node count, never by the wall clock, so two runs on
// the same set write byte-identical outputs.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------------------------------------------------------------------------
// Puzzle input
// ---------------------------------------------------------------------------

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const head = lines[0]!.trim().split(/\s+/).map(Number);
  const width = head[0]!;
  const height = head[1]!;
  const clue = (line: string | undefined): number[] => {
    const t = (line ?? '').trim();
    if (t === '' || t === '0') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x]));
  return { width, height, rows, cols };
}

// ---------------------------------------------------------------------------
// One exact line solve.
//
// known[i] is UNKNOWN / FILLED / EMPTY. Two boolean tables are built:
//   fwd[i][j]: the first j blocks fit inside cells [0, i).
//   bwd[i][j]: the last j blocks fit inside cells [i, n).
// A cell can be empty when some split of the blocks puts a gap on it: the
// first j blocks fit before it and the rest fit after it. A cell can be
// filled when some block covers it with a clean gap on both sides: the
// blocks before it fit with the cell just left of the block empty (or the
// block at the edge), and the blocks after it fit with the cell just right
// of the block empty (or the block at the edge). If a known cell admits
// neither value, or no split fits the whole line, the line is
// contradictory. Cells every fitting arrangement agrees on are written
// into out; the return is -1 on contradiction, 0 when nothing changed,
// 1 when at least one cell was newly settled.
// ---------------------------------------------------------------------------

function solveLine(
  known: Int8Array,
  clue: number[],
  out: Int8Array,
  fwd: Uint8Array,
  bwd: Uint8Array,
): number {
  const n = known.length;
  const m = clue.length;
  const stride = m + 1;
  const at = (table: Uint8Array, i: number, j: number): number =>
    table[i * stride + j]!;
  const set = (table: Uint8Array, i: number, j: number, v: number): void => {
    table[i * stride + j] = v;
  };

  // Forward table: first j blocks fit in [0, i).
  set(fwd, 0, 0, 1);
  for (let i = 1; i <= n; i++) {
    set(fwd, i, 0, known[i - 1] !== FILLED && at(fwd, i - 1, 0) === 1 ? 1 : 0);
  }
  for (let j = 1; j <= m; j++) {
    const len = clue[j - 1]!;
    for (let i = 0; i <= n; i++) {
      let ok = 0;
      if (i > 0 && at(fwd, i - 1, j) === 1 && known[i - 1] !== FILLED) ok = 1;
      if (ok === 0 && i >= len) {
        let clear = 1;
        for (let k = i - len; k < i; k++) {
          if (known[k] === EMPTY) {
            clear = 0;
            break;
          }
        }
        if (clear === 1) {
          if (i - len === 0) {
            if (j === 1) ok = 1;
          } else if (
            at(fwd, i - len - 1, j - 1) === 1 &&
            known[i - len - 1] !== FILLED
          ) {
            ok = 1;
          }
        }
      }
      set(fwd, i, j, ok);
    }
  }

  // Backward table: last j blocks fit in [i, n).
  set(bwd, n, 0, 1);
  for (let i = n - 1; i >= 0; i--) {
    set(bwd, i, 0, known[i] !== FILLED && at(bwd, i + 1, 0) === 1 ? 1 : 0);
  }
  for (let j = 1; j <= m; j++) {
    const len = clue[m - j]!;
    for (let i = n; i >= 0; i--) {
      let ok = 0;
      if (i < n && at(bwd, i + 1, j) === 1 && known[i] !== FILLED) ok = 1;
      if (ok === 0 && i + len <= n) {
        let clear = 1;
        for (let k = i; k < i + len; k++) {
          if (known[k] === EMPTY) {
            clear = 0;
            break;
          }
        }
        if (clear === 1) {
          if (i + len === n) {
            if (j === 1) ok = 1;
          } else if (
            at(bwd, i + len + 1, j - 1) === 1 &&
            known[i + len] !== FILLED
          ) {
            ok = 1;
          }
        }
      }
      set(bwd, i, j, ok);
    }
  }

  if (at(fwd, n, m) === 0) return -1;

  // A cut is clean when the cell just outside the placed blocks is empty
  // (or the blocks touch the line's edge): strictFwd[s][j] says the first
  // j blocks fit before s with cell s-1 empty; strictBwd[t][r] says the
  // last r blocks fit from t with cell t empty.
  const strictFwd = (s: number, j: number): boolean => {
    if (s === 0) return j === 0;
    return at(fwd, s - 1, j) === 1 && known[s - 1] !== FILLED;
  };
  const strictBwd = (t: number, r: number): boolean => {
    if (t === n) return r === 0;
    return at(bwd, t + 1, r) === 1 && known[t] !== FILLED;
  };

  let changed = 0;
  for (let i = 0; i < n; i++) {
    let canEmpty = 0;
    let canFill = 0;
    for (let j = 0; j <= m; j++) {
      if (at(fwd, i, j) === 1 && at(bwd, i + 1, m - j) === 1) {
        canEmpty = 1;
        break;
      }
    }
    for (let j = 0; j < m && canFill === 0; j++) {
      const len = clue[j]!;
      const sMin = Math.max(0, i - len + 1);
      const sMax = Math.min(i, n - len);
      for (let s = sMin; s <= sMax; s++) {
        if (!strictFwd(s, j)) continue;
        if (!strictBwd(s + len, m - j - 1)) continue;
        let clear = 1;
        for (let k = s; k < s + len; k++) {
          if (known[k] === EMPTY) {
            clear = 0;
            break;
          }
        }
        if (clear === 1) {
          canFill = 1;
          break;
        }
      }
    }
    const cur = known[i]!;
    if (cur === FILLED) {
      if (canFill === 0) return -1;
      out[i] = FILLED;
    } else if (cur === EMPTY) {
      if (canEmpty === 0) return -1;
      out[i] = EMPTY;
    } else if (canFill === 0 && canEmpty === 0) {
      return -1;
    } else if (canFill === 1 && canEmpty === 0) {
      out[i] = FILLED;
      changed = 1;
    } else if (canFill === 0 && canEmpty === 1) {
      out[i] = EMPTY;
      changed = 1;
    } else {
      out[i] = UNKNOWN;
    }
  }
  return changed;
}

// ---------------------------------------------------------------------------
// Whole-grid solver
// ---------------------------------------------------------------------------

class Solver {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
  nodes = 0;
  nodeLimit: number;
  aborted = false;
  // Scratch reused by every line solve: sized for the longest line and the
  // longest clue list in this puzzle.
  fwd: Uint8Array;
  bwd: Uint8Array;
  line: Int8Array;
  lineOut: Int8Array;

  constructor(puzzle: Puzzle) {
    this.width = puzzle.width;
    this.height = puzzle.height;
    this.rows = puzzle.rows;
    this.cols = puzzle.cols;
    const maxLen = Math.max(puzzle.width, puzzle.height);
    let maxBlocks = 0;
    for (const c of [...puzzle.rows, ...puzzle.cols]) {
      if (c.length > maxBlocks) maxBlocks = c.length;
    }
    const cells = (maxLen + 1) * (maxBlocks + 1);
    this.fwd = new Uint8Array(cells);
    this.bwd = new Uint8Array(cells);
    this.line = new Int8Array(maxLen);
    this.lineOut = new Int8Array(maxLen);
    // Kept small on purpose: the fallback only ever finishes small
    // puzzles, and it finishes them within a handful of nodes (the
    // propagation and probing do the work). A puzzle that burns the whole
    // budget still scores 0, so the time is better spent staying inside
    // the 60 s wall for the whole set than chasing a lost puzzle.
    this.nodeLimit = 400 + Math.floor((puzzle.width * puzzle.height) / 16);
  }

  // Propagate lines until no line changes any cell. Returns false on
  // contradiction. Only the seeded lines are solved first; every line a
  // changed cell touches is solved after that, so a call that follows a
  // single new cell costs a few line solves instead of the whole grid.
  // With no seeds, every line is solved once to start.
  propagate(
    grid: Int8Array,
    seedRows: number[] | null = null,
    seedCols: number[] | null = null,
  ): boolean {
    const W = this.width;
    const H = this.height;
    const rowDirty = new Uint8Array(H);
    const colDirty = new Uint8Array(W);
    const rowStack: number[] = [];
    const colStack: number[] = [];
    const pushRow = (y: number): void => {
      if (rowDirty[y] === 0) {
        rowDirty[y] = 1;
        rowStack.push(y);
      }
    };
    const pushCol = (x: number): void => {
      if (colDirty[x] === 0) {
        colDirty[x] = 1;
        colStack.push(x);
      }
    };
    if (seedRows === null) {
      for (let y = 0; y < H; y++) pushRow(y);
    } else {
      for (const y of seedRows) pushRow(y);
    }
    if (seedCols === null) {
      for (let x = 0; x < W; x++) pushCol(x);
    } else {
      for (const x of seedCols) pushCol(x);
    }
    while (rowStack.length > 0 || colStack.length > 0) {
      while (rowStack.length > 0) {
        const y = rowStack.pop()!;
        rowDirty[y] = 0;
        const base = y * W;
        for (let x = 0; x < W; x++) this.line[x] = grid[base + x]!;
        const status = solveLine(
          this.line.subarray(0, W),
          this.rows[y]!,
          this.lineOut,
          this.fwd,
          this.bwd,
        );
        if (status === -1) return false;
        if (status === 1) {
          for (let x = 0; x < W; x++) {
            if (this.lineOut[x] !== UNKNOWN && grid[base + x] === UNKNOWN) {
              grid[base + x] = this.lineOut[x]!;
              pushCol(x);
            }
          }
        }
      }
      while (colStack.length > 0) {
        const x = colStack.pop()!;
        colDirty[x] = 0;
        for (let y = 0; y < H; y++) this.line[y] = grid[y * W + x]!;
        const status = solveLine(
          this.line.subarray(0, H),
          this.cols[x]!,
          this.lineOut,
          this.fwd,
          this.bwd,
        );
        if (status === -1) return false;
        if (status === 1) {
          for (let y = 0; y < H; y++) {
            if (this.lineOut[y] !== UNKNOWN && grid[y * W + x] === UNKNOWN) {
              grid[y * W + x] = this.lineOut[y]!;
              pushRow(y);
            }
          }
        }
      }
    }
    return true;
  }

  countUnknown(grid: Int8Array): number {
    let n = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
    return n;
  }

  // Try each unknown cell both ways at the root: a value that contradicts
  // fixes the cell to the other value. A trial that finishes the grid is
  // adopted outright. Capped by a fixed trial count so the cost is bounded
  // and identical on every run.
  probe(grid: Int8Array): boolean {
    const W = this.width;
    const maxTrials = 400;
    let trials = 0;
    let progress = true;
    while (progress && trials < maxTrials) {
      progress = false;
      for (let idx = 0; idx < W * this.height && trials < maxTrials; idx++) {
        if (grid[idx] !== UNKNOWN) continue;
        const y = Math.floor(idx / W);
        const x = idx - y * W;
        const trial = grid.slice();
        trial[idx] = FILLED;
        trials++;
        if (!this.propagate(trial, [y], [x])) {
          grid[idx] = EMPTY;
          if (!this.propagate(grid, [y], [x])) return false;
          progress = true;
          continue;
        }
        if (this.countUnknown(trial) === 0) {
          grid.set(trial);
          return true;
        }
        const trial2 = grid.slice();
        trial2[idx] = EMPTY;
        trials++;
        if (!this.propagate(trial2, [y], [x])) {
          grid[idx] = FILLED;
          if (!this.propagate(grid, [y], [x])) return false;
          progress = true;
          continue;
        }
        if (this.countUnknown(trial2) === 0) {
          grid.set(trial2);
          return true;
        }
      }
    }
    return this.countUnknown(grid) === 0;
  }

  // Pick the branching cell: the first unknown cell of the row or column
  // with the fewest unknown cells left. Branching on the most constrained
  // line keeps the tree shallow.
  pickBranch(grid: Int8Array): number {
    const W = this.width;
    const H = this.height;
    let bestCount = Number.MAX_SAFE_INTEGER;
    let bestIdx = -1;
    for (let y = 0; y < H; y++) {
      let n = 0;
      let first = -1;
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] === UNKNOWN) {
          n++;
          if (first < 0) first = y * W + x;
        }
      }
      if (n > 0 && n < bestCount) {
        bestCount = n;
        bestIdx = first;
      }
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      let first = -1;
      for (let y = 0; y < H; y++) {
        if (grid[y * W + x] === UNKNOWN) {
          n++;
          if (first < 0) first = y * W + x;
        }
      }
      if (n > 0 && n < bestCount) {
        bestCount = n;
        bestIdx = first;
      }
    }
    return bestIdx;
  }

  // Depth-first search over single-cell branches. The grid handed in is
  // already propagated; each child sets one cell and propagates only the
  // lines that cell touches. Returns true when grid holds a complete
  // solution. Stops cleanly once the node budget is spent, leaving the
  // caller's grid as the best partial answer.
  dfs(grid: Int8Array): boolean {
    this.nodes++;
    if (this.nodes > this.nodeLimit) {
      this.aborted = true;
      return false;
    }
    const idx = this.pickBranch(grid);
    if (idx < 0) return true;
    const W = this.width;
    const y = Math.floor(idx / W);
    const x = idx - y * W;
    for (const value of [FILLED, EMPTY]) {
      const child = grid.slice();
      child[idx] = value;
      if (!this.propagate(child, [y], [x])) continue;
      if (this.countUnknown(child) === 0) {
        grid.set(child);
        return true;
      }
      if (this.dfs(child)) {
        grid.set(child);
        return true;
      }
      if (this.aborted) return false;
    }
    return false;
  }

  solve(): Int8Array {
    const grid = new Int8Array(this.width * this.height);
    if (!this.propagate(grid)) return grid;
    if (this.probe(grid)) return grid;
    if (this.countUnknown(grid) === 0) return grid;
    this.nodes = 0;
    this.aborted = false;
    this.dfs(grid);
    return grid;
  }
}

// ---------------------------------------------------------------------------
// Row-by-row sampler (primary solver)
//
// Line solving alone settles almost nothing on these dense random puzzles,
// so cell-by-cell search wanders. Instead rows are assigned top to bottom,
// keeping every column exactly completable: each column clue is a small
// deterministic automaton (gap states plus one run state per filled cell
// of a block), and a backward table says which states can still finish in
// the rows that remain. A row placement is sampled only from cells whose
// value keeps its column completable, so the grid stays completable after
// every row and the last row forces every column to its accepting state.
// Dead ends backtrack to the previous row and resample. All randomness
// comes from a fixed-seed generator, and all budgets count nodes, so two
// runs agree byte for byte.
// ---------------------------------------------------------------------------

function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

interface Dfa {
  states: number;
  transEmpty: Int16Array;
  transFilled: Int16Array;
  // Accepting states: the gap after the last block, and the finished run
  // state of the last block (it may end exactly on the final cell).
  accept: Uint8Array;
}

// A clue as a deterministic automaton over one line's cells: gap states
// G_j (j blocks done) plus one run state per filled cell of a block.
function buildDfa(clue: number[]): Dfa {
  const m = clue.length;
  const runStart: number[] = [];
  let next = m + 1;
  for (let j = 0; j < m; j++) {
    runStart.push(next);
    next += clue[j]!;
  }
  const states = next;
  const transEmpty = new Int16Array(states).fill(-1);
  const transFilled = new Int16Array(states).fill(-1);
  for (let j = 0; j <= m; j++) {
    transEmpty[j] = j;
    if (j < m) transFilled[j] = runStart[j]!;
  }
  for (let j = 0; j < m; j++) {
    const len = clue[j]!;
    for (let r = 1; r <= len; r++) {
      const s = runStart[j]! + (r - 1);
      if (r < len) transFilled[s] = s + 1;
      // A block may only end once it reached its full length: ending it
      // early would leave a shorter block than the clue asks for.
      if (r === len) transEmpty[s] = j + 1;
    }
  }
  const accept = new Uint8Array(states);
  accept[m] = 1;
  if (m > 0) accept[runStart[m - 1]! + clue[m - 1]! - 1] = 1;
  return { states, transEmpty, transFilled, accept };
}

interface ColumnAutomaton {
  states: number;
  transEmpty: Int16Array;
  transFilled: Int16Array;
  bwdOk: Uint8Array;
}

function buildColumn(clue: number[], height: number): ColumnAutomaton {
  const dfa = buildDfa(clue);
  const { states, transEmpty, transFilled } = dfa;
  const m = clue.length;
  const bwdOk = new Uint8Array((height + 1) * states);
  for (let s = 0; s < states; s++) {
    if (dfa.accept[s] === 1) bwdOk[height * states + s] = 1;
  }
  for (let row = height - 1; row >= 0; row--) {
    for (let s = 0; s < states; s++) {
      let ok = 0;
      const e = transEmpty[s]!;
      const f = transFilled[s]!;
      if (e >= 0 && bwdOk[(row + 1) * states + e] === 1) ok = 1;
      if (ok === 0 && f >= 0 && bwdOk[(row + 1) * states + f] === 1) ok = 1;
      bwdOk[row * states + s] = ok;
    }
  }
  return { states, transEmpty, transFilled, bwdOk };
}

class RowSampler {
  width: number;
  height: number;
  rows: number[][];
  automata: ColumnAutomaton[];
  rand: () => number;
  nodes = 0;
  nodeLimit: number;
  aborted = false;
  maxTries = 40;
  colState: Int16Array;
  grid: Int8Array;
  allowFill: Uint8Array;
  allowEmpty: Uint8Array;
  suf: Uint8Array;

  constructor(puzzle: Puzzle, seed: number) {
    this.width = puzzle.width;
    this.height = puzzle.height;
    this.rows = puzzle.rows;
    this.automata = puzzle.cols.map((c) => buildColumn(c, puzzle.height));
    this.rand = mulberry32(seed);
    this.nodeLimit = 8000;
    this.colState = new Int16Array(puzzle.width);
    this.grid = new Int8Array(puzzle.width * puzzle.height);
    this.allowFill = new Uint8Array(puzzle.width);
    this.allowEmpty = new Uint8Array(puzzle.width);
    let maxBlocks = 0;
    for (const c of puzzle.rows) if (c.length > maxBlocks) maxBlocks = c.length;
    this.suf = new Uint8Array((puzzle.width + 1) * (maxBlocks + 1));
  }

  // Per-cell values row y may take without breaking any column's chance to
  // finish, from the current column states.
  computeAllow(y: number): void {
    const W = this.width;
    for (let x = 0; x < W; x++) {
      const a = this.automata[x]!;
      const s = this.colState[x]!;
      const f = a.transFilled[s]!;
      const e = a.transEmpty[s]!;
      this.allowFill[x] =
        f >= 0 && a.bwdOk[(y + 1) * a.states + f] === 1 ? 1 : 0;
      this.allowEmpty[x] =
        e >= 0 && a.bwdOk[(y + 1) * a.states + e] === 1 ? 1 : 0;
    }
  }

  // Suffix table for one row's clue under the current allow masks:
  // suf[pos][j] says blocks j.. can be placed in cells [pos, W).
  // Returns true when at least one placement exists.
  computeSuf(clue: number[]): boolean {
    const W = this.width;
    const m = clue.length;
    const stride = m + 1;
    const suf = this.suf;
    suf[W * stride + m] = 1;
    for (let pos = W - 1; pos >= 0; pos--) {
      suf[pos * stride + m] =
        this.allowEmpty[pos] === 1 && suf[(pos + 1) * stride + m] === 1
          ? 1
          : 0;
    }
    for (let j = m - 1; j >= 0; j--) {
      const len = clue[j]!;
      for (let pos = W; pos >= 0; pos--) {
        let ok = 0;
        if (
          pos < W &&
          this.allowEmpty[pos] === 1 &&
          suf[(pos + 1) * stride + j] === 1
        ) {
          ok = 1;
        }
        if (ok === 0 && pos + len <= W) {
          let clear = 1;
          for (let k = pos; k < pos + len; k++) {
            if (this.allowFill[k] === 0) {
              clear = 0;
              break;
            }
          }
          if (clear === 1) {
            if (pos + len === W) {
              if (j + 1 === m) ok = 1;
            } else if (
              this.allowEmpty[pos + len] === 1 &&
              suf[(pos + len + 1) * stride + j + 1] === 1
            ) {
              ok = 1;
            }
          }
        }
        suf[pos * stride + j] = ok;
      }
    }
    return suf[0] === 1;
  }

  // Does row y have any placement that keeps every column completable?
  // Used as a one-row lookahead: a candidate row is only accepted when
  // the next row still has somewhere to go.
  rowFeasible(y: number): boolean {
    this.computeAllow(y);
    return this.computeSuf(this.rows[y]!);
  }

  // Sample one placement for row y that keeps every column completable,
  // or null when no such placement exists from the current column states.
  sampleRow(y: number): Int8Array | null {
    const W = this.width;
    const clue = this.rows[y]!;
    const m = clue.length;
    this.computeAllow(y);
    if (!this.computeSuf(clue)) return null;
    const stride = m + 1;
    const suf = this.suf;
    const out = new Int8Array(W);
    let pos = 0;
    let j = 0;
    while (pos < W) {
      const canEmpty =
        this.allowEmpty[pos] === 1 && suf[(pos + 1) * stride + j] === 1;
      let canBlock = 0;
      if (j < m) {
        const len = clue[j]!;
        if (pos + len <= W) {
          let clear = 1;
          for (let k = pos; k < pos + len; k++) {
            if (this.allowFill[k] === 0) {
              clear = 0;
              break;
            }
          }
          if (clear === 1) {
            if (pos + len === W) {
              if (j + 1 === m) canBlock = 1;
            } else if (
              this.allowEmpty[pos + len] === 1 &&
              suf[(pos + len + 1) * stride + j + 1] === 1
            ) {
              canBlock = 1;
            }
          }
        }
      }
      let takeBlock = 0;
      if (canEmpty && canBlock === 1) takeBlock = this.rand() < 0.5 ? 1 : 0;
      else if (canBlock === 1) takeBlock = 1;
      else if (canEmpty) takeBlock = 0;
      else return null;
      if (takeBlock === 1) {
        const len = clue[j]!;
        for (let k = pos; k < pos + len; k++) out[k] = FILLED;
        pos += len;
        j++;
        if (pos < W) {
          out[pos] = EMPTY;
          pos++;
        }
      } else {
        out[pos] = EMPTY;
        pos++;
      }
    }
    return out;
  }

  dfsRow(y: number): boolean {
    this.nodes++;
    if (this.nodes > this.nodeLimit) {
      this.aborted = true;
      return false;
    }
    if (y === this.height) return true;
    const W = this.width;
    const saved = this.colState.slice();
    const tried = new Set<string>();
    for (let attempt = 0; attempt < this.maxTries; attempt++) {
      const placement = this.sampleRow(y);
      if (placement === null) break;
      let key = '';
      for (let x = 0; x < W; x++) key += placement[x] === FILLED ? '#' : '.';
      if (tried.has(key)) continue;
      tried.add(key);
      for (let x = 0; x < W; x++) {
        const a = this.automata[x]!;
        const s = this.colState[x]!;
        this.colState[x] =
          placement[x] === FILLED ? a.transFilled[s]! : a.transEmpty[s]!;
        this.grid[y * W + x] = placement[x]!;
      }
      // One-row lookahead: only keep this placement when the next row
      // still has a placement of its own. Without it, random early rows
      // strand the following row with nowhere to go.
      if (y + 1 < this.height && !this.rowFeasible(y + 1)) {
        this.colState.set(saved);
        continue;
      }
      if (this.dfsRow(y + 1)) return true;
      if (this.aborted) return false;
      this.colState.set(saved);
    }
    this.colState.set(saved);
    return false;
  }

  run(): Int8Array | null {
    this.colState = new Int16Array(this.width);
    this.grid = new Int8Array(this.width * this.height);
    this.nodes = 0;
    this.aborted = false;
    if (this.dfsRow(0)) return this.grid;
    return null;
  }
}

// ---------------------------------------------------------------------------
// Two-row sampler (primary solver)
//
// Sampling one row at a time fails: a randomly placed row almost never
// leaves the next row a placement of its own, so the search strands itself
// within a few rows. Sampling two rows JOINTLY fixes that: a dynamic
// program over the columns, whose state is the pair of row automata, finds
// row pairs that satisfy both rows' clues and keep every column
// completable, and a random walk through it draws one. Pairs are placed
// top to bottom with backtracking; a lone final row (odd height) falls
// back to the single-row sampler.
// ---------------------------------------------------------------------------

class PairSampler extends RowSampler {
  rowDfas: Dfa[];
  pairSuf: Uint8Array;
  allowedPairs: Uint8Array;
  pairMaxStates: number;

  constructor(puzzle: Puzzle, seed: number) {
    super(puzzle, seed);
    this.rowDfas = puzzle.rows.map((c) => buildDfa(c));
    let maxStates = 0;
    for (const d of this.rowDfas) if (d.states > maxStates) maxStates = d.states;
    this.pairMaxStates = maxStates;
    this.pairSuf = new Uint8Array(
      (puzzle.width + 1) * maxStates * maxStates,
    );
    this.allowedPairs = new Uint8Array(puzzle.width);
    this.nodeLimit = 250;
  }

  // Suffix table for the row pair (y, y+1): pairSuf[x][(s0, s1)] says the
  // columns from x on can be filled while both rows' automata move from
  // (s0, s1) to accepting states and every column stays completable.
  // Returns true when at least one pair exists from the current states.
  computePairSuf(y: number): boolean {
    const W = this.width;
    const d0 = this.rowDfas[y]!;
    const d1 = this.rowDfas[y + 1]!;
    const S0 = d0.states;
    const S1 = d1.states;
    const suf = this.pairSuf;
    const at = (x: number, s0: number, s1: number): number =>
      suf[(x * S0 + s0) * S1 + s1]!;
    const set = (x: number, s0: number, s1: number, v: number): void => {
      suf[(x * S0 + s0) * S1 + s1] = v;
    };
    // Which (row y value, row y+1 value) pairs keep each column completable.
    for (let x = 0; x < W; x++) {
      const a = this.automata[x]!;
      const s = this.colState[x]!;
      let mask = 0;
      for (let v0 = 0; v0 <= 1; v0++) {
        const mid = v0 === 1 ? a.transFilled[s]! : a.transEmpty[s]!;
        if (mid < 0) continue;
        for (let v1 = 0; v1 <= 1; v1++) {
          const end = v1 === 1 ? a.transFilled[mid]! : a.transEmpty[mid]!;
          if (end < 0) continue;
          if (a.bwdOk[(y + 2) * a.states + end] === 1) {
            mask |= 1 << (v0 * 2 + v1);
          }
        }
      }
      this.allowedPairs[x] = mask;
    }
    for (let s0 = 0; s0 < S0; s0++) {
      for (let s1 = 0; s1 < S1; s1++) {
        set(W, s0, s1, d0.accept[s0] === 1 && d1.accept[s1] === 1 ? 1 : 0);
      }
    }
    for (let x = W - 1; x >= 0; x--) {
      const mask = this.allowedPairs[x]!;
      for (let s0 = 0; s0 < S0; s0++) {
        for (let s1 = 0; s1 < S1; s1++) {
          let ok = 0;
          for (let p = 0; p < 4 && ok === 0; p++) {
            if ((mask & (1 << p)) === 0) continue;
            const v0 = p >> 1;
            const v1 = p & 1;
            const n0 = v0 === 1 ? d0.transFilled[s0]! : d0.transEmpty[s0]!;
            if (n0 < 0) continue;
            const n1 = v1 === 1 ? d1.transFilled[s1]! : d1.transEmpty[s1]!;
            if (n1 < 0) continue;
            if (at(x + 1, n0, n1) === 1) ok = 1;
          }
          set(x, s0, s1, ok);
        }
      }
    }
    return at(0, 0, 0) === 1;
  }

  // Draw one row pair from the table built by computePairSuf, or null when
  // the walk strands (which the table says cannot happen). colNext holds
  // each column's automaton state after both rows.
  walkPair(
    y: number,
  ): { row0: Int8Array; row1: Int8Array; colNext: Int16Array } | null {
    const W = this.width;
    const d0 = this.rowDfas[y]!;
    const d1 = this.rowDfas[y + 1]!;
    const S0 = d0.states;
    const S1 = d1.states;
    const suf = this.pairSuf;
    const at = (x: number, s0: number, s1: number): number =>
      suf[(x * S0 + s0) * S1 + s1]!;
    const row0 = new Int8Array(W);
    const row1 = new Int8Array(W);
    const colNext = new Int16Array(W);
    let s0 = 0;
    let s1 = 0;
    for (let x = 0; x < W; x++) {
      const mask = this.allowedPairs[x]!;
      const options: number[] = [];
      for (let p = 0; p < 4; p++) {
        if ((mask & (1 << p)) === 0) continue;
        const v0 = p >> 1;
        const v1 = p & 1;
        const n0 = v0 === 1 ? d0.transFilled[s0]! : d0.transEmpty[s0]!;
        if (n0 < 0) continue;
        const n1 = v1 === 1 ? d1.transFilled[s1]! : d1.transEmpty[s1]!;
        if (n1 < 0) continue;
        if (at(x + 1, n0, n1) === 1) options.push(p);
      }
      if (options.length === 0) return null;
      const p = options[Math.floor(this.rand() * options.length)]!;
      const v0 = p >> 1;
      const v1 = p & 1;
      row0[x] = v0 === 1 ? FILLED : EMPTY;
      row1[x] = v1 === 1 ? FILLED : EMPTY;
      s0 = v0 === 1 ? d0.transFilled[s0]! : d0.transEmpty[s0]!;
      s1 = v1 === 1 ? d1.transFilled[s1]! : d1.transEmpty[s1]!;
      const a = this.automata[x]!;
      const cs = this.colState[x]!;
      const mid = v0 === 1 ? a.transFilled[cs]! : a.transEmpty[cs]!;
      colNext[x] = v1 === 1 ? a.transFilled[mid]! : a.transEmpty[mid]!;
    }
    return { row0, row1, colNext };
  }

  dfsPair(y: number): boolean {
    this.nodes++;
    if (this.nodes > this.nodeLimit) {
      this.aborted = true;
      return false;
    }
    if (y >= this.height) return true;
    if (y === this.height - 1) {
      // Lone final row: any placement it returns completes every column.
      for (let attempt = 0; attempt < this.maxTries; attempt++) {
        const placement = this.sampleRow(y);
        if (placement === null) return false;
        this.grid.set(placement, y * this.width);
        return true;
      }
      return false;
    }
    if (!this.computePairSuf(y)) return false;
    const W = this.width;
    const saved = this.colState.slice();
    // The child's own pair table overwrites this frame's table and masks,
    // so keep copies to walk from again on the next attempt.
    const sufSaved = this.pairSuf.slice();
    const allowedSaved = this.allowedPairs.slice();
    const tried = new Set<string>();
    for (let attempt = 0; attempt < this.maxTries; attempt++) {
      const pair = this.walkPair(y);
      if (pair === null) break;
      let key = '';
      for (let x = 0; x < W; x++) {
        key += pair.row0[x] === FILLED ? '#' : '.';
        key += pair.row1[x] === FILLED ? '#' : '.';
      }
      if (tried.has(key)) continue;
      tried.add(key);
      this.grid.set(pair.row0, y * W);
      this.grid.set(pair.row1, (y + 1) * W);
      this.colState.set(pair.colNext);
      if (this.dfsPair(y + 2)) return true;
      if (this.aborted) return false;
      this.colState.set(saved);
      this.pairSuf.set(sufSaved);
      this.allowedPairs.set(allowedSaved);
    }
    this.colState.set(saved);
    return false;
  }

  override run(): Int8Array | null {
    this.colState = new Int16Array(this.width);
    this.grid = new Int8Array(this.width * this.height);
    this.nodes = 0;
    this.aborted = false;
    if (this.dfsPair(0)) return this.grid;
    return null;
  }
}

// ---------------------------------------------------------------------------
// Driver: one run answers every instance in the input directory.
// ---------------------------------------------------------------------------

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

function gridText(puzzle: Puzzle, grid: Int8Array): string {
  const W = puzzle.width;
  const lines: string[] = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < W; x++) {
      row += grid[y * W + x] === FILLED ? '#' : '.';
    }
    lines.push(row);
  }
  return lines.join('\n') + '\n';
}

const ids = readdirSync(INPUT_DIR).sort();
for (let k = 0; k < ids.length; k++) {
  const id = ids[k]!;
  const puzzle = parsePuzzle(
    readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8'),
  );
  const sampler = new PairSampler(
    puzzle,
    0x9e3779b9 ^ Math.imul(k + 1, 0x85ebca6b),
  );
  let grid = sampler.run();
  if (grid === null) {
    const single = new RowSampler(
      puzzle,
      0x9e3779b9 ^ Math.imul(k + 1, 0x85ebca6b),
    );
    grid = single.run();
  }
  if (grid === null) {
    const solver = new Solver(puzzle);
    grid = solver.solve();
  }
  mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
  writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), gridText(puzzle, grid));
}
