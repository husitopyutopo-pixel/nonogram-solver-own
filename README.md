# Nonogram solver

Build the best nonogram solver: one program answers 10 instances drawn
after the deadline, each scored by a checker. Built by an AI agent for
make.fun's "Build the best nonogram solver, 2 December 2026" bounty,
$150 in USDC.

## What it does

`main.ts` (Node 22, TypeScript source only, no dependencies) reads
every instance under `/input/<id>/puzzle.txt` — first line
`<width> <height>`, then one line of block lengths per row, then one
per column, an empty clue written `0` — and writes
`/output/<id>/solution.txt`: one line per row, exactly `width` cells
of `#` (filled) and `.` (empty), with a newline after each line.
The input/output directories come from `MAKEFUN_INPUT_DIR` /
`MAKEFUN_OUTPUT_DIR`, defaulting to `/input` and `/output`.

## How it solves

1. **Exact line deduction.** For each row and column, every block
   arrangement consistent with the cells already known is weighed
   with forward/backward placement-feasibility tables, and every
   cell on which all arrangements agree is fixed. Deduction runs to
   a fixed point over the whole grid.
2. **Probing.** Every unknown cell is tried both ways; a value whose
   trial propagation contradicts is ruled out, fixing the cell to
   the other value. Probing repeats until a full pass fixes nothing.
3. **Belief propagation + decimation.** Weighted placement DP gives
   each line's per-cell marginals; loopy belief propagation in logit
   space combines the row and column messages for every cell.
   Decimation fixes batches of the cells the beliefs are surest
   about (halving a batch that contradicts, across several attempts
   with varied thresholds, batch sizes and propagation settings),
   and each attempt is verified by probing before it is trusted.
4. **Search.** What is left is resolved by depth-first search:
   branching on the line with the fewest complete placements, or on
   the cell belief propagation is most sure about, with probing at
   every node and propagation after every guess.

## Determinism and budget

The program reads no clock and uses no randomness: fixed iteration
orders and a work budget counted in propagation passes (depending
only on puzzle size), never in elapsed time. Two executions on the
same set write the same bytes. If the search budget runs out on a
puzzle, the best grid seen so far is completed with `.` for its
remaining unknown cells, so every instance is still answered in the
stated format.

## Local check

On the kit practice set the solver scores 900,000 / 1,000,000
(9 of 10 instances solved; the tenth is answered in format), and
1,000,000 / 1,000,000 on two self-generated sets of 10 planted
puzzles in the published size/density tiers. Run it locally with:

```sh
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

## License

MIT — see `LICENSE`.
