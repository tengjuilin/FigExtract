# figextract — development history (P0–P4)

Record of the dev/tuning phases that shaped the current design. Their logs/exports were moved to the
gitignored `_old/` (2026-10-19); the code paths that ran them (`run.py` phases p0–p4, prompt `v0_archive`,
archive task IDs like `01_barplot_vertical`) were removed — see git history before that date to re-run them.

## Removed conventions
- **Archive task IDs** (`01_…`, `101_…`, `79_pie`) resolved to factorial names via `ARCHIVE_ALIASES`. Archive
  37/38 (`pointplot_*_error_point_complex`) mapped to `pointplot_*_error_complex` (they never drew points).
  Logs in `_old/logs/p0`–`p3` use archive IDs and no longer export/rescore with current code.
- **Prompt `v0_archive`**: the per-task archive prompts. P1 showed no accuracy difference vs `v1_unified`.
- **Phases p0–p4** in `run.py` (table below).
- (superseded) Sample size N=30 figures × E=2 epochs (= archive's 60 calls/model/task). Repeat calls are
  highly correlated, so figures buy more precision than epochs; E≥2 keeps run-to-run variability measurable.
  Replaced by N=25 × E=1 (see CLAUDE.md).

## Dev budget ledger
| Phase | What | Est. | Actual cumulative |
|---|---|---|---|
| P0 | 28 tasks × 1 fig × 1 ep × 3 models | $0.53 | $0.33 (first gpt/sonnet attempt failed at $0: reasoning none) |
| P1 | 6 tasks × 5 figs × 2 prompts × 3 models | $0.66 | $1.11 |
| P2 | 4 tasks × 30 figs × 3 ep × 3 models | $3.96 | $5.68 |
| P3 | 2 tasks × 10 figs × medium reasoning | $1.84 | $6.17 |
| P4 | factorial smoke: 129 tasks × 1 fig × 1 ep × 3 models | $1.55 | $8.12 (+ $0.08 flash retry of 4 truncated → $8.21) |

Measured cost/call (minimal reasoning, P2): flash ≈ $0.0038, sonnet-5.5 ≈ $0.0040, gpt-6.1-sol ≈ $0.0049.
Full benchmark projection with the factorial (129 tasks × 30 × 2 = 7,740 calls/model): ≈ $29 (flash),
$31 (sonnet), $38 (gpt) — run on a separate budget. N=20,E=2 (meets ±0.25 per task) cuts this by a third;
factor main effects pool many tasks, so per-task N can be lower than for the 28-task design.

## Findings log
- P0: all 3 models parse 100% on all 28 tasks; median |screen error| ≈ 0.03–0.2 % of axis.
  Weak spots: gemini-flash on violin quartiles (Q1 1.2 %), pie (0.6 %); sonnet on pie (0.4 %), box Q1 (0.2 %).
- P1: prompt v0_archive vs v1_unified — no accuracy difference; v1 parse failures for Sonnet were
  parser issues (prose before CSV), fixed and rescored → 100 % parse for all.
- P2 (variance pilot, results/p2/power_*.csv): for ln |% screen error|, figure-level variance is tiny
  (s2_fig ≈ 0–0.15), group-within-figure dominates (≈0.35–1.1), epoch variance is non-trivial
  (sonnet/gpt ≈ 0.13–0.64, flash ≈ 0.42–1.38 — flash is much less run-to-run consistent).
  90th-pct CI half-width on task mean: N=20,E=2 → 0.21; N=30,E=2 → 0.17; N=20,E=3 → 0.20; N=40,E=2 → 0.15.
  **Decision: keep N=30, E=2** (beats the archive's 20×3 at equal cost; paired MDE ≈ 0.34 ln ≈ 30–40 %
  relative). N=20,E=2 is the cheapest design meeting ±0.25. For detecting smaller effects (e.g. vertical vs
  horizontal, Δ≈0.2–0.3 ln) use N≥40 on the tasks being compared rather than more epochs.
  Model ranking (mean ln screen err, lower = better): gpt-6.1-sol ≈ −3.2 < sonnet-5.5 ≈ −2.8 < flash ≈ −2.2.
- P3: reasoning_effort=medium gives no accuracy gain over minimal (Δ within ±0.25 ln) at 1–3× cost;
  Sonnet reports 0 reasoning tokens even at medium via OpenRouter; flash used ~3.2k reasoning tokens
  and one answer truncated at max_tokens=4096 → runner now uses 16384 for efforts above minimal.

- P4 (factorial smoke, 129 tasks, results/p4/): 100 % parse for all 3 models; only gaps were 4 gemini-flash
  log box/violin answers truncated at max_tokens=4096 — flash spent ~3.9k reasoning tokens at "minimal"
  (retry with 16384 used up to 8.3k, full coverage; logs/p4_flash_retry) → runner then used 16384 (now 2^16, see above).
  Mean ln |screen error| (location stats): log axes are harder for every model (Δ ≈ +0.1 gpt, +0.6 sonnet,
  +0.6 flash ln; median |Median| err on log box/violin 0.17 % vs 0.08 % linear); raw points hurt (Δ ≈ +0.4–0.5);
  violin/box hardest kinds, mean/point easiest; orientation, error bars and design have small effects.
  Single-figure smoke → treat as direction only.
- Timing (P2, minimal reasoning, max_connections=10): median latency/figure sonnet-5.5 3.3 s (p90 5.4),
  flash 3.9 s (p90 16.6 — long tail), gpt-6.1-sol 9.1 s (p90 14.6). Wall time is 2–4× latency (queueing).
  Accuracy–time: gpt most accurate but slowest; sonnet fastest with mid accuracy.
