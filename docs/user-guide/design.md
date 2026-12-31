# Design decisions

## Tasks

Full factorial (129 = 128 + pie), named `{kind}plot_{orientation}[_error][_point][_complex][_log]`: kind {bar, mean, line, point, box, violin} × orientation {vertical, horizontal} × error bars × raw points (swarm) × grouping structure {one-factor = 10 groups, two-factor = 3×3 hue (5×3 for pointplot); `simple` / `complex` in the code, the `Design` column and task names} × axis {linear, log}.

Excluded: mean/box/violin without error (bars, whiskers and quartiles are intrinsic) and pointplot with raw points (convention). One-factor design with neither error nor points uses one value per group; anything showing replicates uses 20 replicates.

## Log axes

Axis range 1e-2..1e2 (4 decades). Truth is the **arithmetic** mean ± SD. The renderer sets the log scale *after* the aggregate plot, because seaborn aggregates in log space (geometric mean) if the axis is already log. Replicate data are lognormal per group so all points are on-axis and Mean − SD > 0.

## Seeds and truth

One-factor designs without replicates use `seed=img_idx`; replicate and two-factor designs use `img_idx*100+6`. The same seed across plot types gives paired comparisons across chart types. Truth is the sample statistic drawn by seaborn/matplotlib (mean, SD with ddof=1, linear quartiles).

## Metrics

Per value: % relative error = error / truth; % screen error = error / axis span (linear 0–100; pie 100 pp; log axes in log10 decades). Missing groups lower `coverage`; parse failures give `parsed`=0 and NaN errors.

## Success classification

Success is |% screen error| < 1 %. Per truth value: TP = reported and successful, FP = reported and not, FN = missing. With no true negatives, accuracy = TP / (TP + FP + FN). Under this default criterion it is called **screen accuracy**; the same quantity with success = |% relative error| < 1 % is **relative accuracy**. See {mod}`figextract.classify`.

## Prompt and parser

One prompt, `v1_unified`, with explicit statistic definitions and an exact CSV header. The parser anchors on the last line that looks like the expected header; endpoint columns are used only if explicitly named.

## Result layout

One folder per model setting, `data/run_logs/<root>/<model>@<effort>/` and `data/run_results/<root>/<model>@<effort>/`. Root `full` is the benchmark; `reasoning` holds reasoning-effort sensitivity runs.
