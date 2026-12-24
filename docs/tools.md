# Tools

### Config schema

`passivbot tool config-schema` prints the generated authored-v9 JSON Schema. Use `--check` for a
read-only freshness check, `--output PATH` to export it, or `--field DOTTED_PATH` for a separate
field metadata report. See [editor setup and validation boundaries](config_editor.md).

Most tools below require the full install profile:

```shell
python3 -m pip install -e ".[full]"
```

## Pareto dashboard for optimizer runs

`passivbot tool pareto-dash` scans a results directory for `<run>/pareto/` subdirectories and launches a Plotly Dash UI with scatter plots, histograms, suite-aware metrics, and CSV export. Use the full install profile (`python3 -m pip install -e ".[full]"`) if those dashboard dependencies are not already installed.

```shell
passivbot tool pareto-dash --data-root optimize_results --host 127.0.0.1 --port 8050
```

`--data-root` (default `optimize_results`) must point to the parent directory containing one or more `<run>/pareto/` run directories; switch between discovered runs using the dashboard's **Optimization Run** dropdown. Use `--host` (default `127.0.0.1`) and `--port` (default `8050`) to configure the bind address.

## Pareto single-candidate explorer

`passivbot tool pareto` reads a Pareto directory of JSON members, optionally filters it with
optimizer-style limit expressions, and selects one candidate using a named decision method.
If you omit the path entirely, it defaults to the newest local `optimize_results/.../pareto`
directory by lexicographic run-directory name, considering only runs whose `pareto/`
subdirectory contains at least one `*.json` candidate. If you point it at an optimize run
directory instead of the nested `pareto/` directory, it resolves that automatically. Pass a
candidate JSON to inspect a single file. CLI limits apply only when supplied on the command
line.

```shell
passivbot tool pareto optimize_results/.../pareto
passivbot tool pareto
passivbot tool pareto optimize_results/.../pareto --front
passivbot tool pareto optimize_results/.../pareto --list-metrics
passivbot tool pareto optimize_results/.../pareto -m reference \
  --target cagr_fraction_strategy_equity=0.10 \
  --target drawdown_max_fraction_strategy_equity=0.25
passivbot tool pareto optimize_results/.../pareto \
  -l 'drawdown_max_fraction_strategy_equity<=0.35' \
  -l 'cagr_fraction_strategy_equity>0.0' \
  --save-selected configs/promoted_candidate.local.json
passivbot tool pareto optimize_results/.../pareto \
  -l 'drawdown_max_fraction_strategy_equity<=0.35' \
  -l 'cagr_fraction_strategy_equity>0.0' \
  --save-filtered optimize_results/filtered_pareto
passivbot tool pareto -o sharpe_ratio_strategy_equity,cagr_fraction_strategy_equity,peak_recovery_max_days_strategy_equity \
  -m ideal
passivbot tool pareto optimize_results/... -m utility \
  --objectives cagr_fraction_strategy_equity,drawdown_max_fraction_strategy_equity \
  --weight cagr_fraction_strategy_equity=4 \
  --weight drawdown_max_fraction_strategy_equity=2 \
  --show-top 5
passivbot tool pareto optimize_results/... --scenario opt_2025_to_present
passivbot tool pareto --json
```

Available methods:

- `knee` - balanced compromise point when you want a compromise selector instead of ideal-point distance
- `reference` - closest to exact user-specified targets
- `aspiration` - smallest worst weighted shortfall from directional targets
- `ideal` - closest to the observed ideal point on the current front; default method
- `utility` - highest weighted normalized utility
- `lexicographic` - strict objective priority order
- `outranking` - simplified PROMETHEE-style pairwise net-flow ranking

The explorer applies limits first, rebuilds the nondominated front on the active objectives,
then normalizes and ranks only that front. Text and JSON output distinguish loaded candidates,
limit survivors, and active-front members (`active_front_count` in JSON). Equal active-objective
vectors retain the first member in filename order. It is intended for quickly
promoting one config out of a large Pareto front without opening the dashboard. Its selection
methods are practical decision heuristics for high-dimensional Passivbot fronts, not full formal
multi-criteria decision-analysis implementations.

Weighted methods exclude zero-weight objectives before rebuilding and normalizing the front.
The `reference` method preserves closest-target semantics: an exact target match may be dominated,
so it ranks and normalizes the full post-limit pool instead. Its output still reports the active
Pareto-front count, plus the ranked candidate count and normalization scope. JSON includes
`selection_count` and `normalization_scope` for every method.

For suite optimization results, `--scenario LABEL` projects every saved Pareto member onto that
scenario's stored metric values, applies CLI limits in that scenario context, rebuilds a
nondominated sub-front using the active objectives and their min/max goals, and then runs the selected
decision method. Suite artifacts store one mean value per scenario and metric, so explicit
non-`mean` limit statistics are unavailable in this mode. The rebuilt front covers only members of
the saved aggregate-suite Pareto front: candidates already discarded by the optimizer cannot be
recovered, so it is not the complete scenario Pareto front across all evaluated candidates.

For suite artifacts, an explicit limit `reducer` reduces the saved values
across the declared scenarios, even if that statistic was not saved by the original run.
Missing or unavailable values in that population make the limit fail with an error. Without
an explicit reducer, limits continue to use the stored aggregate. With `--scenario`, limits
use that scenario's scalar value; set `scenario=null` on a limit to reduce the full suite.

The terminal report shows the selected candidate and the next-ranked alternative by default.
Objective arrows show the direction used for ranking. The default table shows exact metric
keys and values in raw units, rounded to at most six significant digits for display. Use
the keys directly in filters such as
`-l 'cagr_fraction_strategy_equity_ew>0.5'`. Selection and JSON output retain full numerical
precision.

The table shows the best and worst observed value for each objective in the ranked pool. These
extrema can come from different files. When the method provides them, it also shows the selected
member's utility and the effective objective weights normalized to sum to one. With default
scaling, utility runs from zero at the worst value to one at the best value. A constant
objective has utility one. With fixed scales, the report labels the signed coordinates
`Scaled utility`.

`--show-top N` includes the selected member in the count. Use `--show-top 1` for just the selected
candidate. JSON and plots continue to include five ranked candidates by default. Their raw
objective deltas are alternative minus selected, in the metric's original units.

The report prints shell-ready commands to backtest the selected file and open the same source
and selection preferences in `pareto-plot`. The replay command includes the suite scenario when
one was selected. The plot command spells out `--objectives`, since `-o` names an output file in
`pareto-plot`.

Use `--front` to see active-front ranges and the file at each favorable endpoint without ranking.
It accepts `--objectives`, `--scenario` and limits. Use `--list-metrics` to see exact metric keys,
raw units, directions and value coverage for the source, with optional scenario and limits.
Use raw fractions for thresholds, targets and scales. Enter `0.05` for a threshold of `5%`.

New Pareto result filenames start with 24 hex characters of the full entry hash. If two entries
would use the same filename, the writer uses a longer prefix for the new entry. The CLI and HTML
viewer show the filename for new results. They abbreviate older full-length hash names to 24
characters and extend the label as needed to distinguish members. Existing files keep their
original names. Use the actual selected path for replay. The optimizer publishes new Pareto files
atomically, so its output filesystem needs to support hard links.

Use `--json` to save a versioned selection record. It identifies the loaded set by hashing
the ordered filename and file-digest pairs. The selected member and shortlist include SHA-256
digests of the exact result JSON bytes read. The record also includes the ranked pool size,
resolved objectives and directions, applied limits, method, scales, weights, targets and
sensitivity checks where applicable. Freeze a copy of a changing optimizer front if you need
to reproduce a decision later.

Use `-s FILE` / `--save-selected FILE` to copy the selected member without reserializing it. Use
`-f DIR` / `--save-filtered DIR` to copy every member retained immediately after limits and write
a `selection.json` manifest. Without limits, the filtered export contains every loaded member.
Scenario limits use the selected scenario's metrics; the export still represents the post-limit
set before the scenario-specific nondominated front is rebuilt. The two save options are mutually
exclusive.

Destinations must not overlap the source Pareto directory and must not already exist. Writes are
staged before installation. Concurrent destination mutation is outside the tool's contract.

When `optimize.scoring` scores the same metric from several bases, objectives are addressed by
their canonical keys: `metric.reducer` (for example `cagr_fraction_strategy_equity.min`) or
`metric@scenario` (for example `cagr_fraction_strategy_equity@base`). Use these keys in
`--objectives`, `--priority`, `--weight`, `--target` and `--scale`; for example
`--weight cagr_fraction_strategy_equity.min=2`. A metric scored once keeps its bare name. A bare
name for a repeated metric is ambiguous and is rejected with the available keys. A qualified key
for a metric that is not scored on that basis resolves from the saved suite statistic for that
reducer or the saved scenario value. Reducer suffixes are case-insensitive (`.MIN` means `.min`).
A qualified key that names the same basis as a metric's single saved objective keeps that
objective's saved goal. Other qualified keys use the metric's default direction, except that an
unscored `metric.std` has no default direction and is rejected. In `--weight`, `--target` and
`--scale`, the value follows the last `=`, so scenario labels may contain `=`. JSON selection
records include each objective's `key`.

With `--scenario LABEL`, one scenario has one value per metric. `std` objectives are dropped,
including a metric scored once with `reducer: std` or one that inherits `std` from
`backtest.reducer`, since cross-scenario spread is undefined on one scenario. The remaining objectives for a metric scored from several bases collapse to a single
objective when their goals agree. Messages on stderr report what was dropped or collapsed.
Conflicting `min` and `max` goals for the same metric are an error unless you choose objectives
explicitly with `--objectives` or `--priority`; that metric is then left out of the default set, and
`--scenario LABEL --objectives METRIC` still selects on it. `--list-metrics` and
`pareto-plot --list-metrics` apply the same projection and also work when no default objective
remains.

`-o` / `--objectives` is not limited to the original `optimize.scoring` list. You can also name
other stored metrics such as `sharpe_ratio_strategy_equity` as long as the Pareto JSON
members contain that metric and Passivbot knows whether higher or lower is better.
When requested as an objective, `peak_recovery_max_days_strategy_equity` defaults to minimizing
recovery days. A direction explicitly saved in `optimize.scoring` takes precedence.
Default scaling applies `(2 / pi) * atan(value)` and uses the ranked pool's min/max values.
Changing the pool can change the ranking scale. The front covers the saved candidates.
A newly constrained optimization can discover candidates discarded from the original front.

### Fixed scales, aspirations and sensitivity

Repeat `--scale METRIC=VALUE` once per active objective for `ideal`, `utility`,
`reference`, `aspiration` or `outranking`. A scale is the size of a meaningful
change in raw metric units. For example, a scale of `0.01` for a fractional Ulcer
Index means one percentage point. Fixed scales require finite active objective values.
For `reference`, fixed scales measure distance to the supplied raw target. Default scaling
clamps targets to the observed range. The ideal point still moves with the ranked pool when the method uses the observed ideal.

For `aspiration`, provide a finite target and positive scale for each active objective.
Each objective's shortfall is the gap in the unfavorable direction, divided by its scale
and floored at zero. The rank minimizes the largest weighted shortfall, then minimizes the
weighted sum of signed shortfalls. Exceeding an aspiration can improve the tie-break. The
nondominated pool is ranked after applying any explicit eligibility limits.

```sh
# Illustrative targets and scales. Replace them with your own preferences.
passivbot tool pareto optimize_results/.../pareto --method aspiration \
  --target position_held_time_weighted_mean_hours=24 \
  --target ulcer_index_fraction_strategy_equity=0.08 \
  --scale position_held_time_weighted_mean_hours=2 \
  --scale ulcer_index_fraction_strategy_equity=0.01 \
  --sensitivity-target-scales 0.5 --json > selection.json
```

Weighted methods probe transfers of one percentage point of total weight between pairs of
active objectives by default. Set `--sensitivity-weight-fraction` to change the transfer
or to `0` to disable these checks. For aspiration, `--sensitivity-target-scales` also
moves each target by the specified multiple of its scale in both directions. The probes
keep the ranked pool fixed. The report gives the number of checks that changed the pick and one
example when a check changed it. Use `--json` for every check.

### Attach native CPU qualification evidence

Use `--qualification FILE` with either Pareto command to display saved native CPU replay
evidence next to the selection. The operator supplies the evidence after replay. Candidate
entries join on the result file's byte SHA-256 from the selection record. Record the frozen
effective config digest separately, the native engine binary digest, and the digest of each
scenario's frozen replay input manifest, including data and execution assumptions. This sidecar
reports evidence independently of the ranking.

The following example uses placeholder SHA-256 digests. Replace them with digests from your run.

```json
{
  "schema_version": 1,
  "definition_version": 2,
  "engine": "rust_cpu",
  "engine_sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
  "scenarios": {
    "holdout-stress": {
      "split": "holdout",
      "execution": "stress",
      "start_date": "2026-01-01",
      "end_date": "2026-02-01",
      "inputs_sha256": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
    }
  },
  "candidates": {
    "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc": {
      "effective_config_sha256": "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd",
      "results": {
        "holdout-stress": {
          "status": "completed",
          "effective_start_date": "2026-01-01T00:00:00Z",
          "effective_end_date": "2026-02-01T23:59:00Z",
          "liquidated": false,
          "report": "replay/analysis.json",
          "metrics": {"drawdown_max_fraction_strategy_equity": 0.12}
        }
      }
    }
  }
}
```

Use `development`, `holdout` or `forward` for the split and `baseline` or `stress`
for execution. Scenario bounds accept inclusive UTC dates or UTC timestamps. Completed and
terminated results include the actual UTC replay bounds, liquidation flag, and a report
reference. Completed results also include raw metrics, including the native `metric_status`
entries for null values. A terminated result requires a reason and may include metrics.
An unavailable result includes a reason and optionally a report reference. An optional
top-level `incumbent` has the same shape as a candidate entry.

References are displayed as supplied. The evidence file is operator-attested. Use comparable
replays and keep unused holdouts separate from development scenarios.
See the [campaign qualification runbook](ai/runbooks/optimization_campaign.md#cpu-qualification-of-gpu-candidates).

## Pareto trade-off explorer

`passivbot tool pareto-plot [PATH]` exports a standalone HTML explorer with all saved
objective, aggregate/mean, and statistic metrics. Choose X/Y metrics or switch to X/Y/Z
inside the page. The viewer runs offline. Use the full install
profile (`python3 -m pip install -e ".[full]"`).

```bash
# Omit PATH to use the latest populated optimizer Pareto front.
passivbot tool pareto-plot --open
passivbot tool pareto-plot optimize_results/.../pareto --open
passivbot tool pareto-plot optimize_results/.../pareto --offline --open
passivbot tool pareto-plot optimize_results/.../pareto --list-metrics
# Optional positional metrics set the initial axes; the HTML still includes all metrics.
passivbot tool pareto-plot optimize_results/... \
  cagr_fraction_strategy_equity pain_index_fraction_strategy_equity sortino_ratio_strategy_equity \
  --output plots/tradeoffs.html --open
```

A run directory or individual candidate JSON is also accepted. If PATH is omitted, the tool
uses the lexicographically latest `optimize_results/<run>/pareto` containing candidates,
relative to the current working directory, matching the other Pareto tools. Run names include
timestamps; directory modification times do not affect selection. Empty and sidecar-only
fronts are skipped; malformed candidate data still fails visibly. Missing candidates produce
a clear error. Positional initial metrics follow an explicit PATH. Without positional
metrics, the first two finite-valued metrics (scoring objectives first) are selected.
Only exact current metric names are accepted. Metrics group objectives, other quantities
and named statistics; `stats.<metric>.<stat>` identifies an explicit stored statistic,
such as `stats.cagr_fraction_strategy_equity.mean`. Saved raw objectives take precedence
over aggregates, which take precedence over means. Current definition-version metadata
is required; stale engine-space records need fresh evaluation. Infinite and unavailable
facts retain explicit export statuses and have no plot coordinates. Off-axis filters
compare genuine infinite endpoints normally; missing or undefined values fail a filter.
Per-scenario values are not exported as separate metrics, except saved or active objectives keyed
`metric@scenario` (and active `metric.reducer` objectives), which get their own columns. No full
configs are embedded.

The **CLI selection** uses the same Python selector, objectives, and selection arguments as
`passivbot tool pareto`. It embeds the versioned record in the export, including ranking,
sensitivity and any matching qualification evidence. For example, use the same
`--method`, `--objectives` and `--limit` arguments in both commands. With `--scenario`,
the chart uses that scenario's stored values. Browser axis, direction and filter changes leave
the CLI selection fixed. The panel still identifies it when the selected point is off the chart
or excluded by a browser filter. Use `passivbot tool pareto PATH --json` for the CLI
selection record in a script.

Use `--open` for **Scoring pick after limits** and **Export filtered seeds**.
This mode serves the viewer on loopback until you press Ctrl+C. Use `--serve` to print the
viewer URL without opening a browser. The standalone HTML is also saved. Use
`--offline --open` to open that file directly. The loopback viewer adds enabled plot limits to any launch
limits and runs the Python CLI selector with the same method, active objectives, weights,
targets, and scenario. Expand **Scoring objectives for square marker** to rank the filtered
candidates using a subset of the objectives active at launch. An unchecked metric can
still serve as an axis or a limit. Changing scatter axes, their directions, or the
plotted-axis selector leaves this selection unchanged. The square marker shows the
scoring pick when it has finite coordinates on the current axes.

The loopback viewer uses CLI limit resolution. A limit on a named statistic requests that reducer.
The CLI resolves a limit on an ordinary metric from its saved aggregate or applicable fallback.
If a limit cannot be resolved or leaves no candidates, the viewer displays the CLI error.
**Export filtered seeds** saves the members that pass the limits beside the HTML in a new
directory. It preserves candidate bytes and includes only candidate files so the directory
can go directly to `passivbot optimize --start`.

**Copy commands** includes the Pareto selection command with the chosen objectives and exact limit arguments and a
backtest command for the selected file. Backtest replays the file and any selected scenario.
After export, copy the optimization command to use the selected source file as the base config,
the new directory as `--start`, and the applied constraints as `--limits`. Review the base
config before starting a new optimization. The exported candidates are evaluated under the
new run as usual.

Use **Selector on plotted axes** to rank candidates with finite coordinates that pass the plot
limits. The star marks the first candidate in **Plotted-axis shortlist**. Each axis scales to
its current visible raw range. An axis with range at most `1e-15` has zero distance and full
utility. Exact ties retain the saved loading order after any method-specific tie breaks.

| Selector | Preference |
|---|---|
| Euclidean ideal | Minimize weighted Euclidean distance to the best visible value on each axis. Equal weights are the default. |
| Knee point | Prefer the strongest bend toward the ideal from the axis extremes, using only non-dominated visible points. Falls back to maximin if no bend toward the ideal is detected. |
| Maximin | Maximize the worst normalized axis utility, then favor higher total utility. |
| Weighted utility | Maximize the weighted average of normalized axis utilities. |
| Axis priority | Optimize X first. Use Y and then Z to break ties. |

The knee selector adapts the idea of finding the largest bulge of a Pareto front to the
visible saved points. See [Das's characterization of Pareto knees](https://doi.org/10.1007/BF01195985).

The **theoretical ideal** diamond combines the best visible value on each axis. Different
candidates can provide those values. Direction controls default to saved scoring goals or
known metric goals. For a metric without a known goal, an enabled floor suggests higher and
an enabled ceiling suggests lower. You can override either direction in the axis control.
Choose a direction manually if there is no enabled limit on an undirected metric.
In 2D, maximization axes are reversed so better values
lie toward the lower-left. 3D axes use normal orientation. **Download view JSON** captures
the plotted-axis ranking with candidate filenames, raw values, and scores. The JSON also
records the axes, directions, enabled limits, and selector settings.

Limit cards offer inclusive floors and ceilings, a slider over the saved range, and an exact
numeric input that also permits thresholds outside that range. Moving a slider or entering a
number enables the limit. Uncheck its box to disable it. **Add** creates a limit on any metric.
Enabled limits apply across all views and remain active when axes change. **Reset all limits**
restores the unfiltered data. The scatter reports exclusions from limits and missing axis
values separately. In 2D, the axes and Y color scale fit the plotted candidates when enabled
limits change. In 3D, the axes, Z color scale, and camera stay stable during filtering. Hover
for candidate filenames and raw values, drag to zoom in 2D or rotate in 3D, or use the toolbar
to reset or export PNG.

**Metric profiles** shows parallel coordinates for up to eight metrics among candidates that
pass the plot limits. Each metric scales to its finite range in that pool, with better values
toward the top when a direction is known. Larger values go toward the top for metrics with
unknown direction. Constant values sit in the middle and missing values leave gaps. Click a
scatter or profile point, or use **Inspect candidate**, to compare its raw metrics and deltas
with the scatter pick.

**Parameter correlations** ranks numeric bot parameters and per-coin bot overrides by the
absolute Pearson or Spearman coefficient for a chosen backtest metric. It uses candidates
that pass the plot limits and requires at least three finite paired observations and
variation in both variables. The table shows up to 20 results and their pair counts.
Search by parameter path or click a result for a scatter of the raw values. Correlations
describe associations among saved candidates and can reflect other parameters that vary
alongside the selected parameter.

Missing optional metrics are recorded as unavailable. Missing required scoring objectives
fail through the shared loader. JSON sidecars without scoring metadata are ignored.

Default plots go in `pareto_plots/` under the current working directory, named after the
input: `optimize_results/<run>/pareto` or its run directory produces `pareto_plots/<run>.html`;
a custom front directory uses its directory name, and a single JSON uses its filename stem.
Both initial dimensions use the same filename because the HTML supports switching views.
The generated directory is ignored by Git. `--output` overrides this location. Use `--force`
to replace existing output and `--open` to launch a browser. Regenerate older HTML files
to obtain the new controls. Exports contain filenames, saved metric values, varying numeric
bot parameters, and any attached qualification evidence, so keep plots made from private
results private. Large fronts produce larger HTML files.

## Pareto transformations / static plots

`pareto-transform --prune` previews which candidate files to remove from a saved front.
Add `--apply` to remove them. Replay saved configurations to obtain current metrics from
legacy results. The retired `--convert-metrics` flag leaves the original artifacts intact.
The legacy `src/pareto_store.py` produces quick matplotlib scatter plots.

```shell
passivbot tool pareto-transform optimize_results/.../pareto --prune 100 --seed 0
python3 src/pareto_store.py optimize_results/.../pareto/
```

`passivbot tool pareto-analyze` inspects a Pareto front's config and metric distributions,
including the strongest metric-to-metric correlations among the displayed metrics.
`passivbot tool pareto-compress` selects a compact representative subset from a front, and
`passivbot tool merge-paretos` merges Pareto fronts into starting configs.

```shell
passivbot tool pareto-analyze optimize_results/.../pareto
passivbot tool pareto-compress optimize_results/.../pareto 8 --output-dir selected_pareto_8
passivbot tool merge-paretos optimize_results/run_a/pareto optimize_results/run_b/pareto merged_seeds
passivbot optimize search-config.json --start merged_seeds
```

Merge current v9 fronts that use the same strategy and HSL scope. The output retains each
enabled side's inherited numeric settings and can seed a fresh search. The new search owns
side activation, bounds, and scoring. Give the search independent long and short bounds for
any tuned parameter whose values differ between the two merged sides.

## Optimizer starting-config preselection

By default, `passivbot optimize -t/--start` accepts ordinary configs or Pareto artifacts, extracts
their bot parameters, and re-evaluates every unique seed under the new run. Add
`--filter-starting-configs` to filter metric-bearing Pareto artifacts before seed extraction using
the optimizer's final effective limits, including config limits and CLI `--limits`, `--limit`, and
`--clear-limits` changes. A `penalize_if: auto` limit takes its direction from this run's
`optimize.scoring` goals, exactly as the optimizer's own limit checks do:

```shell
passivbot optimize path/to/suite-config.json \
  -t optimize_results/.../pareto \
  --filter-starting-configs \
  -l 'cagr_fraction_strategy_equity>0.0' \
  -l 'peak_recovery_max_days_strategy_equity<100' \
  -l '{"metric":"peak_recovery_max_days_strategy_equity","penalize_if":"greater_than","reducer":"max","value":120}'
```

Optionally add `--compress-starting-configs N` to retain at most
`N` filtered candidates using the same `anchors-farthest` objective-anchor and diversity selection
as `passivbot tool pareto-compress N`. Compression may also be used without filtering:

```shell
passivbot optimize path/to/suite-config.json \
  -t optimize_results/.../pareto \
  --filter-starting-configs \
  --compress-starting-configs 60 \
  -l 'drawdown_max_fraction_strategy_equity<0.5 scenario=base'
```

Both options trust the metrics and objectives stored in the seed artifacts. Passivbot cannot prove
that their coin universe, exchanges, date range, scenarios, or other backtest settings match the
new optimization, so it logs a warning whenever metric-based preselection is enabled. This workflow
is best suited to restarting a comparable optimization with stricter limits. When seeds come from
different runs or ordinary configs, omit these options so every seed is evaluated before selection.
Metric-based preselection fails instead of guessing when JSON seeds lack usable Pareto metrics, a
configured limit metric cannot be resolved, stored artifacts are malformed, or filtering rejects
every candidate. Survivors are still quantized, deduplicated, and re-evaluated normally by the new
optimization.

## Iterative backtester utilities

`src/tools/iterative_backtester.py` and `iterative_history_plot.py` help replay slices of the backtester (or real fills) interactively so you can inspect order-by-order behaviour. Useful when tuning configs by hand.

```shell
passivbot tool iterative-backtester configs/your_config.json --auto-run
passivbot tool iterative-backtester configs/examples/default_trailing_martingale_long.json --auto-run \
  --override backtest.start_date=2022-01-01 \
  --override backtest.end_date=now \
  --quit-after-run
passivbot tool iterative-history-plot backtests/iterative/SESSION/history.jsonl
```

Pass either the session directory or its `history.jsonl` file to the plotter.
Choose stored scoring or limit metrics with `--x-metric` and `--y-metric` when the
session did not collect the defaults.

The iterative backtester ranks runs feasibility first: the best run and the Pareto view compare
total limit violation before objective values, as the optimizer does. It has no suite, so scoring
objectives and limits with a named `scenario` are rejected.

Iterative sessions use the [shared session naming format](backtesting.md#backtest-results)
under `backtests/iterative/`. The setup fingerprint describes the initial configuration,
scoring and loaded data. Individual iterations use `run_000001/`, `run_000002/`, etc.;
their execution timestamp remains in `analysis.json` rather than another directory component.
Changing dataset inputs starts a new session with an updated setup fingerprint; numbering restarts
there, while all earlier session artifacts remain intact. Iteration directories are created
exclusively to prevent accidental replacement.

For completed backtest runs, see also:

- `passivbot tool backtest-report` – Render plots or equity CSVs from a saved backtest without replay; see [saved facts and reports](backtesting.md#saved-facts-and-reports).
- `passivbot tool backtest-dash` – Inspect a saved backtest in a localhost browser analyzer; see [saved facts and reports](backtesting.md#saved-facts-and-reports).

## Trailing parameter inspector

`passivbot tool trailing-inspect` explains the effective `trailing_martingale` entry and close
behavior. It is offline and read-only. Passing only a config path produces an overview for both
sides across quiet, normal, and high example log ranges plus 0%, 50%, and 90% usage of the
effective exposure limit. Each row shows the threshold and retracement percentages, threshold
price, nominal reversal-confirmation price, and Rust order-reference price from a readable 100.0
average-position-price anchor. Use `--price-anchor` to change it.

With a config, the overview labels each side as active or dormant and explains entry cooldown,
simultaneous versus staged entry ladders, EMA gating, log-range/exposure sensitivity, recursive
close sizing, and relevant portfolio/PnL risk paths. Without a config, only strategy defaults are
loaded, so runtime paths are explicitly labeled as unknown. The descriptions are heuristics for
intuition, not assessments of strategy quality.

Without either a positional config path or `--config`, the command uses the Rust-owned strategy
defaults. A positional config path or the legacy `--config` form loads canonical
`bot.<side>.strategy.trailing_martingale` parameters. Individual flags override either source.
Price offsets and trailing distances are scale-one fractions, so `0.01` means 1%.
Exposure-ratio inputs describe usage of the effective exposure limit. Log-range inputs
are EMAs of `ln(high / low)`.

```shell
passivbot tool trailing-inspect configs/examples/default_trailing_martingale_long.json
passivbot tool trailing-inspect configs/examples/default_trailing_martingale_long.json \
  --side long --price-anchor 250

# Customize exposure ratios and raw logarithmic high/low range scenarios.
passivbot tool trailing-inspect configs/examples/default_trailing_martingale_long.json \
  --exposure-ratios 0,0.25,0.5,0.75,0.95 \
  --log-range-scenarios quiet:0.001:0.0005,normal:0.005:0.0025,high:0.015:0.0075

# Detailed single-scenario mode remains available.
passivbot tool trailing-inspect \
  --symbol COIN --side long \
  --position-size 150 --position-price 20 \
  --wallet-exposure 0.6 --effective-wallet-exposure-limit-ratio 0.9 \
  --log-range-ema-1m 0.007 --log-range-ema-1h 0.0033

passivbot tool trailing-inspect configs/examples/default_trailing_martingale_long.json \
  --side long --position-price 20 \
  --wallet-exposure 0.6 --effective-wallet-exposure-limit-ratio 0.9 \
  --log-range-ema-1m 0.007 --log-range-ema-1h 0.0033 \
  --entry-threshold-base 0.02 --json
```

## Config cleanup and formatting

`passivbot tool clean-config SRC DST` exports a clean config offline. The default `--mode full`
uses the shared config normalization and schema cleaner: fill missing defaults, normalize supported
values, remove recognized result/helper metadata and inactive strategy subtrees/bounds, then sort
keys and write streamlined JSON. It accepts v9 configs and saved results, including Pareto files
whose nested `config` omits `live`. The default and projected exports require a `bot` object.
A missing bot side stays disabled. The command preserves authored date tokens such as `"now"`, approved/ignored coin
lists and file references, sparse coin overrides, scenarios, reducers and optimizer runtime pins.
It does not apply optimizer pins to bot values or flatten referenced override files.

An omitted `live` section receives the usual schema defaults, including the default account
alias. `compact` preserves the omission. An explicit `live` must be an object. Check
`live.account.user` and approved coins before live use. Neither coin overrides nor recorded
dataset membership grant approval.

Use `passivbot tool clean-config pareto.json config.json` to keep the original result.
`passivbot tool clean-config pareto.json --in-place` replaces it with the config alone,
discarding metrics, suite metrics and provenance. Cleanup accepts one wrapper level and
rejects unrelated fields alongside `config` to avoid discarding other settings.

Cleanup modes standardize numeric output using declared field types: float settings use `0.0`
and integer settings use `0`, including sparse coin patches, scenario overrides, runtime pins
and optimizer bounds. Position counts use integers. Fractional values are never rounded to match
an integer default, and converting an integer to a float must preserve its value exactly.
Supported override selectors use their canonical field types. Numeric market-setting overrides
such as `price_step`, `qty_step`, `min_qty`, `min_cost`, contract multipliers and fees use floats.
Optimizer limit thresholds and range endpoints also use floats, regardless of list order.
Relative `override_config_path` values are kept verbatim and resolve relative to the exported
config's directory in the existing `full`, `live`, `backtest` and `optimize` modes. Keep those outputs
beside the input or update their references when relocating them. `compact` rebases those references
to the destination directory; `resolved` replaces them with validated inline pins.

Modes:

| Mode | Output |
| --- | --- |
| `full` (default) | All canonical sections, including backtest and optimize |
| `live` | `config_version`, `bot`, `coin_overrides`, `live`, `logging`, `monitor` |
| `backtest` | Backtest inputs and shared bot/live/logging sections; no optimize or monitor |
| `optimize` | Optimizer and backtest inputs with shared bot/live/logging sections; no monitor |
| `compact` | Authored settings with redundant defaults removed; retain eligibility, search policy, sparse pins, scenarios, explicit nulls and optional HSL authorization |
| `resolved` | Complete defaults, local approved/ignored list contents and validated inline coin overrides, including sources in scenario/runtime patches |
| `format` | Strict JSON formatting only; preserve every value, numeric spelling and duplicate object member |

`compact` verifies that the normal loader produces the same canonical policy after pruning.
Context-dependent defaults conservatively retain authored settings. It keeps the authored bounds
section, including sparse or empty bounds, rather than replacing it with a recommended search space.

`resolved` snapshots local list files using the loader's existing lookup rules and resolves coin
override files relative to their source config. It retains date tokens and null inheritance; it
does not apply optimizer pins to root bot settings. Dataset files and exchange capabilities are
outside this policy snapshot. An `approved_coins="all"` universe cannot be expanded offline, so
resolved export requires explicit lists. Missing list files fail instead of becoming coin names.

Cleanup accepts final canonical v9 configuration and explicitly extracts supported config wrappers
and known top-level result metadata from saved artifacts. It rejects unknown authored keys and
obsolete structural aliases rather than silently dropping or migrating them. Output modes select
sections only after validation. Only `format` accepts arbitrary JSON (including arrays and result
documents) without requiring a config; it preserves numeric spelling and duplicate members.
Semantic cleanup rejects duplicate object keys. Sparse coin/scenario patches remain sparse.
Cleanup can apply documented normalization/defaults; inspect new output before adopting it.
Released v8 inputs require [explicit migration](v8_to_v9_migration.md) with chosen spans and
required acknowledgments. Pre-v8 layouts and the removed v7 strategy are unsupported.

```shell
# Default full cleanup to a separate file.
passivbot tool clean-config configs/private/input.json configs/private/clean.json

# Lean live export, preserving strategy and live policy.
passivbot tool clean-config configs/private/input.json configs/private/live.json --mode live

# Formatting only, without schema/default changes or metadata removal.
passivbot tool clean-config input.json pretty.json --mode format
passivbot tool clean-config input.json pretty.json --mode format --sort-keys --max-inline 100

# Compact editing and a resolved local policy snapshot.
passivbot tool clean-config input.json compact.json --mode compact
passivbot tool clean-config input.json resolved.json --mode resolved

# Explicit in-place replacement (never the default).
passivbot tool clean-config configs/private/input.json --in-place

# Bulk: depth 1 (default) selects direct .json files; 2 includes one subdirectory level.
# Keep relative paths and filenames under a separate destination tree.
passivbot tool clean-config configs/private/raw configs/private/clean --max-depth 2
passivbot tool clean-config configs/private/raw --in-place --max-depth 3 --mode format

# Read-only preview; --check exits 1 if any source would change, 0 if already clean.
passivbot tool clean-config configs/private/raw --dry-run --max-depth 2
passivbot tool clean-config configs/private/raw --check --max-depth 2
```

`SRC DST` is required unless `--in-place`, `--dry-run` or `--check` is selected. Existing destinations
are refused unless `--overwrite` is specified; even then a destination cannot alias a source file.
Directory source/destination trees must be disjoint. Bulk discovery skips symlink files/directories.
A directly selected source symlink can be cleaned in place, preserving the link and replacing its
target. Directory depth must be at least 1; `--max_depth` is an alias for `--max-depth`.

Single `.hjson` sources are parsed as HJSON; `--include-hjson` also selects them in bulk. Outputs
retain their relative names/extensions and contain JSON, which is valid HJSON. Use `--input-format
hjson` for HJSON stored in a `.json` file or `--input-format json` to force strict JSON. Format mode
requires strict JSON. `--indent` and `--max-inline` control formatting; cleanup modes always sort
keys while format mode sorts only with `--sort-keys`.

The complete selected batch is parsed/normalized before any write. Validation failures leave all
inputs and outputs untouched. Publication is atomic **per file**, preserving permissions and
ownership of replaced files; new config files are private (owner read/write). A later filesystem
failure can leave earlier files in a bulk run completed; the batch is not a directory transaction.
The tool makes no network or authenticated exchange calls and starts no bot.

`streamline-json` retains its existing in-place, recursively selected formatting interface for
compatibility. Prefer `clean-config --mode format` for explicit output paths and bounded depth.

### Optional directional refactoring

`clean-config` and `migrate-config-v9` share two opt-in refactoring flags. Their defaults preserve
the existing source policy; ordinary `compact` output still retains explicit side pins even when
they equal a common value. Refactoring is unavailable with `--mode format`.

| Flag | Choices and effect |
| --- | --- |
| `--disabled-sides` | `preserve` (default) retains the existing activation and profiles; `disable` explicitly disables dormant sides while retaining their parameters; `omit` removes dormant side profiles and their unused side policy. |
| `--bot-layout` | `preserve` (default) keeps existing scopes; `global` puts a single active directional profile in `bot.global`, leaving its side block with activation; `side` puts directional profiles in their respective side blocks. Portfolio settings remain under `bot.portfolio`. |

A dormant side is explicitly disabled or has zero total exposure or zero positions after normal
loading. Migration uses resolved released-v8 defaults and normalized position counts. Automatic
disabling or omission rejects alternate fixed/scenario or optimizer contexts that can make the
side usable, including stored scenarios whose suite is currently disabled. Existing validation
still rejects positive exposure with zero positions; these flags do not repair invalid capacities.
Coin policy and optimizer transforms participate in validation; ambiguous transformations fail
with an actionable error rather than silently dropping a reachable profile.

`global` requires exactly one retained side that is enabled and has positive exposure and position
capacity. Retained dormant profiles keep their own values, and side-specific optimizer bounds may
remain side-specific. Both layout changes reject nonempty `optimize.bounds.global`: declare the
intended side bounds explicitly first, or retain `--bot-layout preserve`. Refactoring never combines
independent optimizer coordinates merely because their current values or bounds are equal.

`omit` removes the dormant side's profile, bounds and inline side patches, reporting the removals.
It cannot remove long while `mirror_short_from_long` consumes its profile. Any remaining referenced
coin override file, including fixed/scenario references, requires an initial `--mode resolved`
export to inline validated sources before omission. The tool does not modify referenced files;
reloadable approved/ignored coin-list files remain supported.

Omitting a side discards its profile, so later enabling it uses inherited or schema defaults.
Disabled sides still manage held positions; changing their inherited parameters can change closes
and protection. Inspect the reported changes and warnings before adopting the output. Moving an
active profile to global also makes it follow future common edits. Exposure budgets remain per
side if another direction is later enabled.

`clean-config` prints change reasons and warnings to stderr, including during `--dry-run` and
`--check`. Migration includes them in its usual change report and warnings.

```shell
# Retain dormant profiles but make their disabled status explicit.
passivbot tool clean-config input.json disabled.json --disabled-sides disable

# Discard a dormant opposite profile and use one shared directional base.
passivbot tool clean-config input.json lean.json --mode compact \
  --disabled-sides omit --bot-layout global

# Keep directional settings under their respective side blocks.
passivbot tool clean-config input.json directional.json --bot-layout side
```

## Explain a config setting

```shell
passivbot tool config-explain input.json bot.long.risk.unstuck.ema_span_0_minutes
passivbot tool config-explain input.json bot.long.risk.unstuck.ema_span_0_minutes --coin BTC --json
passivbot tool config-explain input.json bot.long.risk.unstuck.loss_allowance_fraction --scenario base --optimize
```

The read-only offline report shows the value, declared type, scope, unit/denominator when known,
declared default, authored/default/override sources and optimizer bounds/fixed selectors. Unknown
metadata stays unknown. `--optimize` applies fixed runtime settings and existing optimizer transforms;
`--scenario` selects an explicit scenario label and applies its dates, exchanges and authored
overrides. `--coin` inspects the validated file/inline coin pins after those layers. Reports remain
separate from config objects and are not accepted as authored configuration.

The authoring views accept valid sparse configs and preserve whole-section omission.
Both sides default to disabled when `bot` is omitted or empty. Search
treatment distinguishes a sampled gene from effective fixed/runtime/scenario shadowing and retains
the original gene status and bounds. Omitted independent genes are fixed at their configured values;
enabled optimizer relationships report their actual derived targets and dependency paths, including
coupled spans that are absent from the genome. Scenario optimizer metadata does not redefine the
outer search space. Bound declarations and their derived bot targets retain separate provenance.
`--coin` selects a normalized authored override key; exact market
and exchange-qualified identifiers remain intact. Mapping a different market alias requires prepared
market metadata and is outside this offline view.

An explanation does not discover exchange markets or prepared dataset membership. The `all`
sentinel remains visibly unresolved. Scenario eligibility questions require a prepared dataset;
inspect the `backtest.scenarios` record directly for the requested selection instead of treating
that request as established historical membership.
The migration tools retain their own reports and explicit semantic choices; all cleanup modes use
the shared config pipeline rather than adding a second migration implementation.

### Related config authoring tools

- `passivbot tool compose-coin-overrides` – Compose a directory of single-coin configs into one config with minimal inline `coin_overrides`; see [composing single-coin configs](coin_overrides.md#composing-single-coin-configs).
- `passivbot tool optimizer-bounds` – Explicitly apply recommended `optimize.bounds` presets to a v9 config; see [optimizer bounds](configuration.md#bounds) and [optimizing](optimizing.md#running-optimization).

## Historical data helpers

- `passivbot download` – Pre-warm the v2 OHLCV store using the same config/date/exchange selection as backtesting.
- `passivbot tool inspect-ohlcvs` – Inspect v2 OHLCV cache metadata and gaps.
- `passivbot tool pad-historical-daily` – Legacy daily OHLCV conversion that fills missing minutes
  with synthetic rows. It previews by default and writes only with `--apply`. Keep padded files
  out of v2 imports that treat input rows as observed candles.
- `passivbot tool verify-hlcvs-data summarize PATH --json` – Verifies prepared v9 dataset
  manifests and artifacts in plain or gzip-compressed NPY form, including strict timestamp order.
  Reports invalid and skipped paths and exits nonzero when verification is incomplete.
  `--fast` skips extra statistics while still verifying the artifacts.
  For historical daily shards, generate current manifests with `hash-historical`.
  `compare-historical-hashes --apply --local-root PATH` requires two current manifests
  and removes only mismatched files whose hashes still match the first manifest.
- `passivbot tool streamline-json` – Normalizes/compacts JSON configs (`passivbot tool streamline-json configs/examples/default_trailing_martingale_long.json`).
- `passivbot tool cache-integrity-doctor` – Read-only local cache smoke report for missing roots, file counts/sizes, cache-family summaries, report-only warm-cache readiness evidence, v2 candle coverage/gap evidence with interior/boundary gap summaries, fill/HSL metadata evidence, and empty or corrupt JSON/NDJSON/NPY artifacts.
- `passivbot tool candle-doctor` – Audits legacy `caches/ohlcv/...` shards for corruption, stale
  index entries, and legacy-format issues. Add `--fix` to apply automatic repairs before
  importing into the v2 store. Repairs preserve index paths that already point to the scanned
  shard and resolve the parent directory of replacement paths. If timestamp alignment moves a
  shard maximum that matches the indexed final candle, repair updates that final timestamp using
  the aligned maximum and any later verified in-day maxima. The command exits nonzero when
  errors remain.
- `passivbot tool ohlcvs-doctor` – Audits current v2 data chunks and their SQLite catalog.
  `--repair-catalog` indexes valid chunks and rebuilds bounds, while `--prune-missing-catalog`
  removes catalog rows for missing chunk files. Opening an existing catalog can initialize its
  SQLite metadata. Use `cache-integrity-doctor` for a read-only inventory.
- `passivbot tool import-historical-data` – Explicitly imports validated legacy daily-cache or historical shards into the current OHLCV store. Dry run is the default; `--execute` writes missing rows while preserving valid current rows and every source file. Startup never performs this conversion.
- `passivbot tool data-cache` – Export or import verified portable offline OHLCV and prepared-dataset bundles; see [portable cache snapshots](backtesting.md#portable-cache-snapshots).
- `passivbot tool organillo-validate` – Validate an external historical coin-eligibility CSV offline; see [Organillo](organillo.md).


### Explicit historical import

```sh
passivbot tool import-historical-data --legacy-root historical_data \
  --source-layout historical --store-root caches/ohlcvs --exchange binance \
  --symbol BTCUSDT --timeframe 1m --start-ms 1704067200000 --end-ms 1704153600000
```

Choose the source root, layout, symbol and aligned half-open time range `[start-ms, end-ms)`.
Inspect the reported row count, then add `--execute` to import. `daily_cache` is the other
source layout. Historical imports resolve compact symbols such as `BTCUSDT` to the base-coin
directory and recognize established exchange directory aliases, including `ohlcvs_binanceusdm`
and `ohlcvs_futures`. Historical GateIO shards are rejected because their volume units are
ambiguous; daily-cache shards with explicit base-volume fields remain supported.

Existing valid current-store rows win; repeated import adds no duplicates. The importer validates
source rows and overlapping destination chunks before writing any rows. Malformed source rows
and corrupt/conflicting current chunks fail explicitly. Writes recheck each destination chunk
under its lock; a later I/O failure or concurrent change can still leave earlier months imported.
Source shards are never renamed, deleted or rewritten. Dry inspection does not create or modify
the requested target store, including lock files or SQLite sidecars. Current-store integrity
checks remain part of startup independently of legacy conversion.

## Crash finder

`passivbot tool crash-finder` builds larger discovery candles from local v2 1m OHLCV data and
scans them for severe crash and pump windows. The discovery timeframe is parameterized with `--timeframe`
and defaults to `1h`; `4h` and `12h` are useful alternatives for slower market-wide moves. The
scanner groups valid source rows once, while retaining their order inside each candle so a low
before a later high is not misclassified as a crash.

Full scans verify cache chunk checksums and write raw event/cluster CSVs plus
`backtest.scenarios` suites. Use `--clusters-csv` only to regenerate suites cheaply when event
discovery does not need to be repeated; this fast path cannot find crashes in newly downloaded
candles.
When a sibling `scanned_ranges.csv` is present, suite generation drops coins whose cached data range
does not overlap the generated scenario date window. A targeted scenario is omitted if no coins
remain, rather than inheriting the suite's base coin universe.

```shell
passivbot tool crash-finder \
  --root caches/ohlcvs \
  --exchange binance \
  --exchange bybit \
  --source-timeframe 1m \
  --timeframe 1h \
  --direction both \
  --crash-log-return-threshold -0.10 \
  --pump-log-return-threshold 0.10 \
  --pre-days 14 \
  --post-days 60 \
  --scenario-force-normal adverse \
  --scenario-merge-overlaps \
  --write-filtered-suites \
  --output-dir crash_finder_results/$(date +%F)_crash_scenarios

passivbot tool crash-finder \
  --clusters-csv crash_finder_results/crash_clusters.csv \
  --pre-days 14 \
  --post-days 60 \
  --scenario-force-normal both \
  --scenario-merge-overlaps \
  --write-filtered-suites \
  --output-dir crash_finder_results/$(date +%F)_crash_scenarios
```

Useful suite controls:

- `--direction down|up|both` chooses high-to-later-low crashes, low-to-later-high pumps, or both.
  `--crash-log-return-threshold` is the negative crash threshold and
  `--pump-log-return-threshold` is the positive pump threshold, both expressed as natural-log
  returns (no percentage rescaling).
- `--scenario-kind market-wide` keeps broad market crashes only.
- `--scenario-kind coin-focused` keeps non-market-wide crashes, including isolated multi-coin
  clusters such as a DEXE/M event.
- `--scenario-kind single-coin` keeps strict one-coin crashes only.
- `--write-filtered-suites` writes all three filtered suites alongside the main suite.
- `--scenario-force-normal long|short|both` emits per-coin `live.modes.<side> = "normal"` overrides
  only for idiosyncratic non-market-wide crash coins. Market-wide scenario coins are not forced.
  If a merged scenario would contain more than two forced coins, the tool splits it into repeated
  scenario windows with at most two forced coins per scenario.
- `--scenario-force-normal adverse` forces long normal/short manual for idiosyncratic crashes and
  long manual/short normal for idiosyncratic pumps. For market-wide events it enables only the
  adverse portfolio side: long for crashes and short for pumps.
- `--scenario-merge-overlaps` merges scenarios whose generated date windows overlap, preserving
  the earliest start, latest end, union of coins, and worst-severity label.

See `docs/ai/runbooks/crash_discovery.md` for the complete discovery, download, generation, and
validation workflow.

## Fill Events Tooling

`passivbot tool fill-events-dash` launches a Dash UI for inspecting cached fill-event history,
PnL, symbol-level details, cache health, and CSV export. Browsing cached data works offline.
An explicit refresh uses authenticated read-only exchange endpoints, including account-mode
detection for Bitget. Stopping the dashboard cancels active refreshes and gives clients a bounded
window to close. The dashboard listens on `127.0.0.1` by default.
Use `--host` to change the bind address. The dashboard serves account data and has no built-in
authentication. For remote access, keep the loopback bind and use a tunnel or an authenticated proxy.

```shell
passivbot tool fill-events-dash --users bybit_01
```

`passivbot tool fill-events-doctor` audits cached fill-event anomalies and optionally repairs them.

```shell
passivbot tool fill-events-doctor --exchange bybit --user bybit_01
passivbot tool fill-events-doctor --exchange bybit --user bybit_01 --repair
```

- `passivbot tool runtime-attribution` – Attribute local fills to recorded ingestion and candidate runtime windows offline without exchange access; see [runtime attribution](ai/features/runtime_attribution.md).

## Monitor Tooling

Monitor commands are documented in detail in [monitor.md](monitor.md). The CLI surface is:

- `passivbot tool monitor-relay`
- `passivbot tool monitor-web`
- `passivbot tool monitor-tui`
- `passivbot tool monitor-dev`
- `passivbot tool live-config-preflight` emits a read-only offline JSON report for one live
  config, summarizing identity hints, HSL settings, universe counts, forager slots/staleness,
  cache-related live settings, cache root hints, and config-only cache readiness attention
  signals without contacting exchanges or scanning local artifacts. Add
  `--compare BASELINE_CONFIG.json` to include a bounded, read-only diff of risk-relevant
  HSL, universe, forager, identity, cache-setting, and derived cache-readiness changes
  between two local configs.
- `passivbot tool hsl-startup-preview` emits a read-only offline JSON preview for one live
  config plus optional local monitor events. It reports configured HSL settings and latest
  scoped HSL observations when present, with expired or degraded captures explicitly
  labeled stale/unavailable. Current drawdown, cooldown and startup panic-order prediction
  remain unavailable: a saved observation does not prove current exchange state.
- Use the current [optimizer benchmark suite](optimizer_benchmark.md) and
  [GPU parity tools](gpu_parity.md) for v9 measurements. The standalone v8 HSL
  probes and legacy `hsl-replay-benchmark` tool are retired; historical probe
  sources are linked in [HSL validation](hsl_testing.md#performance).
- `passivbot tool live-event-query` validates and queries local structured monitor event
  segments. It is read-only and does not contact exchanges. Use `--event-type`,
  `--level`, `--cycle-id`, ID filters, `--symbol`, `--pside`, `--tag`,
  `--debug-profile`, `--data-eq`, and time-window filters to reconstruct
  incident slices. Use `--exchange EXCHANGE` and
  `--user USER` to focus one monitor account and prune unrelated monitor paths before
  scanning; `--bot-id` remains available for event-envelope bot IDs. Directory scans
  read `current.ndjson` by default; add `--include-rotated` for complete history
  queries after monitor event rotation. For repeated recent-window queries over
  large current monitor segments, `--event-tail-lines N` bounds parsing to the last N rows
  from each event file; the default `0` keeps full event validation.
- `passivbot tool live-smoke-report` summarizes local live monitor events and text logs for
  operator smoke-test evidence. Use `--summary` for bounded event groups and log matches, or
  `--brief` for top-level counters suitable for repeated VPS smoke loops. Use
  `--section SECTION` one or more times to emit selected top-level smoke-report
  sections plus common smoke metadata after the full/summary/brief projection is
  selected, for example `--brief --section fill_refresh` or
  `--section repository` for checkout metadata only.
  Full, summary, and brief output include text-log scan bounds and bounded
  text-log window counters so time-windowed smoke evidence shows the configured
  file/tail/match limits plus how many log lines were considered, skipped
  before/after the window, or dropped by the unparseable-line policy.
  For repeated recent-window smoke checks over large current monitor segments,
  `--event-tail-lines N` bounds monitor event parsing to the last N rows from
  each event file; the default `0` keeps full monitor-event validation. Brief
  output includes the structured event-window `enabled` flag plus the bounded
  event-window counters.
  Startup timing summaries include report-only budget projections from prior local p95
  phase baselines when enough monitor evidence exists, and the summary/brief projections
  surface bounded startup timing counters for repeated smoke loops.
  Existing structured fill-refresh summaries are summarized as
  `fill_refresh_health` in full/summary output and `fill_refresh` in brief output,
  including status/error counts and whether a bot had failed refreshes that later
  recovered inside the report window.
  Existing structured EMA readiness degradation events are summarized as
  `ema_readiness_health` in full/summary output and `ema_readiness` in brief output,
  including latest candidate/unavailable counts and bounded reason/error group evidence.
  Existing staged execution readiness degradations are summarized as
  `staged_readiness_health` in full/summary output and `staged_readiness` in brief output,
  including latest missing/invalid surface counts and bounded completed-candle mismatch evidence.
  Existing structured execution/order-wave events are summarized as
  `execution_health` in full/summary output and `execution` in brief output,
  including create/cancel/confirmation outcome counters and bounded write/confirmation groups.
  Existing structured cache events are summarized as `cache_health` in
  full/summary output and `cache` in brief output, including warm-cache reuse,
  cold-path, cache load, and cache flush counters without exposing raw cache
  paths or payloads.
  Existing structured shutdown events are also summarized as `shutdown_events`,
  so recent Ctrl+C/restart behavior can be inspected from the same smoke output.
  With `--supervisor-config`, the read-only process section compares configured
  `passivbot live` commands to the local process table and reports matched, missing,
  duplicate-command, and extra/orphan-like live processes. This does not prove tmux pane
  ownership; the fields are command-match diagnostics intended to make stale process leftovers
  obvious before any restart orchestration. Full, summary, and brief process output also
  includes bounded current state counts, uninterruptible-sleep count, and CPU, memory, and RSS
  totals/maxima/reporting counts from the same local process scan. These fields are observational;
  missing platform fields remain null and do not change the smoke verdict. Shutdown orchestration
  should follow an explicit
  escalation ladder as policy only: graceful Ctrl+C/request stop, bounded wait, a second
  graceful signal when warranted, SIGTERM, then SIGKILL. The smoke report never sends those
  signals.
- `passivbot tool live-process-report` runs the same bounded process-table and
  optional supervisor-config checks without entering the smoke report's monitor-event or
  text-log paths. It does not access credential stores, contact a network or exchange, control
  processes, or write files. Use `--samples N --interval-s SECONDS` for bounded persistence and
  recovery evidence; the existing maxima are enforced. The JSON `safety` object declares this
  capability boundary, and the command exits nonzero when the process/config verdict has hard
  failures. Use `--brief` for aggregate-only process/config/resource/state/sampling counters
  without command, account, path, PID, or per-process rows.
- `passivbot tool live-incident-bundle` writes a local `.tar.gz` evidence
  bundle with monitor event reports, problem-event reports, smoke evidence,
  redacted log excerpts, monitor snapshots, runtime metadata, and optional
  bounded event segments. The returned report and manifest include a compact
  smoke execution summary with only aggregate create/cancel/confirmation
  counters. When invoked from outside the repository with an absolute monitor
  path, the manifest infers git metadata from the monitor tree when possible.
  Manifest git status is limited to tracked changes so local untracked configs
  and monitor artifacts do not dominate the bundle metadata. It is read-only
  and does not contact exchanges. Use
  `--performance-report` to embed a bounded `performance_report.json` artifact
  plus compact manifest summary using the bundle's time, bot/exchange/user,
  debug-profile, rotated-file, tail-line, and per-bot file bounds. Use
  `--performance-section SECTION` with `--performance-report` to keep only
  selected top-level performance sections plus common performance metadata in
  the embedded artifact and compact manifest summary. When
  `--restart-smoke-plan` is also used, the same performance section filters are
  passed into the embedded restart plan's planned failure bundle command. Use
  `--smoke-section SECTION` one or more times to keep only selected top-level
  sections from the embedded full `smoke_report.json` plus common smoke
  metadata, for example `--smoke-section fill_refresh_health`. Use
  `--restart-smoke-plan` with `--supervisor-config` to include a
  `restart_smoke_plan.json` dry-run artifact in the bundle; the embedded plan
  is generated by `live-restart-smoke-plan`, remains non-executing, and carries
  planned smoke/config-preflight commands for follow-up review. The returned
  report and manifest include the embedded restart plan's selected smoke and
  performance sections plus the planned smoke and follow-up bundle command
  summaries, process-signal safety, and execution-policy summaries as compact
  provenance. They also include the restart plan's compact warning and issue
  summaries, so malformed or partial restart plans are visible without
  extracting `restart_smoke_plan.json`, plus the compact timeout-escalation
  ladder summary. Its planned smoke command uses the restart planner's bounded
  scan defaults rather than the incident bundle's event/log scan settings.
- `passivbot tool live-restart-smoke-plan` emits a read-only dry-run restart
  plan from a tmuxp-style supervisor config. The planned smoke command defaults
  to a brief compact smoke command with `--event-tail-lines 2000` and
  `--max-event-files-per-bot 2`, plus `--max-log-files 8`,
  `--log-tail-lines 1200`, and `--max-log-matches 20`, for repeated operator
  loops; use `--event-tail-lines 0`, `--max-event-files-per-bot 0`,
  `--max-log-files 0`, `--log-tail-lines 0`, or `--max-log-matches 0` in the
  planner to omit those explicit bounds from the generated smoke command. Use
  `--summary-smoke-report` for bounded groups or `--full-smoke-report` for the
  full smoke report. Use `--smoke-section SECTION` one or more times to add
  focused `live-smoke-report --section` values to the planned smoke command and
  matching `live-incident-bundle --smoke-section` values to the planned failure
  evidence bundle. Use `--log-window-unparsed-policy drop` to make both planned
  commands drop unparseable text-log lines without in-window timestamp context;
  the default planned policy is `keep`.
  The planner does not execute the restart, send signals,
  invoke tmux, run SSH, pull git, start bots, contact exchanges, or load
  credentials. The plan also includes a bounded `live-incident-bundle` command
  for failure evidence, reusing the same event/log scan limits and disabling
  event-segment copying by default. The planned failure bundle includes
  `--performance-report` and `--restart-smoke-plan`, so the archive carries
  bounded performance timing/readiness evidence plus the non-executing restart
  plan that produced it. Use `--performance-section SECTION` one or more times
  to add matching `live-incident-bundle --performance-section` values to the
  planned failure bundle command; use `--incident-bundle-output PATH` to choose
  the planned bundle path. The default planned bundle path is a
  timestamped `/tmp/passivbot_incident_bundle_restart_smoke_<utc>.tar.gz`
  path to avoid overwriting prior evidence. The pre-restart readiness phase also
  includes one deduplicated `live-config-preflight` command for each configured
  live config path found in the supervisor config, plus a skip count for any
  configured live command whose config path could not be derived. Use
  `--target-session-name SESSION` to append the exact local-only
  `live-restart-target-report` gate to that phase. The planner defaults to
  three samples five seconds apart; use `--target-samples N` (2-5) and
  `--target-interval-s SECONDS` (greater than 0, at most 30) to change the
  bounded stability window.
  The command is only emitted, never run. Omitting the exact session keeps the
  plan valid and explicitly marks the stable target gate unconfigured. Use
  `--summary` when you only need the bot count, phase names, preflight commands,
  target-preflight verdict requirement, smoke command, and incident-bundle
  command without every per-bot phase detail.
- `passivbot tool live-restart-target-report SUPERVISOR_CONFIG --session-name
  SESSION` performs the local-only exact-target preflight required before any
  future restart executor may signal a pane. It joins expected supervisor
  window names with canonical tmux pane IDs and read-only pane metadata plus the
  existing process/config verdict, proves ownership by requiring the matched bot
  process PID or PPID to equal the pane PID, and fails on missing, duplicate, or
  unconfigured panes and mismatched ownership in the exact confirmed session.
  Other sessions such as `misc` are ignored. The report is bounded and never
  signals, starts, or controls processes, contacts a network or exchange,
  accesses credential stores, or writes files. Use `--samples N` with
  `--interval-s SECONDS` to require the same pane ID, pane PID, matched bot PID,
  and ownership proof across a bounded pre-action window; any hard-red sample
  or identity change makes the report fail.
  The sampled identity also includes an opaque SHA-256 fingerprint of the
  complete parsed supervisor window/command/config contract, computed from
  private canonical commands before public report redaction or truncation. The
  report never emits the command content, and fails closed when the contract is
  unavailable, malformed, or changes during the pre-action sample window.
  Each resolved target also classifies whether the matched bot is a child of
  the pane PID and therefore has a candidate relaunch path through that exact
  pane after the bot exits. The report exposes the bounded relaunch method,
  supervisor-config command source, and mandatory post-stop pane recheck, but
  never emits the configured command or assumes the pane is ready before that
  recheck. Direct pane-process targets remain valid ownership matches but are
  explicitly relaunch-unready. The executor requires
  `relaunch_ready_targets == resolved_targets` in addition to the hard-green
  stable sampling verdict.
- `passivbot tool live-restart-executor SUPERVISOR_CONFIG --session-name
  SESSION --expected-repository-head COMMIT
  --expected-rust-source-fingerprint SHA256
  --expected-supervisor-fingerprint SHA256 --execute` gracefully
  restarts only the exact local tmux targets proven by the same bounded target
  contract. Before target sampling it requires the exact caller-confirmed
  40-character Git commit, zero tracked changes while preserving untracked
  artifacts, the expected fingerprint recorded by the repository-owned Rust
  build verification, and a loaded Rust extension whose source stamp exactly
  matches that fingerprint and the checked-out Rust build inputs. Those inputs include
  the tracked `passivbot-rust/Cargo.lock`, which Rust builds use with `--locked`.
  Each runtime check rehashes the inputs after extension verification to detect changes
  made during the check. It repeats that
  runtime contract immediately before the first signal and before relaunch. It
  also requires the caller-confirmed
  full-command fingerprint, takes an immediate action snapshot, and sends one
  Ctrl-C round to exact pane IDs. After a bounded exact-PID exit wait, it scans
  for unexpected or duplicate live processes, verifies the complete session
  pane set, parent PIDs, window identities, and shell-ready exited panes, then
  immediately re-reads the runtime contract, private supervisor snapshot, and
  process set before typing commands only into eligible panes. Final startup
  and multi-sample target verification must retain the same fingerprint.
  The executor does not SSH, pull code, contact exchanges directly, write files
  directly, use broad process-pattern signals, or apply SIGTERM/SIGKILL. A
  timeout or changed runtime/process/pane contract is reported as manual
  recovery; targets that did exit may be relaunched only when every post-stop
  check is still exact. The relaunched live bots resume their configured
  exchange access and normal runtime file writes. Run the read-only target
  report first, retain the Rust fingerprint from build verification, and pass
  both exact fingerprints; command content is never emitted.
- `passivbot tool live-repository-prepare --expected-current-head COMMIT
  --expected-target-head COMMIT --expected-rust-source-fingerprint SHA256
  --execute` prepares the local canonical `master` checkout before target sampling or
  restart execution. It requires a tracked-clean `master` with no merge,
  rebase, cherry-pick, revert, or bisect in progress; requires `origin` to be
  the pinned public canonical HTTPS repository; fetches only `origin/master`;
  requires the fetched commit to equal the caller-confirmed
  target and descend from the caller-confirmed current head; and moves the
  checkout only with a hook-disabled `git merge --ff-only`. It preserves
  untracked files and
  emits no remote URL, path, Git stderr, build output, or command content.
  After the fast-forward it starts a fresh bounded Python child that rejects an
  unexpected Rust source fingerprint before compiling, rebuilds only when the
  repository helper reports the extension stale, and verifies the loaded
  extension stamp plus a final source rehash. A build timeout targets only that
  child process group. The tool does not SSH, access credentials or exchanges,
  signal/start live bots, use force checkout/reset, or perform rollback. If
  Rust preparation fails after a valid fast-forward, the report leaves the
  checkout at the reviewed target but marks it not restart-ready; rerun after
  correcting the build contract before invoking `live-restart-executor`.
- `passivbot tool live-restart-smoke-evidence TARGET_REPORT_JSON
  SMOKE_REPORT_JSON --expected-repository-head COMMIT
  --expected-supervisor-fingerprint SHA256 --expected-targets N` evaluates two
  already-generated full JSON reports against one bounded post-restart evidence
  contract. It requires stable multi-sample exact targets, the caller-confirmed
  private supervisor fingerprint, a clean exact repository head, bounded
  monitor and text-log windows with no hard evidence, complete shutdown event
  counts, and distinct startup timing coverage for the expected targets. The
  event and text-log bounds are compared as exact validated epoch-millisecond
  values and projected without count clamping. Both retained hard log matches
  and contextless hard-looking matches suppressed by the opt-in drop policy
  must be well-formed zeroes.
  result is bounded and sanitized: it does not copy paths, commands, bot names,
  symbols, log samples, or arbitrary input payloads. The command only reads the
  two named local files; it does not run report producers, SSH, signal or start
  processes, contact a network or exchange, load credentials, or write files.
  Use `--compact` for single-line JSON. Exit status is zero only when every hard
  gate passes; non-hard attention evidence remains visible without making the
  verdict red.
- `passivbot tool live-restart-smoke-collect SUPERVISOR_CONFIG MONITOR_ROOT
  --session-name SESSION --expected-repository-head COMMIT
  --expected-supervisor-fingerprint SHA256 --expected-targets N --since-ms MS
  --until-ms MS` directly composes the existing exact target sampler, full
  bounded-window smoke report, and sanitized evidence evaluator in memory. The
  caller-confirmed head, private fingerprint, target count, and exact window are
  never derived from the reports being checked. Managed rotated event filenames
  provide interval boundaries so the
  collector reads only overlapping segments plus explicit coverage evidence;
  malformed names, missing predecessor coverage, more than eight selected
  segments per bot, more than 128 selected segments total, or more than 128 MiB
  of selected event data fail closed before event content scanning. Its output
  includes only aggregate selection completeness/count/scan-byte evidence and
  code-owned issue counts, never segment paths. Process
  inspection is owned by the target report rather than
  duplicated in smoke collection, and contextless log rows use the existing
  drop policy whose dropped hard-looking count must remain zero. The command
  emits no raw target or smoke report and writes no intermediate file. It may
  run bounded local `tmux`, `ps`, and `git` inventory reads; it does not SSH,
  pull/build, contact a network or exchange, access credentials, signal/start
  processes, or perform force escalation. Use `--compact` for single-line JSON.
- `passivbot tool live-restart-smoke-run SUPERVISOR_CONFIG MONITOR_ROOT
  --session-name SESSION --expected-repository-head COMMIT
  --expected-rust-source-fingerprint SHA256
  --expected-supervisor-fingerprint SHA256 --expected-targets N --execute`
  composes the existing exact-pane restart executor and bounded in-memory smoke
  collector into one local operation. Before any signal it independently
  requires a complete stable target sample with the exact caller-confirmed
  target count and private supervisor-command fingerprint; the executor then
  rechecks the clean repository head, Rust source and loaded-extension stamp,
  supervisor contract, and exact pane/process identities at its own action
  boundaries. A green restart must account for every expected target as stop
  requested, exited, relaunch requested, relaunch succeeded, and stably
  verified. The orchestrator then waits one bounded observation interval
  (`--smoke-wait-s`, default 600 seconds, maximum 1,800) and evaluates the exact
  restart-through-observation epoch-millisecond window. It performs no polling
  retry loop and no automatic force escalation. A pre-action failure leaves
  targets untouched; a post-action executor failure reports manual recovery;
  and a red or unavailable smoke report leaves relaunched bots running while
  returning `restart_completed_smoke_failed`. Output includes only aggregate
  restart counts and the existing sanitized collector projection, never target
  names, pane IDs, process IDs, commands, paths, fingerprints, or raw reports.
  The tool does not SSH, pull/build, access credentials or exchanges directly,
  use broad process-pattern signals, or write report files. The configured live
  bots resume their normal exchange access and runtime file writes after
  relaunch.
- `passivbot tool live-performance-report` summarizes local live monitor event timings for
  operator performance analysis. It is read-only and does not contact exchanges. Use
  `--recent-minutes` for a time window, `--summary` for a bounded operator projection, and
  `--bot EXCHANGE/USER`, `--exchange EXCHANGE`, or `--user USER` to focus one account or
  exchange. Use `--section SECTION` one or more times to emit selected top-level report
  sections plus common metadata, for example `--summary --section fill_refresh`; use
  `--section all` for the default full output. The report includes
  decision-boundary lag groups showing how far after the
  whole-minute boundary cycles reached start, Rust planning, action planning, writes,
  confirmations, and completion. It also includes an input-staleness section derived from
  existing packet, snapshot, EMA, and Rust-call events, covering account packet age at
  snapshot build plus snapshot/EMA age at the Rust call boundary when those events are present.
  For `snapshot_to_rust`, the report uses exact event-envelope `cycle_id` matches when
  available; for legacy/current `snapshot.built` events that only carry a planning snapshot
  epoch in `data.cycle_id`, it uses the latest preceding snapshot in the same bot/restart scope
  and exposes exact-vs-latest match counters.
  Newer `snapshot.built` events also expose bounded surface-age and market-snapshot age
  summaries, allowing the report to break down stale planning inputs without exposing market
  prices.
  The startup-readiness section summarizes latest per-bot startup phase timings and HSL
  replay state from existing lifecycle/replay events. The `slowest_blockers` section ranks
  non-diagnostic timing and staleness groups by observed duration so the largest trading-impact
  delays are visible without scanning every timing group. Base timing groups and their
  `operation_durations`/`slowest_blockers` projections include one bounded `latest_ids` mapping
  of report-safe canonical event-envelope IDs when available (excluding per-action IDs),
  allowing direct correlation with `live-event-query` without exposing free-form payloads.
  The mapping uses the same legacy snapshot-ID normalization as `live-event-query` and
  selects the latest sample by stable event position (`ts`, `seq`, path, and line).
  The `operation_durations` section
  collates startup, cycle, state-refresh, remote-call, risk activity, cache, decision-boundary,
  input-staleness, fill-refresh, execution, and shutdown timing groups into one bounded table with operation
  category, trading-impact, blocking-scope, and timing-kind counters. The `resource_pressure` section
  summarizes whitelisted process and event-pipeline health fields from existing
  `health.summary` events, including RSS, memory percent, file descriptors, load average,
  event queue depth, dropped-event counters, and sink-error counters with count, latest,
  min, mean, median, p95, and max values without exposing raw account or financial
  payloads. The `shutdown_latency` section summarizes existing
  lifecycle shutdown events, including per-stage cumulative elapsed time and final shutdown
  duration, without copying shutdown error text. The `execution_timing` section derives
  aggregate exchange-action latency groups from existing order-wave, order create/cancel,
  and confirmation events with missing/unpaired counters, without exposing raw order payloads.
  Event-pipeline health also attributes due monitor-retention work to fixed inventory,
  age-unlink, and byte-cap-unlink totals/maxima with visited, candidate, and successful
  deletion counts. These fields are diagnostic only and do not change retention policy or
  report verdicts.
  The `cache_warmup` section derives bounded warm-cache reuse, cold-path,
  candle cache load, and candle cache flush summaries from existing cache events without
  exposing raw cache paths or payloads. The `fill_refresh` section derives bounded
  fill-cache refresh status, coverage, retry, count, and elapsed summaries from existing
  `fills.refresh_summary` events without exposing raw error text, debug payloads, fill ids,
  order ids, account values, or coverage payloads. The `forager_ema_readiness` section derives bounded
  forager selection, forager feature-unavailable, EMA unavailable, and EMA fallback summaries
  from existing events without exposing raw EMA error text, top-score payloads, account values,
  or cache paths.

## Exchange Helpers

`passivbot tool fetch-balance` is a lightweight credential smoke test that loads one user from
`api-keys.json`, constructs the corresponding perpetual-futures client, and prints the raw
balance payload.

```shell
passivbot tool fetch-balance --user bybit_01
```

Developer ticker probes remain directly callable. They inspect CCXT ticker support and latency without placing orders:

- `passivbot tool ticker-probe` checks ticker capability behavior for one exchange/user context.
- `passivbot tool ticker-endpoint-probe` compares CCXT ticker endpoint latency across configured
  users. When authenticated probes are enabled, its JSON includes an `account_critical_health`
  summary for the read-only balance, positions, and open-orders endpoints required before live
  exchange actions. Use `--account-only` for the lower-impact balance/positions/open-orders probe,
  which still loads markets to resolve an open-orders fallback symbol, or `--skip-my-trades` to
  omit the fill-history endpoint. When the first-symbol `fetch_my_trades` probe is enabled,
  `fill_history_health` summarizes that sample's success, latency, trade count, newest timestamp,
  page count, terminal pagination reason, and shape without emitting raw trade/order ids. The default
  `--fill-history-pages=1` keeps the low-impact single-call behavior; raising it performs a bounded,
  explicit pagination sample for coverage diagnostics. `rate_limit_health` estimates request pressure
  from the calls the probe already made,
  including public/private/concurrent call counts and CCXT `rateLimit` metadata; it is a planning
  estimate, not proof of exchange-side rate-limit consumption. `endpoint_latency_health` groups
  already-recorded endpoint attempts by endpoint, including open-orders fallback attempts and
  fill-history pages, with success/failure counts and latency summaries. `exchange_surface_health`
  adds exchange/user-level notes from those same outcomes, such as open-orders symbol fallback,
  unsupported time sync, fill-history terminal pagination reason, and OHLCV tail shape, without
  making additional exchange calls. The probe also includes
  `time_sync_health` from read-only `fetch_time` clock-skew checks when the exchange supports it;
  use `--skip-time-sync` to omit that call. When OHLCV probing is enabled,
  `candle_freshness_health` summarizes the existing 1m candle tail results without making
  additional exchange calls. Keep authenticated runs low-rate when a live bot is using the same
  account.

## Hyperliquid live probes

Invoke these developer probes directly for Hyperliquid balance and account-state diagnostics,
including HIP-3 stock perpetuals.

- `passivbot tool hyperliquid-balance-probe` is read-only. It fetches one wallet balance and prints
  a normalized summary.
- `passivbot tool hyperliquid-abstraction-probe` is read-only. It inspects Hyperliquid account
  abstraction mode and related metadata for one configured user.
- `passivbot tool hyperliquid-order-margin-probe` is mutating. It places one tiny post-only order,
  snapshots balance changes, then cancels it.
- `passivbot tool hyperliquid-position-probe` is mutating. It can open/flatten a tiny position and
  optionally place resting entry or reduce-only close orders to inspect live state transitions.

The mutating probes require `--yes` and are intended for test wallets or deliberately tiny live
positions only.

```shell
passivbot tool hyperliquid-balance-probe --user hyperliquid_01
passivbot tool hyperliquid-order-margin-probe --user hyperliquid_01 --symbol BTC/USDC:USDC --yes
passivbot tool hyperliquid-position-probe --user hyperliquid_01 --symbol XYZ-SP500/USDC:USDC --yes
passivbot tool hyperliquid-position-probe --user hyperliquid_01 --symbol XYZ-SP500/USDC:USDC --flatten-only --yes
```

Recommended usage:

- Start with `hyperliquid-balance-probe` to confirm the wallet and baseline balance fields.
- Use `hyperliquid-order-margin-probe` to inspect how a single resting order changes
  `accountValue`, `withdrawable`, and related fields.
- Use `hyperliquid-position-probe` only when you need to inspect live position-margin behavior,
  startup-state handling, or combined position-plus-order effects.

## Repro and diagnostics helpers

### Compare two saved backtests

Use completed runs over the same data and dates to inspect the effect of a migration or policy
change. The tool compares recorded dataset identity, fills and strategy equity at common sample
times. It computes metric deltas only when both runs use the current metric definitions.

```sh
passivbot tool compare-backtests path/to/baseline-run path/to/candidate-run \
  --output comparison.json
```

The tool reads local artifacts. Use `--json` to print the report instead of the text summary.
Check data identity and the number of common equity samples before interpreting any deltas.

### Inspect local log exposure

```sh
passivbot tool log-secret-inventory logs --summary
```

The read-only inventory reports classes and counts of secret-like content without emitting
the matched values. `--summary` also omits per-file paths and hashes.

### Replay and memory diagnostics

`src/repro_harness.py` replays a stored config or Pareto JSON through both the optimizer-evaluation path and the backtest path in one process, then compares the resulting metrics and Rust binary provenance.

```shell
PYTHONPATH=src python3 src/repro_harness.py optimize_results/.../pareto/<hash>.json --json
```

`src/tools/capture_optimize_memory.py` runs on Linux with procps `ps` and `free`.
It samples process-tree RSS, `/dev/shm`, and host memory state while an optimizer run is active.

```shell
PYTHONPATH=src python3 src/tools/capture_optimize_memory.py --wait --output tmp/optimize_memory.json
```

### Benchmarks and GPU parity

- `passivbot tool gpu-parity` – Compare offline Rust CPU and GPU backtest metrics on reproducible fixtures or prepared datasets; see [GPU/CPU parity checks](gpu_parity.md).
- `passivbot tool gpu-cohort-benchmark` – Measure offline CPU/GPU cohorts and native CUDA service latency; see [GPU cohort benchmark](gpu_cohort_benchmark.md).
- `passivbot tool gpu-service-benchmark` – Measure offline native CUDA suite resource usage and tuning evidence; see [native CUDA service benchmark](gpu_service_benchmark.md).
- `passivbot tool optimizer-benchmark` – Freeze offline candidate populations and compare optimizer implementations; see [optimizer benchmark suite](optimizer_benchmark.md).

## VPS sync helpers

`sync_tar.py` and `vpssync.sh` provide a simple tar-over-ssh/scp workflow for moving configs, logs, backtests, or optimize results between this repo and a VPS tree.

```shell
python3 sync_tar.py push optimize_results/2026-... vps3 /root/passivbot/optimize_results --remote-extract
sh vpssync.sh pull vps3 "logs/20260318*"
```

The archive helper also supports symmetric `pull` and local `extract` modes, including wildcard remote matches.

## Market-cap based approved coins

`src/tools/generate_mcap_list.py` emits a JSON list of coins filtered by market cap and optionally
by exchange availability. The companion `_full.json` file contains market metadata. A failed
required fetch exits nonzero and preserves the existing files.

```shell
passivbot tool generate-mcap-list -n 80 -m 200 -e binance,bybit -o configs/approved_coins_top80.json
```

## V9 configuration migration

`passivbot tool migrate-config-v9` performs explicit offline migration to canonical
`v9.0.0` without exchange access or deployment. It supports two inputs:

- **Supported versioned v8 configs (`v8.0.0` through `v8.6.0`)** – Converts strategy,
  risk, HSL, universe, optimizer, and metric settings. Strict mode requires explicit
  choices such as `--lookback-ema-span-minutes` (an EMA span is not equivalent to a
  finite rolling window) and acknowledgments for changed semantics. Opt-in
  `--best-effort` infers metric replacements and inactive-gate memory spans. Active
  realized-loss gates still require an explicit span and acknowledgment; removing a
  permanent-stop policy still requires `--acknowledge-permanent-stop-removal`.
- **Pre-additive `v9.0.0` configs** – Converts legacy multiplicative volatility/exposure
  coefficients and bases to additive slopes without requiring
  `--lookback-ema-span-minutes`.

```sh
# Strict v8 migration preview and write
passivbot tool migrate-config-v9 input.v8.json \
  --lookback-ema-span-minutes 43200.0 --dry-run --diff
passivbot tool migrate-config-v9 input.v8.json output.v9.json \
  --lookback-ema-span-minutes 43200.0

# Opt-in best-effort v8 migration preview
passivbot tool migrate-config-v9 input.v8.json output.v9.json \
  --best-effort --dry-run --diff --report migration-report.json

# Pre-additive v9 conversion (no --lookback-ema-span-minutes required)
passivbot tool migrate-config-v9 pre_additive.v9.json output.v9.json
```

The example span is a policy choice requiring retuning. Distinct scenario/window overrides
need explicit choices, and removed permanent-stop policies require acknowledgment.
The retired `migrate-hsl` command cannot choose v9 policy.

The tool works on live-only installations and validates effective base, referenced-file,
scenario and optimizer policies without loading GPU runtimes. Referenced coin policies
are materialized inline with file-then-inline precedence. Optional `--disabled-sides` and
`--bot-layout` flags refactor directional layout. Separate outputs are protected
from overwrite. `--in-place` creates a backup before atomic replacement and preserves
ownership and permissions; failed validation leaves the input unchanged. Retain private
configs and reports privately. See the [v8 to v9 migration guide](v8_to_v9_migration.md)
for supported schemas, `--best-effort` rules, [pre-additive v9 conversions](v8_to_v9_migration.md#pre-additive-v9-configurations),
backup/rollback behavior, and fresh optimizer evaluation requirements.
