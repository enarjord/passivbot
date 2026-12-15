"""Export an offline Pareto explorer with metric selection and interactive limits."""

from __future__ import annotations

import argparse
import sys
import json
from pathlib import Path
from typing import Sequence
import webbrowser

# Keep sibling tool entrypoints from shadowing application modules.
if __package__ in (None, "", "src.tools"):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config.metrics import (
    CORE_METRIC_CATALOG,
    CORE_METRIC_DEFINITION_VERSION,
    reject_retired_metric,
    split_metric_stat_suffix,
)
from config.scoring import ObjectiveSpec, objective_keys, parse_objective_key
from metrics_schema import (
    MetricAggregationError,
    encode_metric_values,
    copy_metric_value,
    require_metric_definition,
)
from pareto_explorer import (
    _resolve_candidate_metric_value,
    ParetoCandidate,
    add_selection_arguments,
    build_selection_record,
    default_pareto_goal,
    evaluate_selection,
    load_selection_candidates,
    project_candidates_to_scenario,
    objective_basis_context,
    scenario_objective_specs,
)
from tools.pareto_plot_correlations import build_parameter_columns
from tools.pareto_plot_page import PAGE, SCRIPT


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="passivbot tool pareto-plot",
        description=(
            "Show the Pareto CLI selection and explore saved metrics in an offline HTML viewer."
        ),
    )
    parser.add_argument(
        "path",
        nargs="?",
        help="Pareto directory, optimizer run directory, or candidate JSON (default: latest optimize_results/<run>/pareto with candidates)",
    )
    parser.add_argument(
        "metrics",
        nargs="*",
        metavar="METRIC",
        help="Optional initial X Y [Z] metrics; choose axes in the HTML",
    )
    parser.add_argument(
        "--list-metrics",
        action="store_true",
        help="List available metrics and ideal directions",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="HTML output (default: pareto_plots/<input-name>.html)",
    )
    parser.add_argument(
        "--open", action="store_true", help="Open the loopback viewer in the default browser"
    )
    launch = parser.add_mutually_exclusive_group()
    launch.add_argument(
        "--serve", action="store_true",
        help="Serve a loopback viewer with exact CLI ranking after plot limits and seed export",
    )
    launch.add_argument(
        "--offline", action="store_true",
        help="With --open, open the standalone HTML file instead of starting the loopback viewer",
    )
    parser.add_argument(
        "--force", action="store_true", help="Replace an existing HTML output file"
    )
    add_selection_arguments(parser, objective_short=False)
    return parser


def _plot_value(payload: dict, key: str) -> tuple[float | None, dict | None]:
    """Retain nonfinite fact statuses without inventing plot coordinates."""
    encoded = copy_metric_value(payload, key)
    return encoded[key], encoded.get("metric_status", {}).get(key)


def _objective_label(base: str, reducer: str | None, scenario: str | None) -> str:
    return f"{base} [{reducer}]" if reducer else f"{base} @{scenario}"


def build_dataset(
    candidates: Sequence[ParetoCandidate],
    specs: Sequence[ObjectiveSpec],
    active_specs: Sequence[ObjectiveSpec] = (),
) -> dict:
    """Export current raw facts with objective > aggregate > mean precedence.

    Objective columns use canonical objective keys; a metric scored from several bases has
    one qualified column per basis (``metric.reducer`` or ``metric@scenario``). Active
    selection objectives that are not saved objectives (for example an unscored
    ``metric@scenario``) get a column resolved from each candidate's saved facts.
    """
    if not candidates:
        raise ValueError("No Pareto candidates to plot.")
    spec_keys = objective_keys(specs)
    goals = {key: spec.goal for key, spec in zip(spec_keys, specs)}
    active_keys = objective_keys(active_specs) if active_specs else []
    for key, spec in zip(active_keys, active_specs):
        goals.setdefault(key, spec.goal)
    columns, statuses, metadata = {}, {}, {}
    for row, candidate in enumerate(candidates):
        require_metric_definition(
            candidate.entry.get("metrics") or candidate.entry.get("suite_metrics", {})
        )
        values = {}
        for flat_key in candidate.stats_flat:
            if flat_key == "metric_status":
                continue
            metric, stat = split_metric_stat_suffix(flat_key, flat_stat=True)
            reject_retired_metric(metric, path="plot statistic")
            if stat is None:
                raise ValueError(
                    f"Plot statistic {flat_key!r} requires an explicit outer reducer"
                )
            key = f"stats.{metric}.{stat}"
            values[key] = _plot_value(candidate.stats_flat, flat_key)
            metadata[key] = (
                metric,
                f"{metric} [{stat}]",
                (
                    None
                    if stat == "std"
                    else goals.get(metric, default_pareto_goal(metric))
                ),
                "Statistics",
            )
            if stat == "mean":
                values[metric] = values[key]
        for metric in candidate.aggregated_values:
            if metric == "metric_status":
                continue
            reject_retired_metric(metric, path="plot aggregate")
            values[metric] = _plot_value(candidate.aggregated_values, metric)
        # Explorer objective values are already decoded raw facts, including infinities.
        for key, value in candidate.objectives.items():
            base, reducer, scenario = parse_objective_key(key)
            reject_retired_metric(base, path="plot objective")
            values[key] = _plot_value(encode_metric_values({key: value}), key)
            if key != base and key not in metadata:
                metadata[key] = (
                    base,
                    _objective_label(base, reducer, scenario),
                    goals.get(key, default_pareto_goal(base)),
                    "Objectives",
                )
        for key in active_keys:
            if key in values:
                continue
            base, reducer, scenario = parse_objective_key(key)
            try:
                value = _resolve_candidate_metric_value(candidate, key)
            except MetricAggregationError:
                value = None  # An explicitly unavailable fact has no plot coordinate.
            values[key] = (
                (None, None)
                if value is None
                else _plot_value(encode_metric_values({key: value}), key)
            )
            if key != base and key not in metadata:
                metadata[key] = (
                    base,
                    _objective_label(base, reducer, scenario),
                    goals.get(key),
                    "Objectives",
                )
        for key, (value, status) in values.items():
            if key not in columns:
                columns[key], statuses[key] = [None] * len(candidates), [None] * len(
                    candidates
                )
            columns[key][row], statuses[key][row] = value, status
            if key not in metadata:
                metadata[key] = (
                    key,
                    key,
                    goals.get(key, default_pareto_goal(key)),
                    "Objectives" if key in goals else "Metrics",
                )
    leading = [key for key in dict.fromkeys([*spec_keys, *active_keys]) if key in columns]
    order = leading + sorted(set(columns) - set(leading))
    metrics = []
    for key in order:
        values = columns[key]
        finite = [value for value in values if value is not None]
        base, label, goal, group = metadata[key]
        metric = dict(
            key=key,
            label=label,
            goal=goal,
            group=group,
            unit=CORE_METRIC_CATALOG[base]["unit"],
            values=values,
            count=len(finite),
            min=min(finite) if finite else None,
            max=max(finite) if finite else None,
        )
        if any(status is not None for status in statuses[key]):
            metric["statuses"] = statuses[key]
        metrics.append(metric)
    return dict(
        definition_version=CORE_METRIC_DEFINITION_VERSION,
        names=[candidate.filename for candidate in candidates],
        metrics=metrics,
    )


def select_metrics(requested: Sequence[str], dataset: dict) -> list[str]:
    available = {
        metric["key"]: metric for metric in dataset["metrics"] if metric["count"]
    }
    names = [name.strip() for name in requested] if requested else list(available)[:2]
    if len(names) not in (2, 3):
        raise ValueError(
            "Choose two or three initial metrics, or omit metrics to select them in the HTML."
        )
    if len(set(names)) != len(names):
        raise ValueError("Choose distinct metrics for each axis.")
    unknown = [name for name in names if name not in available]
    if unknown:
        raise ValueError(
            f"Unknown or unavailable metric(s): {', '.join(unknown)}; use --list-metrics."
        )
    return names


def render_html(dataset: dict, selected: Sequence[str]) -> str:
    from plotly.offline import get_plotlyjs

    payload = json.dumps(
        {**dataset, "selected": list(selected)}, allow_nan=False, ensure_ascii=True
    )
    # Data is inert JSON, never executable markup, including hostile filenames/metric names.
    payload = (
        payload.replace("&", r"\u0026").replace("<", r"\u003c").replace(">", r"\u003e")
    )
    return (
        PAGE.replace("__PLOTLY_JS__", get_plotlyjs())
        .replace("__APP_SCRIPT__", SCRIPT)
        .replace("__DATA__", payload)
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not args.list_metrics and args.metrics and len(args.metrics) not in (2, 3):
        parser.error(
            "Choose two or three initial metrics, or omit metrics to select them in the HTML."
        )
    try:
        pareto_dir, candidates, scoring_specs = load_selection_candidates(args.path)
        if args.list_metrics:
            listed_specs = scoring_specs
            if args.scenario is not None:
                listed_specs = scenario_objective_specs(
                    scoring_specs,
                    args.scenario,
                    allow_conflicts=True,
                    **objective_basis_context(candidates),
                )
                candidates = project_candidates_to_scenario(
                    candidates, scoring_specs, args.scenario
                )
            for metric in build_dataset(candidates, listed_specs)["metrics"]:
                print(
                    f"{metric['key']} ({metric['goal'] or 'choose direction in HTML'}; {metric['count']}/{len(candidates)} values)"
                )
            return 0
        evaluation = evaluate_selection(candidates, scoring_specs, args)
        # A scenario projection may legitimately be empty; never fall back to the
        # unprojected multi-basis specs, whose qualified keys do not address a projection.
        dataset = build_dataset(
            evaluation.selection_candidates,
            evaluation.scoring_specs if evaluation.scenario is not None else scoring_specs,
            evaluation.active_specs,
        )
        dataset["parameters"] = build_parameter_columns(evaluation.selection_candidates)
        dataset["selection"] = build_selection_record(evaluation, args)
        selected = select_metrics(args.metrics, dataset)
        source = Path(args.path).expanduser().resolve() if args.path else pareto_dir
        if source.is_file():
            name = source.stem
        elif source.name == "pareto":
            name = source.parent.name
        else:
            name = source.name
        output = (
            (args.output or Path("pareto_plots") / f"{name}.html")
            .expanduser()
            .absolute()
        )
        if output.resolve().suffix.lower() not in (".html", ".htm"):
            raise ValueError("Output must have an .html or .htm extension.")
        if output.exists():
            if any(output.samefile(candidate.path) for candidate in candidates):
                raise ValueError("Output must not overwrite a Pareto candidate.")
            if args.qualification is not None and output.samefile(args.qualification.expanduser()):
                raise ValueError("Output must not overwrite qualification evidence.")
            if not args.force:
                raise FileExistsError(
                    f"Output already exists: {output}; choose another path or use --force."
                )
        page = render_html(dataset, selected)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w" if args.force else "x", encoding="utf-8") as stream:
            stream.write(page)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(
        f"Exported {len(candidates)} candidates and {len(dataset['metrics'])} metrics from {pareto_dir}"
    )
    print(f"HTML: {output}")
    if args.serve or (args.open and not args.offline):
        from tools.pareto_plot_session import PlotSelection, selection_server

        selection = PlotSelection(pareto_dir, candidates, scoring_specs, args, evaluation, dataset["metrics"], output)
        try:
            server, url = selection_server(
                selection, lambda session: render_html({**dataset, "session": session}, selected)
            )
        except OSError as exc:
            parser.error(str(exc))
        with server:
            print(f"Viewer: {url} (Ctrl+C to stop)", flush=True)
            if args.open and not webbrowser.open(url):
                print("Could not open a browser automatically. Open the viewer URL above.")
            try:
                server.serve_forever()
            except KeyboardInterrupt:
                pass
    elif args.open and not webbrowser.open(output.as_uri()):
        print("Could not open a browser automatically; open the HTML file manually.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
