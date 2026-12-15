import json
import math
import shlex
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from config.limits import normalize_limit_entries
from config.scoring import ObjectiveSpec
from metrics_schema import encode_metric_values
from pareto_explorer import evaluate_selection, load_candidates
from tools import pareto_plot
from tools.pareto_plot_session import PlotSelection
from passivbot_cli.main import main as cli_main


METRICS = [
    "cagr_fraction_strategy_equity",
    "pain_index_fraction_strategy_equity",
    "sortino_ratio_strategy_equity",
]
SPECS = [
    ObjectiveSpec(metric=name, goal=goal)
    for name, goal in zip(METRICS, ["max", "min", "max"])
]


def write_candidate(path, values=(0.02, 0.1, 2.0), *, layout="named"):
    objectives = dict(zip(METRICS, values))
    entry = {"optimize": {"scoring": [spec.to_config() for spec in SPECS]}}
    if layout == "named":
        entry["metrics"] = {
            "definition_version": 2,
            "objectives": encode_metric_values(objectives),
        }
    elif layout == "legacy":
        entry["metrics"] = {
            "objectives": {
                f"w_{i}": -value if spec.goal == "max" else value
                for i, (spec, value) in enumerate(zip(SPECS, values))
            }
        }
    elif layout == "suite":
        entry["suite_metrics"] = {
            "definition_version": 2,
            "metrics": {
                name: {
                    **encode_metric_values({"aggregated": value}),
                    "stats": encode_metric_values(
                        {
                            stat: value + 10
                            for stat in ("mean", "min", "max", "std", "median")
                        }
                    ),
                    "scenarios": encode_metric_values({"example": value + 20}),
                }
                for name, value in objectives.items()
            },
        }
    path.write_text(json.dumps(entry, allow_nan=False))


@pytest.fixture
def front(tmp_path):
    path = tmp_path / "run" / "pareto"
    path.mkdir(parents=True)
    # Includes dominated, coincident and constant-axis projections: keep every member.
    for name, values in [
        ("a", (0.02, 0.1, 2.0)),
        ("b", (0.01, 0.2, 2.0)),
        ("c", (0.02, 0.1, 2.0)),
    ]:
        write_candidate(path / f"{name}.json", values)
    (path / "selection.json").write_text('{"selected": ["a.json"]}')
    return path


def test_dataset_includes_objectives_and_preserves_members(front):
    _, candidates, specs = load_candidates(front)
    data = pareto_plot.build_dataset(candidates, specs)
    assert data["names"] == ["a.json", "b.json", "c.json"]
    metrics = {metric["key"]: metric for metric in data["metrics"]}
    assert metrics[METRICS[0]]["values"] == [0.02, 0.01, 0.02]
    assert metrics[METRICS[1]]["values"] == [0.1, 0.2, 0.1]
    assert metrics[METRICS[0]]["goal"] == "max"
    assert metrics[METRICS[1]]["goal"] == "min"
    assert pareto_plot.select_metrics([], data) == METRICS[:2]


@pytest.mark.parametrize("method", ["ideal", "knee", "utility", "lexicographic"])
def test_session_matches_cli_with_inclusive_slider_and_launch_limits(tmp_path, method, capsys):
    front = tmp_path / "front's results"
    front.mkdir()
    for name, values in [
        ("a", (0.05, 0.4, 1.0)),
        ("b", (0.04, 0.1, 1.4)),
        ("c", (0.02, 0.09, 3.0)),
        ("d", (0.01, 0.09, 4.0)),
    ]:
        write_candidate(front / f"{name}.json", values)
    _, candidates, specs = load_candidates(front)
    args = pareto_plot.build_parser().parse_args([
        str(front), "--method", method, "--limit", f"{METRICS[0]}>=0.02",
    ])
    initial = evaluate_selection(candidates, specs, args)
    data = pareto_plot.build_dataset(candidates, specs)
    session = PlotSelection(front, candidates, specs, args, initial, data["metrics"], tmp_path / "view.html")
    limits = session.limit_keys([{"key": METRICS[1], "mode": "ceiling", "value": 0.1}])
    result = session.result(limits, export=True)
    command = shlex.split(result["selection_command"])
    assert cli_main([*command[1:], "--json"]) == 0
    record = json.loads(capsys.readouterr().out)
    assert result["selected"] == record["selected"]["file"]
    assert result["objective_count"] == 3
    assert result["retained"] == [1, 2]
    directory = Path(result["seed_directory"])
    assert {path.name: path.read_bytes() for path in directory.iterdir()} == {
        name: (front / name).read_bytes() for name in ("b.json", "c.json")
    }
    optimizer = shlex.split(result["optimize_command"])
    assert optimizer[:3] == ["passivbot", "optimize", str(front / result["selected"])]
    assert optimizer[optimizer.index("--start") + 1] == str(directory)
    assert json.loads(optimizer[optimizer.index("--limits") + 1]) == record["applied_limits"]
    assert Path(shlex.split(result["backtest_command"])[2]).resolve() == front / result["selected"]
    with pytest.raises(ValueError, match="No Pareto candidates remained"):
        session.result(((METRICS[0], "floor", 100),), export=True)
    (front / "c.json").write_text("{}")
    with pytest.raises(ValueError, match="changed after loading"):
        session.result(limits, export=True)
    assert list(tmp_path.glob("view-seeds-*")) == [directory]
    assert not list(tmp_path.glob(".pareto-filtered-*"))


@pytest.mark.parametrize("method", ["ideal", "reference", "aspiration", "lexicographic"])
def test_scoring_subset_matches_cli_and_preserves_limit_membership(tmp_path, method, capsys):
    front = tmp_path / "front"
    front.mkdir()
    for name, values in [
        ("a", (0.05, 0.4, 1.0)),
        ("b", (0.04, 0.1, 1.4)),
        ("c", (0.02, 0.09, 3.0)),
    ]:
        write_candidate(front / f"{name}.json", values)
    cagr, pain, sortino = METRICS
    options = {
        "ideal": ["--weight", f"{sortino}=2"],
        "reference": [
            "--objectives", ",".join(METRICS), "--target", f"{sortino}=2",
            "--target", f"{cagr}=0.03", "--target", f"{pain}=0.15",
        ],
        "aspiration": [
            "--target", f"{cagr}=0.03", "--target", f"{pain}=0.15", "--target", f"{sortino}=2",
            "--scale", f"{cagr}=0.01", "--scale", f"{pain}=0.1", "--scale", f"{sortino}=1",
        ],
        "lexicographic": ["--priority", f"{sortino},{cagr},{pain}"],
    }
    _, candidates, specs = load_candidates(front)
    args = pareto_plot.build_parser().parse_args([str(front), "--method", method, *options[method]])
    initial = evaluate_selection(candidates, specs, args)
    data = pareto_plot.build_dataset(candidates, specs)
    session = PlotSelection(front, candidates, specs, args, initial, data["metrics"], tmp_path / "plot.html")
    limits = session.limit_keys([{"key": sortino, "mode": "floor", "value": 1.4}])
    chosen = session.objective_keys([pain, cagr])
    assert chosen == (cagr, pain)
    result = session.result(limits, objectives=chosen, export=True)
    assert result["objectives"] == [cagr, pain]
    assert result["retained"] == session.result(limits)["retained"] == [1, 2]
    assert {path.name for path in Path(result["seed_directory"]).iterdir()} == {"b.json", "c.json"}
    command = shlex.split(result["selection_command"])
    flag = "--priority" if method == "lexicographic" else "--objectives"
    assert command[command.index(flag) + 1] == f"{cagr},{pain}"
    assert cli_main([*command[1:], "--json"]) == 0
    record = json.loads(capsys.readouterr().out)
    assert result["selected"] == record["selected"]["file"]
    assert [item["metric"] for item in record["objectives"]] == [cagr, pain]
    for invalid in ([], [cagr, cagr], [cagr, "unknown"], [None], cagr):
        with pytest.raises(ValueError, match="distinct launch scoring objective"):
            session.objective_keys(invalid)


def test_session_uses_suite_reducer_and_scenario_for_commands(tmp_path, capsys):
    front = tmp_path / "front"
    front.mkdir()
    write_candidate(front / "a.json", (0.02, 0.1, 2), layout="suite")
    write_candidate(front / "b.json", (0.03, 0.12, 2), layout="suite")
    _, candidates, specs = load_candidates(front)
    for scenario in (None, "example"):
        explicit_suite_limit = {
            "metric": METRICS[1], "penalize_if": "greater_than", "value": 11,
            "reducer": "max", "scenario": None,
        }
        options = ["--scenario", scenario, "--limit", json.dumps(explicit_suite_limit)] if scenario else []
        args = pareto_plot.build_parser().parse_args([str(front), *options])
        initial = evaluate_selection(candidates, specs, args)
        data = pareto_plot.build_dataset(initial.selection_candidates, specs)
        session = PlotSelection(front, candidates, specs, args, initial, data["metrics"], tmp_path / "view.html")
        limit = {
            "key": f"stats.{METRICS[0]}.{'mean' if scenario else 'max'}",
            "mode": "floor",
            "value": 20.025 if scenario else 10.025,
        }
        result = session.result(session.limit_keys([limit]), export=True)
        assert result["retained"] == [1]
        assert result["selected"] == "b.json"
        assert cli_main([*shlex.split(result["selection_command"])[1:], "--json"]) == 0
        applied = json.loads(capsys.readouterr().out)["applied_limits"]
        optimizer = shlex.split(result["optimize_command"])
        optimizer_limits = json.loads(optimizer[optimizer.index("--limits") + 1])
        assert normalize_limit_entries(optimizer_limits) == optimizer_limits
        if scenario:
            assert optimizer_limits[0] == explicit_suite_limit
            assert applied[1]["reducer"] == "mean"
            assert optimizer_limits[1] == {
                **{key: value for key, value in applied[1].items() if key != "reducer"},
                "scenario": scenario,
            }
            assert shlex.split(result["backtest_command"])[-2:] == ["--scenarios", scenario]
        else:
            assert applied[0]["reducer"] == "max"
            assert optimizer_limits == applied
        for invalid in ({"key": "arbitrary"}, {**limit, "value": float("inf")}):
            with pytest.raises(ValueError, match="finite floor or ceiling"):
                session.limit_keys([invalid])


def test_plot_can_rank_and_minimize_saved_peak_recovery(tmp_path):
    source = tmp_path / "candidate.json"
    output = tmp_path / "plot.html"
    recovery = "peak_recovery_max_days_strategy_equity"
    write_candidate(source)
    entry = json.loads(source.read_text())
    entry["metrics"]["stats"] = {recovery: {"mean": 10.0, "std": 0.0}}
    source.write_text(json.dumps(entry))

    assert pareto_plot.main([
        str(source), recovery, METRICS[0], "--objectives", recovery, "-o", str(output),
    ]) == 0
    data = read_payload(output.read_text())
    metrics = {metric["key"]: metric for metric in data["metrics"]}
    assert metrics[recovery]["goal"] == "min"
    assert metrics[f"stats.{recovery}.mean"]["goal"] == "min"
    assert metrics[f"stats.{recovery}.std"]["goal"] is None
    assert data["selection"]["objectives"][0]["goal"] == "min"


@pytest.mark.parametrize("layout", ["named", "suite"])
def test_formats_preserve_native_values_not_engine_sign_or_scenario_mean(
    tmp_path, layout
):
    path = tmp_path / "candidate.json"
    write_candidate(path, layout=layout)
    _, candidates, specs = load_candidates(path)
    data = pareto_plot.build_dataset(candidates, specs)
    metrics = {metric["key"]: metric for metric in data["metrics"]}
    for name, value in zip(METRICS, [0.02, 0.1, 2.0]):
        assert metrics[name]["values"] == [value]
    if layout == "suite":
        assert metrics["stats.cagr_fraction_strategy_equity.mean"]["values"] == [10.02]
        assert metrics["stats.cagr_fraction_strategy_equity.std"]["goal"] is None


def test_requested_axis_order_uses_exact_current_selectors():
    data = {"metrics": [{"key": name, "count": 1} for name in METRICS]}
    assert pareto_plot.select_metrics([METRICS[1], METRICS[0]], data) == [
        METRICS[1],
        METRICS[0],
    ]
    with pytest.raises(ValueError, match="distinct"):
        pareto_plot.select_metrics([METRICS[0], METRICS[0]], data)
    with pytest.raises(ValueError, match="Unknown"):
        pareto_plot.select_metrics([METRICS[1], "adg_fraction"], data)


@pytest.mark.parametrize(
    "metrics",
    [[METRICS[0]], METRICS + ["other"], [METRICS[0]] * 2, ["unknown", METRICS[0]]],
)
def test_invalid_selection(metrics):
    with pytest.raises(ValueError):
        pareto_plot.select_metrics(
            metrics, {"metrics": [{"key": spec.metric, "count": 1} for spec in SPECS]}
        )


@pytest.mark.parametrize("bad", [None, True, "bad"])
def test_bad_objectives_fail_without_output(tmp_path, bad):
    source = tmp_path / "candidate.json"
    write_candidate(source)
    entry = json.loads(source.read_text())
    entry["metrics"]["objectives"][METRICS[0]] = bad
    source.write_text(json.dumps(entry, allow_nan=False))
    output = tmp_path / "plot.html"
    with pytest.raises(SystemExit) as exc:
        pareto_plot.main([str(source), *METRICS[:2], "-o", str(output)])
    assert exc.value.code == 2
    assert not output.exists()


def test_cli_dispatch_offline_html_and_source_preservation(front, tmp_path):
    before = {p.name: p.read_bytes() for p in front.iterdir()}
    for dimensions in (2, 3):
        output = tmp_path / "plots" / f"{dimensions}d.html"
        assert (
            cli_main(
                [
                    "tool",
                    "pareto-plot",
                    str(front.parent),
                    *METRICS[:dimensions],
                    "--output",
                    str(output),
                ]
            )
            == 0
        )
        page = output.read_text()
        assert "Plotly.react" in page
        assert "plotly.js v" in page
        assert "<script src=" not in page
        assert "a.json" in page
        assert "optimize" not in json.dumps(
            read_payload(page)
        )  # no full config in export
    assert {p.name: p.read_bytes() for p in front.iterdir()} == before


def test_list_metrics_without_plot(front, monkeypatch, capsys):
    def no_plot(*args):
        pytest.fail("Listing metrics must not render a figure")

    monkeypatch.setattr(pareto_plot, "render_html", no_plot)
    assert pareto_plot.main([str(front), "--list-metrics"]) == 0
    assert f"{METRICS[1]} (min;" in capsys.readouterr().out


def test_output_overwrite_and_extension_guards(front, tmp_path):
    output = tmp_path / "plot.html"
    output.write_text("keep")
    args = [str(front), *METRICS[:2], "-o", str(output)]
    with pytest.raises(SystemExit):
        pareto_plot.main(args)
    assert output.read_text() == "keep"
    assert pareto_plot.main(args + ["--force"]) == 0
    source = front / "a.json"
    with pytest.raises(SystemExit):
        pareto_plot.main([str(front), *METRICS[:2], "-o", str(source), "--force"])
    alias = tmp_path / "source.html"
    alias.symlink_to(source)
    with pytest.raises(SystemExit):
        pareto_plot.main([str(front), *METRICS[:2], "-o", str(alias), "--force"])
    assert json.loads(source.read_text())["optimize"]


def test_missing_empty_and_malformed_inputs(tmp_path):
    for path in [tmp_path / "missing", tmp_path]:
        with pytest.raises(SystemExit):
            pareto_plot.main([str(path), *METRICS[:2]])
    (tmp_path / "broken.json").write_text("{")
    with pytest.raises(SystemExit):
        pareto_plot.main([str(tmp_path), *METRICS[:2]])


def test_browser_open_is_opt_in(front, tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(
        pareto_plot.webbrowser, "open", lambda uri: calls.append(uri) or True
    )
    monkeypatch.chdir(tmp_path)
    args = [str(front), *METRICS[:2]]
    assert pareto_plot.main(args) == 0
    assert not calls
    assert pareto_plot.main(args + ["--force", "--open", "--offline"]) == 0
    assert calls == [(tmp_path / "pareto_plots" / "run.html").as_uri()]


def test_open_launches_filtered_cli_viewer_by_default(front, tmp_path, monkeypatch):
    from tools import pareto_plot_session

    calls = []
    url = "http://127.0.0.1:12345/session"

    def serve(selection, render):
        session = {"endpoint": "/session/selection", "initial": selection.result()}
        assert read_payload(render(session))["session"] == session
        server = MagicMock()
        server.serve_forever.side_effect = lambda: calls.append("serving")
        return server, url

    monkeypatch.setattr(pareto_plot_session, "selection_server", serve)
    monkeypatch.setattr(pareto_plot.webbrowser, "open", lambda uri: calls.append(uri) or True)
    output = tmp_path / "plot.html"
    assert pareto_plot.main([str(front), "--open", "-o", str(output)]) == 0
    assert calls == [url, "serving"]
    assert "session" not in read_payload(output.read_text())


def read_payload(page):
    start = page.index('<script id="pareto-data" type="application/json">')
    return json.loads(page[start:].split(">", 1)[1].split("</script>", 1)[0])


def test_export_without_cli_axes_contains_all_metrics(front, tmp_path):
    output = tmp_path / "all.html"
    assert pareto_plot.main([str(front), "-o", str(output)]) == 0
    data = read_payload(output.read_text())
    assert data["selected"] == METRICS[:2]
    assert {metric["key"] for metric in data["metrics"]} == set(METRICS)


def test_non_objective_metrics_missing_values_and_explicit_statistics(front):
    from dataclasses import replace

    _, candidates, specs = load_candidates(front)
    extra, held, unavailable = (
        "fills_gap_max_days",
        "position_held_time_weighted_mean_hours",
        "hsl_red_time_fraction",
    )
    candidates[0] = replace(
        candidates[0],
        aggregated_values={extra: 9.0},
        stats_flat={
            extra + "_mean": 2.0,
            extra + "_std": 3.0,
            held + "_mean": 7.0,
            unavailable + "_mean": None,
            "metric_status": {
                unavailable
                + "_mean": {"status": "undefined", "reason": "no observations"}
            },
        },
    )
    data = pareto_plot.build_dataset(candidates, specs)
    metrics = {metric["key"]: metric for metric in data["metrics"]}
    assert metrics[extra]["values"] == [9.0, None, None]
    assert metrics[extra]["goal"] is None
    assert metrics[extra]["count"] == 1
    assert metrics[f"stats.{extra}.mean"]["values"] == [2.0, None, None]
    assert metrics[f"stats.{extra}.std"]["goal"] is None
    assert metrics[held]["values"] == [7.0, None, None]
    assert metrics[unavailable]["count"] == 0
    assert metrics[unavailable]["min"] is None
    assert metrics[unavailable]["statuses"][0]["status"] == "undefined"
    assert pareto_plot.select_metrics([METRICS[0], extra], data) == [METRICS[0], extra]
    with pytest.raises(ValueError, match="unavailable"):
        pareto_plot.select_metrics([METRICS[0], unavailable], data)
    assert data["definition_version"] == 2
    json.dumps(data, allow_nan=False)


def test_html_escapes_data_without_changing_values():
    hostile = '</script><script>alert("x")</script>'
    data = {"names": [hostile], "metrics": [{"key": hostile, "values": [1.0]}]}
    page = pareto_plot.render_html(data, [hostile, "safe"])
    assert hostile not in page
    assert read_payload(page)["names"] == [hostile]


def test_browser_logic(tmp_path):
    import shutil
    import subprocess
    from tools.pareto_plot_page import SCRIPT

    node = shutil.which("node")
    if node is None:
        pytest.skip("Node.js is needed only to test the embedded browser logic")
    script = tmp_path / "pareto-plot.cjs"
    script.write_text(SCRIPT)
    subprocess.run(
        [
            node,
            str(Path(__file__).with_name("pareto_plot_browser_logic.cjs")),
            str(script),
        ],
        check=True,
        capture_output=True,
        text=True,
    )


def test_statistics_inherit_explicit_scoring_direction(tmp_path):
    path = tmp_path / "candidate.json"
    write_candidate(path, layout="suite")
    _, candidates, specs = load_candidates(path)
    specs[0] = ObjectiveSpec(metric=METRICS[0], goal="min")
    data = pareto_plot.build_dataset(candidates, specs)
    metrics = {metric["key"]: metric for metric in data["metrics"]}
    assert metrics["stats.cagr_fraction_strategy_equity.mean"]["goal"] == "min"
    assert metrics["stats.cagr_fraction_strategy_equity.std"]["goal"] is None


def test_statistic_selectors_use_exact_current_metric_names():
    canonical = "stats.cagr_fraction_strategy_equity.mean"
    data = {"metrics": [{"key": name, "count": 1} for name in [canonical, METRICS[1]]]}
    assert pareto_plot.select_metrics([canonical, METRICS[1]], data) == [
        canonical,
        METRICS[1],
    ]
    with pytest.raises(ValueError, match="Unknown"):
        pareto_plot.select_metrics(["stats.adg_fraction.mean", METRICS[1]], data)


def test_cli_statistic_selects_exported_column(tmp_path):
    source, output = tmp_path / "candidate.json", tmp_path / "plot.html"
    write_candidate(source, layout="suite")
    selector = "stats.cagr_fraction_strategy_equity.mean"
    assert pareto_plot.main([str(source), selector, METRICS[1], "-o", str(output)]) == 0
    data = read_payload(output.read_text())
    assert data["selected"] == [selector, METRICS[1]]
    assert next(metric for metric in data["metrics"] if metric["key"] == selector)[
        "values"
    ] == [10.02]


@pytest.mark.parametrize("canonical_first", [True, False])
@pytest.mark.parametrize("source", ["stats_flat", "aggregated_values"])
def test_retired_selectors_are_rejected_without_alias_grouping(
    front, canonical_first, source
):
    from dataclasses import replace

    _, candidates, specs = load_candidates(front)
    suffix = "_mean" if source == "stats_flat" else ""
    entries = [
        ("sharpe_ratio_strategy_equity" + suffix, 0.25),
        ("sharpe_ratio_strategy_pnl_rebased" + suffix, 99.0),
    ]
    if not canonical_first:
        entries.reverse()
    candidates[0] = replace(candidates[0], **{source: dict(entries)})
    with pytest.raises(ValueError, match="unknown or retired"):
        pareto_plot.build_dataset(candidates, specs)


def test_legacy_fitness_is_rejected_without_output(tmp_path):
    source, output = tmp_path / "old.json", tmp_path / "plot.html"
    write_candidate(source, layout="legacy")
    with pytest.raises(SystemExit):
        pareto_plot.main([str(source), "-o", str(output)])
    assert not output.exists()


@pytest.mark.parametrize(
    "value,status", [(math.inf, "positive_infinity"), (-math.inf, "negative_infinity")]
)
def test_true_infinite_values_preserve_status_without_plot_coordinates(
    tmp_path, value, status
):
    source, output = tmp_path / "candidate.json", tmp_path / "plot.html"
    write_candidate(source, (value, 0.1, 2.0))
    assert pareto_plot.main([str(source), *METRICS[1:], "-o", str(output)]) == 0
    data = read_payload(output.read_text())
    row = next(item for item in data["metrics"] if item["key"] == METRICS[0])
    assert row["values"] == [None] and row["count"] == 0
    assert row["statuses"][0]["status"] == status
    assert row["min"] is None and row["max"] is None
    json.dumps(data, allow_nan=False)


@pytest.mark.parametrize("input_kind", ["run", "pareto", "custom", "file"])
def test_default_output_uses_input_name(front, tmp_path, monkeypatch, input_kind):
    monkeypatch.chdir(tmp_path)
    source = {"run": front.parent, "pareto": front, "file": front / "a.json"}.get(
        input_kind
    )
    if input_kind == "custom":
        source = tmp_path / "custom_front"
        front.rename(source)
    name = {"run": "run", "pareto": "run", "custom": "custom_front", "file": "a"}[
        input_kind
    ]
    assert cli_main(["tool", "pareto-plot", str(source)]) == 0
    output = tmp_path / "pareto_plots" / f"{name}.html"
    assert read_payload(output.read_text())["names"] == (
        ["a.json"] if input_kind == "file" else ["a.json", "b.json", "c.json"]
    )
    assert not (tmp_path / "pareto-plot-2d.html").exists()


def test_omitted_path_discovers_latest_populated_run(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    for run in [
        "2026-01-01_old",
        "2026-02-01_latest",
        "2026-03-01_empty",
        "2026-04-01_sidecar",
    ]:
        front = tmp_path / "optimize_results" / run / "pareto"
        front.mkdir(parents=True)
        if run.endswith("sidecar"):
            (front / "selection.json").write_text('{"selected": []}')
        elif not run.endswith("empty"):
            write_candidate(front / f"{run}.json")
    assert cli_main(["tool", "pareto-plot"]) == 0
    output = tmp_path / "pareto_plots" / "2026-02-01_latest.html"
    assert read_payload(output.read_text())["names"] == ["2026-02-01_latest.json"]
    assert "2026-02-01_latest" in capsys.readouterr().out
    # Auto-discovery retains the explicit overwrite guard.
    with pytest.raises(SystemExit):
        pareto_plot.main([])
    assert pareto_plot.main(["--force"]) == 0


def test_omitted_path_list_metrics_and_custom_output(front, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    results = tmp_path / "optimize_results"
    results.mkdir()
    front.parent.rename(results / "selected_run")
    assert pareto_plot.main(["--list-metrics"]) == 0
    assert not (tmp_path / "pareto_plots").exists()
    output = tmp_path / "custom" / "chosen.html"
    assert pareto_plot.main(["--output", str(output)]) == 0
    assert output.is_file()
    assert not (tmp_path / "pareto_plots").exists()


@pytest.mark.parametrize("empty_root", [False, True])
def test_omitted_path_without_candidates_fails_clearly(
    tmp_path, monkeypatch, capsys, empty_root
):
    monkeypatch.chdir(tmp_path)
    if empty_root:
        (tmp_path / "optimize_results" / "empty" / "pareto").mkdir(parents=True)
    with pytest.raises(SystemExit) as exc:
        pareto_plot.main([])
    assert exc.value.code == 2
    assert "No Pareto path provided" in capsys.readouterr().err
    assert not (tmp_path / "pareto_plots").exists()


@pytest.mark.parametrize("bad", ["{", "{}", None])
def test_latest_malformed_candidate_is_not_hidden_by_fallback(
    tmp_path, monkeypatch, bad
):
    monkeypatch.chdir(tmp_path)
    for name in ("2026-01-01_older", "2026-02-01_latest"):
        front = tmp_path / "optimize_results" / name / "pareto"
        front.mkdir(parents=True)
        write_candidate(front / "candidate.json")
    newest = front / "candidate.json"
    if bad is None:
        payload = json.loads(newest.read_text())
        payload["metrics"]["objectives"][METRICS[0]] = None
        newest.write_text(json.dumps(payload, allow_nan=False))
    elif bad == "{":
        newest.write_text(bad)
    else:
        data = json.loads(newest.read_text())
        data["optimize"]["scoring"] = ["unsupported_metric"]
        newest.write_text(json.dumps(data))
    with pytest.raises(SystemExit):
        pareto_plot.main([])
    assert not (tmp_path / "pareto_plots").exists()


def test_plot_directory_is_ignored_from_repository_subdirectories():
    import subprocess

    result = subprocess.run(
        [
            "git",
            "check-ignore",
            "--no-index",
            "pareto_plots/front.html",
            "src/pareto_plots/front.html",
        ],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.splitlines() == [
        "pareto_plots/front.html",
        "src/pareto_plots/front.html",
    ]


def test_support_metadata_is_not_exported_as_numeric_plot_columns(tmp_path):
    source = tmp_path / "candidate.json"
    write_candidate(source)
    entry = json.loads(source.read_text())
    entry["metrics"].update(
        metric_metadata={"definition_version": 2, "observation_count": 1234},
        liquidated=False,
    )
    source.write_text(json.dumps(entry, allow_nan=False))
    _, candidates, specs = load_candidates(source)
    dataset = pareto_plot.build_dataset(candidates, specs)
    assert {metric["key"] for metric in dataset["metrics"]} == set(METRICS)
    assert dataset["definition_version"] == 2


def test_stale_definition_version_cannot_be_exported(tmp_path):
    source, output = tmp_path / "candidate.json", tmp_path / "plot.html"
    write_candidate(source)
    entry = json.loads(source.read_text())
    entry["metrics"]["definition_version"] = 0
    source.write_text(json.dumps(entry, allow_nan=False))
    with pytest.raises(SystemExit):
        pareto_plot.main([str(source), "--output", str(output)])
    assert not output.exists()


def test_cli_selection_record_matches_html_and_ignores_initial_axes(tmp_path, capsys):
    front = tmp_path / "pareto"
    front.mkdir()
    write_candidate(front / "strong_growth.json", (0.4, 0.1, 2.0))
    write_candidate(front / "strong_sortino.json", (0.2, 0.3, 5.0))
    args = [
        "--method",
        "ideal",
        "--weight",
        f"{METRICS[2]}=3",
        "--limit",
        f"{METRICS[0]}>=0.1",
        "--show-top",
        "2",
    ]
    assert cli_main(["tool", "pareto", str(front), *args, "--json"]) == 0
    cli_record = json.loads(capsys.readouterr().out)
    assert cli_record["selected"]["file"] == "strong_sortino.json"
    records = []
    for index, axes in enumerate((METRICS[:2], METRICS[::-1])):
        output = tmp_path / f"view-{index}.html"
        assert (
            cli_main(
                [
                    "tool",
                    "pareto-plot",
                    str(front),
                    *axes,
                    *args,
                    "--output",
                    str(output),
                ]
            )
            == 0
        )
        records.append(read_payload(output.read_text())["selection"])
    for record in records:
        assert str(tmp_path) not in json.dumps(record)
        for field in (
            "candidate_set_sha256",
            "objectives",
            "applied_limits",
            "sensitivity",
            "settings",
        ):
            assert record[field] == cli_record[field]
        assert (
            record["selected"]["file_sha256"] == cli_record["selected"]["file_sha256"]
        )
        assert record["top_candidates"][1]["file"] == "strong_growth.json"
        assert record["top_candidates"][1]["objective_deltas"][
            METRICS[0]
        ] == pytest.approx(0.2)
        assert record["top_candidates"][1]["score_margin"] > 0
    assert records[0] == records[1]


def test_cli_and_plot_share_distinct_labels_without_changing_filenames(tmp_path, capsys):
    front = tmp_path / "pareto"
    front.mkdir()
    prefix = "a" * 24
    fallback_prefix = prefix + "b" * 8
    short_file = f"{prefix}.json"
    fallback_file = f"{fallback_prefix}.json"
    first_legacy = f"{fallback_prefix}{'1' * 32}.json"
    second_legacy = f"{prefix}{'b' * 7}{'c' * 33}.json"
    selected_file = f"{'d' * 64}.json"
    selected_label = f"{'d' * 24}.json"
    filenames = [
        short_file, fallback_file, first_legacy, second_legacy, "custom.json", selected_file,
    ]
    for idx, filename in enumerate(filenames, start=1):
        write_candidate(front / filename, (idx / 10, idx / 10, 1.0))
    args = [
        "--method", "lexicographic", "--priority", ",".join(METRICS[:2]), "--show-top", "6",
    ]

    assert cli_main(["tool", "pareto", str(front), *args, "--json"]) == 0
    record = json.loads(capsys.readouterr().out)
    assert record["selected"]["file"] == selected_file
    assert record["selected"]["hash"] == Path(selected_file).stem
    assert Path(record["selected"]["path"]) == front / selected_file
    assert {row["file"] for row in record["top_candidates"]} == set(filenames)
    assert record["candidate_labels"] == {
        first_legacy: f"{fallback_prefix}1.json",
        second_legacy: f"{prefix}{'b' * 7}c.json",
        selected_file: selected_label,
    }

    assert cli_main(["tool", "pareto", str(front), *args]) == 0
    output = capsys.readouterr().out
    selected_line = next(line for line in output.splitlines() if "Selected file" in line)
    assert selected_label in selected_line
    assert selected_file not in selected_line
    assert f"passivbot backtest {front / selected_file}" in output
    shortlist = output.split("Ranked alternatives")[1]
    for filename in filenames[:-1]:
        assert record["candidate_labels"].get(filename, filename) in shortlist
    assert first_legacy not in shortlist

    page = tmp_path / "view.html"
    assert cli_main(["tool", "pareto-plot", str(front), *args, "--output", str(page)]) == 0
    data = read_payload(page.read_text())
    assert data["names"] == sorted(filenames)
    assert data["selection"]["selected"]["file"] == selected_file
    assert data["selection"]["candidate_labels"] == record["candidate_labels"]
    assert data["selection"]["candidate_set_sha256"] == record["candidate_set_sha256"]


def test_cli_browser_command_preserves_selection_and_quotes_single_file(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    front_dir = tmp_path / "-front's results"
    front_dir.mkdir()
    candidate = front_dir / "candidate.json"
    write_candidate(candidate, layout="suite")
    source = front_dir / "selected candidate.json"
    source.symlink_to(candidate)
    write_candidate(front_dir / "unrelated.json", layout="suite")
    cagr, pain = METRICS[:2]
    limit = f"{cagr}>0"
    options = [
        "-m", "aspiration",
        "-o", f"{cagr},{pain}",
        "-l", limit,
        "--scenario", "example",
        "--weight", f"{cagr}=2",
        "--target", f"{cagr}=21",
        "--target", f"{pain}=19",
        "--scale", f"{cagr}=1",
        "--scale", f"{pain}=1",
        "--sensitivity-weight-fraction", "0.1",
        "--sensitivity-target-scales", "0.25",
    ]
    assert cli_main(["tool", "pareto", str(source), *options, "--json"]) == 0
    expected = json.loads(capsys.readouterr().out)

    saved = tmp_path / "saved.json"
    assert cli_main(["tool", "pareto", str(source), *options, "-s", str(saved)]) == 0
    assert saved.read_bytes() == source.read_bytes()
    output = capsys.readouterr().out
    backtest = shlex.split(next(
        line for line in output.splitlines() if line.startswith("passivbot backtest ")
    ))
    assert backtest[:2] == ["passivbot", "backtest"]
    assert Path(backtest[2]).resolve() == candidate.resolve()
    assert not backtest[2].startswith("-")
    assert backtest[3:] == ["--scenarios", "example"]
    browser = shlex.split(next(
        line for line in output.splitlines() if line.startswith("passivbot tool pareto-plot ")
    ))
    assert browser[:3] == ["passivbot", "tool", "pareto-plot"]
    assert Path(browser[3]).absolute() == source
    assert browser[browser.index("--objectives") + 1] == f"{cagr},{pain}"
    assert "-o" not in browser and "--save-selected" not in browser and "-s" not in browser
    assert "--open" in browser

    monkeypatch.setattr(pareto_plot.webbrowser, "open", lambda _: True)
    page = tmp_path / "view.html"
    assert cli_main([*browser[1:], "--offline", "--output", str(page)]) == 0
    record = read_payload(page.read_text())["selection"]
    expected["selected"].pop("path")
    for row in expected["top_candidates"]:
        row.pop("path")
    selection_keys = (
        "selected", "top_candidates", "settings", "sensitivity",
        "scenario", "applied_limits", "candidate_set_sha256",
    )
    for key in selection_keys:
        assert record[key] == expected[key]
    assert record["loaded_count"] == 1


def test_scenario_export_uses_values_from_the_selected_scenario(tmp_path):
    source = tmp_path / "candidate.json"
    write_candidate(source, layout="suite")
    output = tmp_path / "scenario.html"
    assert (
        pareto_plot.main([str(source), "--scenario", "example", "-o", str(output)]) == 0
    )
    data = read_payload(output.read_text())
    assert data["selection"]["scenario"] == "example"
    assert data["selection"]["selected"]["objectives"][METRICS[0]] == pytest.approx(
        20.02
    )
    assert data["metrics"][0]["values"] == [pytest.approx(20.02)]


def test_empty_cli_eligibility_fails_without_writing_plot(front, tmp_path, capsys):
    output = tmp_path / "excluded.html"
    with pytest.raises(SystemExit):
        pareto_plot.main([str(front), "--limit", f"{METRICS[0]}>=1", "-o", str(output)])
    assert (
        "No Pareto candidates remained after applying limits" in capsys.readouterr().err
    )
    assert not output.exists()


def test_selection_replay_evidence_is_embedded_as_inert_data(front, tmp_path, capsys):
    import hashlib

    output = tmp_path / "replay.html"
    evidence = tmp_path / "evidence.html"
    digest = hashlib.sha256((front / "a.json").read_bytes()).hexdigest()
    reason = '</script><script>alert("x")</script>'
    evidence.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "definition_version": 2,
                "engine": "rust_cpu",
                "engine_sha256": "a" * 64,
                "scenarios": {
                    "stress": {
                        "split": "holdout",
                        "execution": "stress",
                        "start_date": "2026-01-01",
                        "end_date": "2026-02-01",
                        "inputs_sha256": "b" * 64,
                    }
                },
                "candidates": {
                    digest: {
                        "effective_config_sha256": "c" * 64,
                        "results": {
                            "stress": {"status": "unavailable", "reason": reason}
                        },
                    }
                },
            }
        )
    )
    assert (
        pareto_plot.main(
            [str(front), "--qualification", str(evidence), "-o", str(output)]
        )
        == 0
    )
    page = output.read_text()
    assert reason not in page
    record = read_payload(page)["selection"]
    assert record["selected"]["file_sha256"] == digest
    assert (
        record["qualification"]["candidates"][digest]["results"]["stress"]["reason"]
        == reason
    )

    original = evidence.read_bytes()
    with pytest.raises(SystemExit):
        pareto_plot.main(
            [str(front), "--qualification", str(evidence), "--output", str(evidence), "--force"]
        )
    assert "Output must not overwrite qualification evidence" in capsys.readouterr().err
    assert evidence.read_bytes() == original


def test_selection_distinguishes_symlinked_candidates_with_the_same_target_basename(tmp_path, capsys):
    front = tmp_path / "pareto"
    front.mkdir()
    for name, values in (("first", (0.2, 0.3, 5.0)), ("second", (0.4, 0.1, 2.0))):
        destination = tmp_path / name / "candidate.json"
        destination.parent.mkdir()
        write_candidate(destination, values)
        (front / f"{name}.json").symlink_to(destination)
    output = tmp_path / "view.html"
    assert pareto_plot.main(
        [str(front), "--weight", f"{METRICS[0]}=4", "--output", str(output)]
    ) == 0
    data = read_payload(output.read_text())
    assert data["names"] == ["first.json", "second.json"]
    assert data["selection"]["selected"]["file"] == "second.json"
    capsys.readouterr()
    assert cli_main(["tool", "pareto", str(front), "--weight", f"{METRICS[0]}=4", "--json"]) == 0
    record = json.loads(capsys.readouterr().out)
    assert record["selected"]["file"] == "second.json"
    assert record["selected"]["path"] == str(tmp_path / "second" / "candidate.json")
    assert {row["file"]: row["path"] for row in record["top_candidates"]} == {
        f"{name}.json": str(tmp_path / name / "candidate.json") for name in ("first", "second")
    }


def test_endpoint_cagr_outer_median_and_rolling_median_have_separate_columns(front):
    from dataclasses import replace
    from pareto_analyzer import extract_metric_values
    from tools.pareto_dash import _extract_single_metrics, _limits_to_exprs

    _, candidates, specs = load_candidates(front)
    endpoint = METRICS[0]
    rolling = endpoint + "_median"
    candidate = replace(candidates[0], stats_flat={endpoint + "_median": 0.2, rolling + "_mean": 0.5})
    data = pareto_plot.build_dataset([candidate], specs)
    columns = {metric["key"]: metric["values"] for metric in data["metrics"]}
    assert columns[f"stats.{endpoint}.median"] == [0.2]
    assert columns[rolling] == [0.5]
    stats = {endpoint: {"median": 0.2}, rolling: {"mean": 0.5}}
    dashboard = _extract_single_metrics({"metrics": {"definition_version": 2, "stats": stats}}, {})
    exprs = _limits_to_exprs([{
        "metric": endpoint, "reducer": "median", "penalize_if": "less_than", "value": 0.1,
    }])
    assert endpoint + ".median" in exprs[0]
    for values in [dashboard, extract_metric_values(candidate)]:
        assert values[endpoint + ".median"] == 0.2
        assert values[rolling] == 0.5
