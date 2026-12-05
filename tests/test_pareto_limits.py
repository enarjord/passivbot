import json
import operator
import sys

import pytest

from pareto_store import LimitSpec, _evaluate_limits


def test_limit_metric_mean_default():
    specs = [LimitSpec(metric="peak_recovery_max_days_strategy_equity", field="auto", op=operator.lt, value=800)]
    stats_flat = {"peak_recovery_max_days_strategy_equity_mean": 750.0}
    aggregated = {}
    objectives = {}
    metric_map = {}
    assert _evaluate_limits(specs, stats_flat, aggregated, objectives, metric_map)


def test_limit_metric_aggregated_preferred():
    specs = [LimitSpec(metric="peak_recovery_max_days_strategy_equity", field="auto", op=operator.lt, value=800)]
    stats_flat = {"peak_recovery_max_days_strategy_equity_mean": 900.0}
    aggregated = {"peak_recovery_max_days_strategy_equity": 700.0}
    objectives = {}
    metric_map = {}
    assert _evaluate_limits(specs, stats_flat, aggregated, objectives, metric_map)


def test_limit_metric_max():
    specs = [LimitSpec(metric="peak_recovery_max_days_strategy_equity", field="max", op=operator.lt, value=800)]
    stats_flat = {"peak_recovery_max_days_strategy_equity_max": 750.0}
    aggregated = {}
    objectives = {}
    metric_map = {}
    assert _evaluate_limits(specs, stats_flat, aggregated, objectives, metric_map)
    stats_flat["peak_recovery_max_days_strategy_equity_max"] = 850.0
    assert not _evaluate_limits(specs, stats_flat, aggregated, objectives, metric_map)


def test_limit_prefers_named_raw_objective():
    specs = [LimitSpec(metric="peak_recovery_max_days_strategy_equity", field="auto", op=operator.lt, value=800)]
    stats_flat = {"peak_recovery_max_days_strategy_equity_mean": 700.0}
    aggregated = {}
    objectives = {"peak_recovery_max_days_strategy_equity": 750.0}
    metric_map = {}
    assert _evaluate_limits(specs, stats_flat, aggregated, objectives, metric_map)
    objectives["peak_recovery_max_days_strategy_equity"] = 900.0
    assert not _evaluate_limits(specs, stats_flat, aggregated, objectives, metric_map)


def test_metric_name_ending_with_suffix_is_not_misparsed():
    specs = [
        LimitSpec(metric="position_held_max_days", field="auto", op=operator.lt, value=800),
        LimitSpec(metric="position_held_time_weighted_mean_hours", field="auto", op=operator.lt, value=600),
    ]
    aggregated = {
        "position_held_max_days": 710.0,
        "position_held_time_weighted_mean_hours": 590.0,
    }
    stats_flat = {
        "position_held_max_days_mean": 900.0,
        "position_held_time_weighted_mean_hours_mean": 650.0,
    }
    assert _evaluate_limits(specs, stats_flat, aggregated, {}, {})


def test_missing_limit_metric_raises_instead_of_passing():
    specs = [LimitSpec(metric="missing_metric", field="auto", op=operator.lt, value=800)]
    with pytest.raises(ValueError, match="Limit metric 'missing_metric' could not be resolved"):
        _evaluate_limits(
            specs,
            {"peak_recovery_max_days_strategy_equity_mean": 750.0},
            {},
            {},
            {},
        )


def test_pareto_store_cli_retains_saved_infinite_objective(
    tmp_path, monkeypatch, capsys
):
    import json
    import sys
    import matplotlib.pyplot as plt
    from pareto_store import ParetoStore, main

    metric = "omega_ratio_strategy_equity"
    store = ParetoStore(directory=str(tmp_path), flush_interval=10000, max_size=10)
    entry = {
        "optimize": {"scoring": [metric]},
        "metrics": {
            "definition_version": 2,
            "objectives": {
                metric: None,
                "metric_status": {metric: {"status": "positive_infinity"}},
            },
            "constraint_violation": 0.0,
        },
    }
    assert store.add_entry(entry)
    store.flush_now()
    monkeypatch.setattr(
        sys, "argv", ["pareto_store.py", str(tmp_path / "pareto"), "--json"]
    )
    main()
    output = capsys.readouterr().out
    assert "Error loading" not in output
    summary = json.loads(
        output[output.index("{\n") :],
        parse_constant=lambda value: pytest.fail(f"raw nonfinite literal {value}"),
    )
    assert summary["n_members"] == 1
    for section in ("ideal", "closest"):
        assert summary[section][metric] is None
        assert (
            summary[section]["metric_status"][metric]["status"] == "positive_infinity"
        )
    plt.close("all")


_LIMIT_METRIC = "omega_ratio_strategy_equity"


def _pareto_dir(tmp_path):
    directory = tmp_path / "pareto"
    directory.mkdir()
    return directory


def _write_pareto_entry(directory, filename, value):
    payload = {
        "optimize": {"scoring": [_LIMIT_METRIC]},
        "metrics": {
            "definition_version": 2,
            "objectives": {_LIMIT_METRIC: value},
            "constraint_violation": 0.0,
        },
    }
    path = directory / filename
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _invoke_pareto_store_cli(monkeypatch, args):
    from pareto_store import main

    monkeypatch.setattr(sys, "argv", ["pareto_store.py", *args])
    main()


@pytest.mark.parametrize(
    "expr",
    [
        "peak_recovery_max_days_strategy_equity 30",
        "peak_recovery_max_days_strategy_equity<abc",
        "peak_recovery_max_days_strategy_equity<",
        "peak_recovery_max_days_strategy_equity<nan",
        "peak_recovery_max_days_strategy_equity<NaN",
        "peak_recovery_max_days_strategy_equity<inf",
        "peak_recovery_max_days_strategy_equity<-inf",
        "peak_recovery_max_days_strategy_equity<+inf",
        "<30",
        " <30",
        ".max<1",
        "<=30",
    ],
)
def test_pareto_store_cli_rejects_invalid_limit_expression(
    tmp_path, monkeypatch, capsys, expr
):
    pareto = _pareto_dir(tmp_path)
    with pytest.raises(SystemExit) as exc:
        _invoke_pareto_store_cli(monkeypatch, [str(pareto), "-l", expr])
    assert exc.value.code == 2
    captured = capsys.readouterr()
    assert f"Invalid limit expression '{expr}'" in captured.err
    assert "Skipping invalid limit expression" not in captured.out
    assert "Skipping invalid limit expression" not in captured.err


def test_pareto_store_cli_rejects_invalid_limit_after_a_valid_one(
    tmp_path, monkeypatch, capsys
):
    pareto = _pareto_dir(tmp_path)
    invalid = f"{_LIMIT_METRIC}<nan"
    with pytest.raises(SystemExit) as exc:
        _invoke_pareto_store_cli(
            monkeypatch,
            [str(pareto), "-l", f"{_LIMIT_METRIC}<10", "-l", invalid],
        )
    assert exc.value.code == 2
    captured = capsys.readouterr()
    assert f"Invalid limit expression '{invalid}'" in captured.err
    assert "Found " not in captured.out


def test_pareto_store_cli_names_first_corrupt_entry_and_exits(
    tmp_path, monkeypatch, capsys
):
    pareto = _pareto_dir(tmp_path)
    corrupt = pareto / "0000_firsthash.json"
    corrupt.write_text("{not json", encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        _invoke_pareto_store_cli(monkeypatch, [str(pareto)])
    assert exc.value.code == 1
    captured = capsys.readouterr()
    assert "UnboundLocalError" not in captured.out
    assert "UnboundLocalError" not in captured.err
    loading = [line for line in captured.out.splitlines() if line.startswith("Error loading ")]
    assert len(loading) == 1
    assert loading[0].startswith(f"Error loading {corrupt}:")
    assert "Error: failed to load 1 Pareto entry file(s)." in captured.out


def test_pareto_store_cli_names_later_corrupt_entry_not_previous_hash(
    tmp_path, monkeypatch, capsys
):
    pareto = _pareto_dir(tmp_path)
    valid = _write_pareto_entry(pareto, "0000_firsthash.json", 1.25)
    corrupt = pareto / "1111_secondhash.json"
    corrupt.write_text("{not json", encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        _invoke_pareto_store_cli(monkeypatch, [str(pareto)])
    assert exc.value.code == 1
    captured = capsys.readouterr()
    assert "UnboundLocalError" not in captured.out
    loading = [line for line in captured.out.splitlines() if line.startswith("Error loading ")]
    assert len(loading) == 1
    assert loading[0].startswith(f"Error loading {corrupt}:")
    assert "firsthash" not in loading[0]
    assert str(valid) not in loading[0]
    assert "Error: failed to load 1 Pareto entry file(s)." in captured.out
    assert "No valid Pareto points found." not in captured.out


def test_pareto_store_cli_exits_when_limits_filter_out_every_point(
    tmp_path, monkeypatch, capsys
):
    pareto = _pareto_dir(tmp_path)
    _write_pareto_entry(pareto, "0000_kepthash.json", 1.25)
    with pytest.raises(SystemExit) as exc:
        _invoke_pareto_store_cli(
            monkeypatch,
            [str(pareto), "-l", f"{_LIMIT_METRIC}<0"],
        )
    assert exc.value.code == 1
    captured = capsys.readouterr()
    assert "No valid Pareto points found." in captured.out
    assert "Error loading" not in captured.out
    assert "Skipping invalid limit expression" not in captured.out


def test_pareto_store_cli_exits_when_directory_has_no_entries(
    tmp_path, monkeypatch, capsys
):
    pareto = _pareto_dir(tmp_path)
    with pytest.raises(SystemExit) as exc:
        _invoke_pareto_store_cli(monkeypatch, [str(pareto)])
    assert exc.value.code == 1
    captured = capsys.readouterr()
    assert "No valid Pareto points found." in captured.out
    assert "Error loading" not in captured.out


def test_pareto_store_cli_accepts_finite_limit_and_ranks_remaining_point(
    tmp_path, monkeypatch, capsys
):
    import matplotlib.pyplot as plt

    pareto = _pareto_dir(tmp_path)
    _write_pareto_entry(pareto, "0000_kepthash.json", 1.25)
    monkeypatch.setattr(plt, "show", lambda *args, **kwargs: None)
    _invoke_pareto_store_cli(
        monkeypatch,
        [str(pareto), "--json", "-l", f"{_LIMIT_METRIC}>0"],
    )
    captured = capsys.readouterr()
    assert "Error loading" not in captured.out
    assert "Skipping invalid limit expression" not in captured.out
    assert "No valid Pareto points found." not in captured.out
    assert "Found 1 Pareto members." in captured.out
    summary = json.loads(captured.out[captured.out.index("{\n") :])
    assert summary["n_members"] == 1
    assert summary["closest"][_LIMIT_METRIC] == pytest.approx(1.25)
    plt.close("all")
