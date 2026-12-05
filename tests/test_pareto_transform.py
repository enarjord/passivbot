import json

import numpy as np
import pytest

from tools.pareto_transform import farthest_point_sampling, main


RETURN = "cagr_fraction_strategy_equity"
RISK = "pain_index_fraction_strategy_equity"


def _candidate(*, missing=False):
    objectives = {RETURN: 0.2, RISK: 0.1}
    if missing:
        del objectives[RISK]
    return {
        "optimize": {"scoring": [RETURN, RISK]},
        "metrics": {"objectives": objectives, "definition_version": 2},
    }


def test_farthest_point_sampling_prefers_diverse_points():
    points = np.array([[0.0], [0.1], [1.0], [0.1]])
    assert farthest_point_sampling(points, count=2, seed=0) == [0, 2]


def test_prune_tied_members_keeps_requested_count_and_preserves_bookkeeping(tmp_path, capsys):
    for i in range(10):
        (tmp_path / f"candidate-{i}.json").write_text(json.dumps(_candidate()))
    bookkeeping = tmp_path / "index.json"
    bookkeeping.write_text('{"files": ["candidate-0.json"]}')
    args = [str(tmp_path), "--prune", "8", "--seed", "0"]

    assert main(args) == 0
    assert "2 removals" in capsys.readouterr().out
    assert len(list(tmp_path.glob("candidate-*.json"))) == 10
    assert main([*args, "--apply"]) == 0
    assert len(list(tmp_path.glob("candidate-*.json"))) == 8
    assert bookkeeping.read_text() == '{"files": ["candidate-0.json"]}'


def test_prune_refuses_candidate_with_missing_objective_before_removing_any_files(tmp_path, capsys):
    (tmp_path / "complete-a.json").write_text(json.dumps(_candidate()))
    (tmp_path / "complete-b.json").write_text(json.dumps(_candidate()))
    (tmp_path / "incomplete.json").write_text(json.dumps(_candidate(missing=True)))
    with pytest.raises(SystemExit) as exc:
        main([str(tmp_path), "--prune", "1", "--apply"])
    assert exc.value.code == 2
    assert "no current raw value" in capsys.readouterr().err
    assert len(list(tmp_path.glob("*.json"))) == 3


def test_convert_metrics_preserves_legacy_result(tmp_path, capsys):
    path = tmp_path / "legacy.json"
    data = '{"analyses_combined": {"w_0": -0.1}}'
    path.write_text(data)
    with pytest.raises(SystemExit) as exc:
        main([str(path), "--convert-metrics", "--apply"])
    assert exc.value.code == 2
    assert "Replay the saved configs" in capsys.readouterr().err
    assert path.read_text() == data
