from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from pymoo.core.individual import Individual

from optimization.backends.gpu_backend import _Search
from optimization.bounds import Bound
from optimization.evaluation_contract import CONTRACT_KEY, build_evaluation_contract
from optimization.native_checkpoint import CHECKPOINT_VERSION, checkpoint_config, validate_checkpoint
from optimization.problem import PassivbotProblem, PymooEvaluatorAdapter, _evaluate_pymoo_worker
from test_problem import recording_template


@pytest.fixture(scope="module")
def checkpoint_inputs():
    config = recording_template()
    contract = build_evaluation_contract(config)
    return config, {CONTRACT_KEY: contract, "resume_config": checkpoint_config(config, contract)}


def evaluate_cpu(stage, payload):
    evaluator = Mock()
    evaluator.evaluate.return_value = payload
    if stage == "worker":
        out = _evaluate_pymoo_worker(evaluator, [0.1], [], 2, True)
    else:
        problem = PassivbotProblem(
            bounds=[Bound(0, 1)], scoring_keys=["a", "b"],
            evaluator_adapter=PymooEvaluatorAdapter(evaluator),
        )
        out = {}
        problem._evaluate([0.1], out)
    return list(out["F"]), out["G"][0]


def evaluate_gpu(stage, payload, checkpoint_inputs, monkeypatch):
    individual = Individual()
    algorithm = SimpleNamespace(problem=SimpleNamespace(n_obj=2, n_ieq_constr=1),
                                evaluator=SimpleNamespace(n_eval=0))
    state = dict(population=[individual], algorithm=algorithm, screened=0, completed=0,
                 phase="generation" if stage == "terminal" else "screening")
    if stage == "checkpoint":
        config, snapshot = checkpoint_inputs
        state.update(snapshot, version=CHECKPOINT_VERSION, backend="gpu", sequence=0)
        individual.screening_payload = payload
        validate_checkpoint(state, config)
    else:
        search = _Search(state=state, session=None, registry=None, recorder=Mock(), template={},
                         build_config_fn=Mock(), overrides_fn=None, overrides_list=[],
                         checkpoint_path=None, checkpoint_interval=0, interrupt_check=None,
                         screening_policy=None)
        if stage == "terminal":
            monkeypatch.setattr("optimization.backends.gpu_backend.build_pymoo_record_entry", Mock())
            search.apply_terminal(0, payload)
            return list(individual.F), individual.G[0]
        search._pending["candidate"] = 0
        search.consume([SimpleNamespace(stage="screening", candidate_id="candidate", payload=payload)])
    return individual.screening_payload["fitness"], individual.screening_payload["constraint_violation"]


@pytest.fixture(params=["worker", "problem", "screening", "terminal", "checkpoint"])
def evaluate(request, checkpoint_inputs, monkeypatch):
    stage = request.param

    def run(fitness, penalty):
        payload = dict(fitness=fitness, constraint_violation=penalty, evaluation_vector=[0.1], metrics={})
        if stage in ("worker", "problem"):
            return evaluate_cpu(stage, payload)
        return evaluate_gpu(stage, payload, checkpoint_inputs, monkeypatch)

    return stage, run


@pytest.mark.parametrize("penalty", [float("nan"), -0.5, float("inf"), -float("inf"), True, False, "0"])
def test_invalid_constraint_violation(evaluate, penalty):
    stage, run = evaluate
    error = RuntimeError if stage in ("screening", "terminal") else ValueError
    with pytest.raises(error, match="constraint violation|partial screening evidence"):
        run([0.0, 1.0], penalty)


@pytest.mark.parametrize("value", [float("nan"), True, False, "1"])
def test_invalid_objective(evaluate, value):
    stage, run = evaluate
    error = RuntimeError if stage in ("screening", "terminal") else ValueError
    with pytest.raises(error, match="objectives|partial screening evidence"):
        run([0.0, value], 0.0)


@pytest.mark.parametrize("penalty", [0.0, 0.5])
def test_infinite_objectives_preserve_feasibility(evaluate, penalty):
    stage, run = evaluate
    fitness = [-float("inf"), float("inf")]
    expected = -1.0 if penalty == 0 and stage in ("worker", "problem", "terminal") else penalty
    assert run(fitness, penalty) == (fitness, expected)
