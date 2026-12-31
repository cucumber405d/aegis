from itertools import product

import pytest

from aegis.router import select_model
from aegis.types import (
    AegisError,
    Assessment,
    DataClass,
    ModelStatus,
    RouteRequest,
    TaskType,
)
from conftest import CONFIG

LOCAL = {m.id for m in CONFIG.models if m.is_local}


def active(*ids):
    return {i: ModelStatus.ACTIVE for i in ids}


def assess(difficulty, task=TaskType.CHAT):
    return Assessment(task=task, difficulty=difficulty, reason="t")


def pick(difficulty, data_class=DataClass.PUBLIC, installed=("tiny", "small"), cloud=True, **kw):
    req = RouteRequest(prompt="hi", data_class=data_class, max_cost_usd=kw.pop("max_cost", None))
    return select_model(req, assess(difficulty), CONFIG, active(*installed), cloud, **kw)


@pytest.mark.parametrize(("difficulty", "expected"), [(1, "tiny"), (2, "small"), (3, "sonnet"), (4, "opus")])
def test_public_uses_the_cheapest_sufficient_model(difficulty, expected):
    decision = pick(difficulty)
    assert decision.model == expected
    assert not decision.underpowered


# tag::invariant[]
def test_confidential_never_leaves_the_machine():
    """The central invariant, over every combination of inputs."""
    subsets = [(), ("tiny",), ("small",), ("tiny", "small", "medium")]
    for difficulty, installed, cloud, tier in product(range(1, 5), subsets, (True, False), range(1, 5)):
        try:
            d = pick(difficulty, DataClass.CONFIDENTIAL, installed, cloud, min_tier=tier)
        except AegisError:
            continue
        assert d.model in LOCAL


# end::invariant[]


def test_omitted_data_class_is_confidential():
    assert RouteRequest(prompt="x").data_class is DataClass.CONFIDENTIAL


def test_underpowered_choice_is_flagged_and_suggests_a_pull():
    d = pick(3, DataClass.CONFIDENTIAL)
    assert (d.model, d.underpowered, d.pull_suggestion) == ("small", True, "medium")


def test_no_pull_suggestion_when_the_model_is_sufficient():
    assert pick(2, DataClass.CONFIDENTIAL).pull_suggestion is None


def test_cost_limit_excludes_cloud():
    d = pick(4, max_cost=0.0)
    assert d.model == "small"
    assert ("opus", "over the cost limit") in [(r.model, r.reason) for r in d.rejected]


def test_long_input_needs_a_large_context():
    req = RouteRequest(prompt="word " * 40_000, data_class=DataClass.PUBLIC)
    assert select_model(req, assess(1), CONFIG, active("tiny"), True).model == "sonnet"


def test_candidate_gets_no_traffic():
    status = active("tiny") | {"small": ModelStatus.CANDIDATE}
    req = RouteRequest(prompt="hi")
    assert select_model(req, assess(2), CONFIG, status, False).model == "tiny"


def test_error_names_every_reason_and_a_way_out():
    with pytest.raises(AegisError, match="not installed") as exc:
        pick(1, DataClass.CONFIDENTIAL, installed=())
    assert "tiny" in exc.value.hint
