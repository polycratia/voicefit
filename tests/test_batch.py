"""Tests of the batch loop: one window carried across a run of texts.

The model is scripted here. It hands back the source quoted in the instruction
it was given, with or without a fixed opening sentence, so every judgement of
the run is deterministic and no provider is called.
"""

from __future__ import annotations

import json

import pytest

from voicefit import (
    OutputMemory,
    RewriteConstraints,
    SCHEMA_VERSION,
    StyleProfile,
    build_profile,
    profile_key,
    rewrite_many,
)

FIRST = (
    "The migration ran clean and needed no rollback. "
    "We bumped the client to v2.1.0."
)
SECOND = "The queue drained in 12 minutes. Notes live at https://example.com/runbook."
THIRD = "The cache warmed in 3 passes. We tagged the build ENG-421."
TEMPLATE = "Here is the summary. "
LOOSE = RewriteConstraints(tolerance=100.0)
KEY = "handbook"


class Echo:
    """A model returning the source of the instruction, behind a fixed opening."""

    def __init__(self, *, prefix: str = "") -> None:
        self._prefix = prefix
        self.instructions: list[str] = []

    def __call__(self, instruction: str) -> str:
        self.instructions.append(instruction)
        return self._prefix + instruction.split("\n\nText:\n", 1)[1]

    @property
    def calls(self) -> int:
        return len(self.instructions)


@pytest.fixture
def profile() -> StyleProfile:
    return build_profile([FIRST, SECOND, THIRD])


def test_a_run_of_texts_is_rewritten_in_order_through_one_window(profile):
    model = Echo()
    batch = rewrite_many([FIRST, SECOND, THIRD], profile, model, constraints=LOOSE)
    assert batch.accepted
    assert batch.accepted_count == 3
    assert batch.refused == ()
    assert batch.texts == (FIRST, SECOND, THIRD)
    assert [member.label for member in batch.members] == ["text 1", "text 2", "text 3"]
    assert [member.index for member in batch.members] == [0, 1, 2]
    assert batch.attempt_count == 3
    assert model.calls == 3
    assert batch.key == profile_key(profile)
    assert batch.memory.recent(profile) == (FIRST, SECOND, THIRD)


def test_a_shape_used_by_an_earlier_text_is_refused_for_the_later_ones(profile):
    model = Echo(prefix=TEMPLATE)
    batch = rewrite_many(
        [FIRST, SECOND, THIRD], profile, model, constraints=LOOSE, key=KEY
    )
    assert not batch.accepted
    assert batch.accepted_count == 1
    assert [member.label for member in batch.refused] == ["text 2", "text 3"]
    assert batch.texts == (TEMPLATE + FIRST, SECOND, THIRD)
    assert model.calls == 5
    assert batch.key == KEY
    assert batch.memory.recent(KEY) == (TEMPLATE + FIRST,)

    refused = batch.member("text 2")
    assert refused.attempt_count == 2
    assert refused.text == refused.source
    assert any("opening" in failure for failure in refused.failures)
    assert "Do not open with" in model.instructions[1]
    assert "here is the summary" in model.instructions[1]


def test_the_first_text_is_judged_against_an_empty_window(profile):
    model = Echo(prefix=TEMPLATE)
    batch = rewrite_many([FIRST], profile, model, constraints=LOOSE)
    assert batch.accepted
    assert "Do not open with" not in model.instructions[0]
    repetition = batch.member("text 1").result.attempts[0].repetition
    assert repetition is not None
    assert repetition.fresh


def test_a_window_handed_in_is_shared_and_kept(profile):
    memory = OutputMemory()
    memory.remember(TEMPLATE + "The queue drained.", KEY)
    model = Echo(prefix=TEMPLATE)
    batch = rewrite_many(
        [FIRST], profile, model, constraints=LOOSE, memory=memory, key=KEY
    )
    assert batch.memory is memory
    assert not batch.accepted
    assert batch.texts == (FIRST,)
    assert "Do not open with" in model.instructions[0]
    assert memory.recent(KEY) == (TEMPLATE + "The queue drained.",)


def test_labels_name_the_texts_and_have_to_match_their_count(profile):
    batch = rewrite_many(
        [FIRST, SECOND], profile, Echo(), labels=["one", "two"], constraints=LOOSE
    )
    assert [member.label for member in batch.members] == ["one", "two"]
    assert batch.member("two").text == SECOND
    with pytest.raises(KeyError):
        batch.member("three")
    with pytest.raises(ValueError):
        rewrite_many([FIRST, SECOND], profile, Echo(), labels=["one"])


def test_wrong_arguments_are_rejected_before_the_model_is_called(profile):
    model = Echo()
    with pytest.raises(TypeError):
        rewrite_many(FIRST, profile, model)
    with pytest.raises(TypeError):
        rewrite_many([FIRST], profile, model, labels="one")
    with pytest.raises(ValueError):
        rewrite_many([], profile, model)
    assert model.calls == 0


def test_the_report_and_the_json_name_every_text(profile):
    batch = rewrite_many(
        [FIRST, SECOND], profile, Echo(prefix=TEMPLATE), constraints=LOOSE
    )
    report = batch.report()
    assert "text 1" in report
    assert "text 2" in report
    assert "result: 1 of 2 rewrites accepted" in report

    payload = json.loads(batch.to_json())
    assert payload["schema_version"] == SCHEMA_VERSION
    assert payload["accepted"] is False
    assert payload["text_count"] == 2
    assert payload["accepted_count"] == 1
    assert payload["key"] == profile_key(profile)
    assert payload["refused"] == ["text 2"]
    assert [member["label"] for member in payload["members"]] == ["text 1", "text 2"]
    assert payload["members"][1]["result"]["accepted"] is False
    assert payload["memory"]["outputs"][profile_key(profile)] == [TEMPLATE + FIRST]


def test_the_json_can_be_written_on_one_line(profile):
    payload = rewrite_many([FIRST], profile, Echo(), constraints=LOOSE).to_json(
        indent=None
    )
    assert "\n" not in payload
    assert json.loads(payload)["accepted"] is True
