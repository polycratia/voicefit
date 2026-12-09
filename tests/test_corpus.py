from __future__ import annotations

import json

import pytest

from voicefit import SCHEMA_VERSION, audit_corpus, build_profile

ONE_VOICE = [
    "The migration ran clean. No rollback was needed.",
    "The deploy went out. Nothing broke.",
    "The index rebuilt fast. Queries got better.",
]
LOUD = (
    "Honestly? Maybe it works, maybe it does not, but it might perhaps be "
    "fine, and really, who could possibly say for sure, given everything we "
    "might still be guessing about!"
)


def test_a_corpus_in_one_voice_has_no_outliers():
    audit = audit_corpus(ONE_VOICE)
    assert audit.consistent
    assert audit.outliers == ()
    assert audit.profile == build_profile(ONE_VOICE)
    assert [member.label for member in audit.members] == ["text 1", "text 2", "text 3"]
    assert [member.index for member in audit.members] == [0, 1, 2]
    assert audit.max_deviation < 1.0
    assert all(member.on_profile for member in audit.members)


def test_a_single_text_sits_exactly_on_its_own_profile():
    audit = audit_corpus([ONE_VOICE[0]])
    assert audit.consistent
    assert audit.max_deviation == pytest.approx(0.0)
    assert audit.members[0].sample == audit.profile


def test_a_text_in_another_voice_is_the_worst_outlier():
    audit = audit_corpus([*ONE_VOICE, LOUD])
    assert not audit.consistent
    assert audit.worst.label == "text 4"
    assert audit.worst.index == 3
    assert audit.worst in audit.outliers
    assert "question_share" in [axis.axis for axis in audit.worst.off_profile]
    assert audit.worst.distance.axis("question_share").direction == "above"


def test_a_wider_tolerance_accepts_the_spread():
    assert not audit_corpus([*ONE_VOICE, LOUD]).consistent
    assert audit_corpus([*ONE_VOICE, LOUD], tolerance=10.0).consistent


def test_labels_name_the_texts():
    audit = audit_corpus(ONE_VOICE, labels=["a.md", "b.md", "c.md"])
    assert [member.label for member in audit.members] == ["a.md", "b.md", "c.md"]
    assert audit.member("b.md").index == 1
    with pytest.raises(KeyError):
        audit.member("d.md")


def test_the_report_lists_every_text_and_flags_the_drift():
    audit = audit_corpus([*ONE_VOICE, LOUD])
    report = audit.report()
    for member in audit.members:
        assert member.label in report
    assert "off" in report
    assert "ok" in audit_corpus(ONE_VOICE).report()


def test_a_custom_hedge_list_is_used_for_every_text():
    audit = audit_corpus(ONE_VOICE, hedges=iter(["clean", "fast"]))
    assert audit.profile.hedge_rate > 0
    assert audit.member("text 1").distance.axis("hedge_rate").value > 0
    assert audit.member("text 3").distance.axis("hedge_rate").value > 0


def test_a_scale_override_is_applied_to_every_text():
    audit = audit_corpus([*ONE_VOICE, LOUD], scales={"hedge_rate": 1.0})
    for member in audit.members:
        assert member.distance.axis("hedge_rate").scale == pytest.approx(1.0)


def test_an_audit_serialises_to_json():
    audit = audit_corpus([*ONE_VOICE, LOUD])
    payload = json.loads(audit.to_json())
    assert payload["schema_version"] == SCHEMA_VERSION
    assert payload["consistent"] is False
    assert payload["text_count"] == 4
    assert payload["max_deviation"] == pytest.approx(audit.max_deviation)
    assert payload["outliers"] == [member.label for member in audit.outliers]
    assert payload["profile"]["text_count"] == 4
    assert [member["label"] for member in payload["members"]] == [
        member.label for member in audit.members
    ]
    assert payload["members"][3]["worst_axis"] == audit.members[3].worst.axis
    assert payload["members"][3]["distance"]["sample"]["sentence_count"] == 2


def test_bad_corpora_and_labels_are_rejected():
    with pytest.raises(TypeError):
        audit_corpus("One two three.")
    with pytest.raises(TypeError):
        audit_corpus(ONE_VOICE, labels="abc")
    with pytest.raises(ValueError):
        audit_corpus(ONE_VOICE, labels=["only.md"])
    with pytest.raises(ValueError):
        audit_corpus([])
    with pytest.raises(ValueError, match="text 2"):
        audit_corpus(["Alpha one. Beta two.", "..."])
