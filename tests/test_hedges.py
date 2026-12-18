from __future__ import annotations

import json

import pytest

from voicefit import (
    DEFAULT_HEDGE_LIST,
    StyleProfile,
    build_profile,
    compare_profiles,
    compare_text,
    normalize_hedges,
    resolve_hedges,
)


def test_a_profile_records_the_hedge_list_it_was_measured_with():
    assert build_profile(["It shipped fine."]).hedges == DEFAULT_HEDGE_LIST
    profile = build_profile(["It shipped fine."], hedges=["Fine", "fine", " sort  of "])
    assert profile.hedges == ("fine", "sort of")


def test_the_hedge_list_survives_a_json_round_trip():
    profile = build_profile(["It shipped fine."], hedges=["fine"])
    payload = profile.to_json()
    assert json.loads(payload)["hedges"] == ["fine"]
    assert StyleProfile.from_json(payload) == profile


def test_a_profile_without_a_hedge_list_reads_as_the_default():
    data = build_profile(["It shipped fine."], hedges=["fine"]).to_dict()
    del data["hedges"]
    assert StyleProfile.from_dict(data).hedges == DEFAULT_HEDGE_LIST


def test_resolve_hedges_defaults_to_the_list_of_the_profile():
    profile = build_profile(["It shipped fine."], hedges=["fine"])
    assert resolve_hedges(profile) == ("fine",)
    assert resolve_hedges(profile, ["FINE"]) == ("fine",)


def test_resolve_hedges_names_the_phrases_that_differ():
    profile = build_profile(["It shipped fine."], hedges=["fine"])
    with pytest.raises(ValueError, match="hedge list") as error:
        resolve_hedges(profile, ["might"])
    assert '"might"' in str(error.value)
    assert '"fine"' in str(error.value)


def test_a_hedge_list_is_not_a_single_string():
    with pytest.raises(TypeError):
        normalize_hedges("maybe")
    with pytest.raises(TypeError):
        build_profile(["It shipped fine."], hedges="fine")


def test_a_comparison_reads_the_hedge_list_from_the_profile():
    profile = build_profile(["It shipped fine."], hedges=["fine"])
    result = compare_text("It shipped fine.", profile)
    assert result.sample.hedges == ("fine",)
    assert result.axis("hedge_rate").value == pytest.approx(1 / 3, abs=1e-6)
    assert result.axis("hedge_rate").deviation == pytest.approx(0.0)


def test_a_comparison_under_another_hedge_list_is_refused():
    profile = build_profile(["It shipped fine."], hedges=["fine"])
    with pytest.raises(ValueError, match="hedge list"):
        compare_text("It might be fine.", profile, hedges=["might"])


def test_profiles_measured_with_different_hedge_lists_are_not_compared():
    profile = build_profile(["It shipped fine."], hedges=["fine"])
    sample = build_profile(["It might ship."])
    with pytest.raises(ValueError, match="hedge list"):
        compare_profiles(sample, profile)
