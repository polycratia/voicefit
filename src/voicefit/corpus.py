"""Measure a corpus against its own profile, text by text.

A profile is only as good as the corpus behind it: three handbooks and a
changelog average into a voice nobody writes in, and the averages cannot say
so, because they read like a measurement either way. This module builds the
profile of a whole corpus, measures every text of it against that profile and
reports which texts sit off it, so a target can be narrowed before anything is
rewritten against it.

Every text keeps the full per-axis distance that judged it, read with the same
scales and the same tolerance as any other comparison, so an outlier can be
read axis by axis instead of ranked by one number.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from voicefit.distance import (
    DEFAULT_TOLERANCE,
    AxisDeviation,
    ProfileDistance,
    compare_profiles,
)
from voicefit.profile import SCHEMA_VERSION, StyleProfile, build_profile

__all__ = ["CorpusAudit", "CorpusMember", "audit_corpus"]


def _labels(count: int, labels: Sequence[str] | None) -> list[str]:
    if labels is None:
        return [f"text {index + 1}" for index in range(count)]
    if isinstance(labels, str):
        raise TypeError("labels expects one name per text, not a single string")
    names = [str(label) for label in labels]
    if len(names) != count:
        raise ValueError(f"got {len(names)} labels for {count} texts")
    return names


@dataclass(frozen=True, kw_only=True)
class CorpusMember:
    """One text of a corpus, measured against the profile of the whole."""

    index: int
    label: str
    distance: ProfileDistance

    @property
    def sample(self) -> StyleProfile:
        return self.distance.sample

    @property
    def on_profile(self) -> bool:
        return self.distance.matches

    @property
    def off_profile(self) -> tuple[AxisDeviation, ...]:
        return self.distance.off_profile

    @property
    def max_deviation(self) -> float:
        return self.distance.max_deviation

    @property
    def worst(self) -> AxisDeviation:
        return self.distance.worst

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "label": self.label,
            "on_profile": self.on_profile,
            "max_deviation": self.max_deviation,
            "worst_axis": self.worst.axis,
            "off_profile": [axis.axis for axis in self.off_profile],
            "distance": self.distance.to_dict(),
        }


@dataclass(frozen=True, kw_only=True)
class CorpusAudit:
    """How each text of a corpus sits against the profile of the whole."""

    profile: StyleProfile
    tolerance: float
    members: tuple[CorpusMember, ...]

    def member(self, label: str) -> CorpusMember:
        for member in self.members:
            if member.label == label:
                return member
        raise KeyError(label)

    @property
    def outliers(self) -> tuple[CorpusMember, ...]:
        return tuple(member for member in self.members if not member.on_profile)

    @property
    def consistent(self) -> bool:
        return not self.outliers

    @property
    def worst(self) -> CorpusMember:
        return max(self.members, key=lambda member: member.max_deviation)

    @property
    def max_deviation(self) -> float:
        return self.worst.max_deviation

    def report(self) -> str:
        """Render one line per text, with the axis that moved furthest."""
        lines = [f"{'text':<28}{'dev':>8}  {'flag':<6}worst axis"]
        for member in self.members:
            flag = "ok" if member.on_profile else "off"
            lines.append(
                f"{member.label:<28}{member.worst.deviation:>+8.2f}  "
                f"{flag:<6}{member.worst.axis}"
            )
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "tolerance": self.tolerance,
            "consistent": self.consistent,
            "text_count": len(self.members),
            "max_deviation": self.max_deviation,
            "outliers": [member.label for member in self.outliers],
            "profile": self.profile.to_dict(),
            "members": [member.to_dict() for member in self.members],
        }

    def to_json(self, *, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)


def audit_corpus(
    texts: Iterable[str],
    *,
    labels: Sequence[str] | None = None,
    hedges: Iterable[str] | None = None,
    tolerance: float = DEFAULT_TOLERANCE,
    scales: Mapping[str, float] | None = None,
) -> CorpusAudit:
    """Measure every text of a corpus against the profile of the whole corpus.

    ``labels`` names the texts in the report and defaults to their position,
    ``hedges`` is the hedge list every profile is built with, and ``tolerance``
    and ``scales`` are read as in
    :func:`~voicefit.distance.compare_profiles`. A text that cannot be measured
    on its own raises ``ValueError`` naming it, so an audit never quietly drops
    a row.
    """
    if isinstance(texts, str):
        raise TypeError("audit_corpus expects an iterable of texts, not a single string")

    corpus = list(texts)
    names = _labels(len(corpus), labels)
    hedge_list = None if hedges is None else list(hedges)
    profile = build_profile(corpus, hedges=hedge_list)

    members: list[CorpusMember] = []
    for index, (label, text) in enumerate(zip(names, corpus)):
        try:
            sample = build_profile([text], hedges=hedge_list)
        except ValueError as error:
            raise ValueError(
                f"{label} cannot be measured on its own: {error}"
            ) from error
        members.append(
            CorpusMember(
                index=index,
                label=label,
                distance=compare_profiles(
                    sample, profile, tolerance=tolerance, scales=scales
                ),
            )
        )
    return CorpusAudit(
        profile=profile, tolerance=float(tolerance), members=tuple(members)
    )
