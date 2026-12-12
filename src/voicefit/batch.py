"""Rewrite a run of texts through one model, under one shared window.

One call of :func:`~voicefit.rewrite.rewrite` knows nothing about the call
before it. Three texts can each pass every check on their own and still arrive
as one template, because each of them was judged against an empty history.
This module runs the loop over a run of texts in order, through a single
:class:`~voicefit.memory.OutputMemory`, so every accepted output narrows the
shapes left for the texts that follow it.

Each text keeps the full :class:`~voicefit.rewrite.RewriteResult` that judged
it, and a refused text is reported with its failures and its original text, so
a run never quietly replaces a text with a rewrite that did not pass.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from voicefit.memory import OutputMemory, profile_key
from voicefit.profile import SCHEMA_VERSION, StyleProfile
from voicefit.rewrite import Model, RewriteConstraints, RewriteResult, rewrite

__all__ = ["BatchMember", "BatchRewrite", "rewrite_many"]


def _labels(count: int, labels: Sequence[str] | None) -> list[str]:
    if labels is None:
        return [f"text {index + 1}" for index in range(count)]
    if isinstance(labels, str):
        raise TypeError("labels expects one name per text, not a single string")
    names = [str(label) for label in labels]
    if len(names) != count:
        raise ValueError(f"got {len(names)} labels for {count} texts")
    return names


def _key_name(profile: StyleProfile, key: str | StyleProfile | None) -> str:
    if key is None:
        return profile_key(profile)
    if isinstance(key, StyleProfile):
        return profile_key(key)
    return key


@dataclass(frozen=True, kw_only=True)
class BatchMember:
    """One text of a run, with the rewrite loop that judged it."""

    index: int
    label: str
    result: RewriteResult

    @property
    def accepted(self) -> bool:
        return self.result.accepted

    @property
    def text(self) -> str:
        return self.result.text

    @property
    def source(self) -> str:
        return self.result.source

    @property
    def failures(self) -> tuple[str, ...]:
        return self.result.failures

    @property
    def attempt_count(self) -> int:
        return len(self.result.attempts)

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "label": self.label,
            "accepted": self.accepted,
            "attempt_count": self.attempt_count,
            "failures": list(self.failures),
            "text": self.text,
            "result": self.result.to_dict(),
        }


@dataclass(frozen=True, kw_only=True)
class BatchRewrite:
    """How a run of texts came through the loop, and the window it left."""

    profile: StyleProfile
    key: str
    memory: OutputMemory
    members: tuple[BatchMember, ...]

    def member(self, label: str) -> BatchMember:
        for member in self.members:
            if member.label == label:
                return member
        raise KeyError(label)

    @property
    def texts(self) -> tuple[str, ...]:
        """What a caller should use: the rewrite where it passed, else the source."""
        return tuple(member.text for member in self.members)

    @property
    def refused(self) -> tuple[BatchMember, ...]:
        return tuple(member for member in self.members if not member.accepted)

    @property
    def accepted(self) -> bool:
        return not self.refused

    @property
    def accepted_count(self) -> int:
        return sum(1 for member in self.members if member.accepted)

    @property
    def attempt_count(self) -> int:
        return sum(member.attempt_count for member in self.members)

    def report(self) -> str:
        """Render one line per text, then how many rewrites were accepted."""
        lines = [f"{'text':<28}{'tries':>6}  {'flag':<6}first failure"]
        for member in self.members:
            flag = "ok" if member.accepted else "off"
            failure = member.failures[0] if member.failures else ""
            lines.append(
                f"{member.label:<28}{member.attempt_count:>6}  {flag:<6}{failure}"
            )
        lines.append(
            f"result: {self.accepted_count} of {len(self.members)} rewrites accepted"
        )
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "key": self.key,
            "accepted": self.accepted,
            "text_count": len(self.members),
            "accepted_count": self.accepted_count,
            "attempt_count": self.attempt_count,
            "refused": [member.label for member in self.refused],
            "profile": self.profile.to_dict(),
            "memory": self.memory.to_dict(),
            "members": [member.to_dict() for member in self.members],
        }

    def to_json(self, *, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)


def rewrite_many(
    texts: Iterable[str],
    profile: StyleProfile,
    model: Model,
    *,
    labels: Sequence[str] | None = None,
    constraints: RewriteConstraints | None = None,
    memory: OutputMemory | None = None,
    key: str | StyleProfile | None = None,
) -> BatchRewrite:
    """Run the rewrite loop over a run of texts, through one shared window.

    The texts are rewritten in the order they are given, and an accepted output
    enters the window before the next text is rewritten, so the openings and
    endings already used are named in the next instruction and refused if they
    come back. ``memory`` carries a window that already exists; without one the
    run gets a fresh window, kept on ``BatchRewrite.memory`` so it can be
    stored for the next run. ``labels`` names the texts in the report and
    defaults to their position, and ``key`` and ``constraints`` are read as in
    :func:`~voicefit.rewrite.rewrite`.
    """
    if isinstance(texts, str):
        raise TypeError("rewrite_many expects an iterable of texts, not a single string")

    corpus = list(texts)
    if not corpus:
        raise ValueError("rewrite_many needs at least one text")
    names = _labels(len(corpus), labels)
    window = memory if memory is not None else OutputMemory()

    members: list[BatchMember] = []
    for index, (label, text) in enumerate(zip(names, corpus)):
        members.append(
            BatchMember(
                index=index,
                label=label,
                result=rewrite(
                    text,
                    profile,
                    model,
                    constraints=constraints,
                    memory=window,
                    key=key,
                ),
            )
        )
    return BatchRewrite(
        profile=profile,
        key=_key_name(profile, key),
        memory=window,
        members=tuple(members),
    )
