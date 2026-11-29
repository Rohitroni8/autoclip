"""Silence removal inside a clip: dead air between words is cut out.

A talking-head clip loses most of its pace in the pauses: a breath before an
answer, a half-second searching for a word. Cutting them is what an editor does
first, and what viewers of a short expect.

This module decides *what* to cut; :mod:`.export` does the cutting in the same
single ffmpeg pass that crops and captions the clip. Nothing is re-encoded in
between, so tightening costs no extra render and no quality.

How a cut is chosen:

1. A gap between two consecutive words (or between the clip's edge and its
   first or last word) longer than ``min_gap_s`` is a candidate.
2. ``pad_s`` of audio is kept on each side, so the cut never clips the end of a
   word or the attack of the next one.
3. Only the part of the candidate where the audio is actually quiet (ffmpeg's
   ``silencedetect``, already run for the whole source during prepare) is cut.
   A gap the transcript shows as empty but that holds a laugh, a breath or
   music is left alone.

Word timings are then remapped onto the tightened timeline *before* captions
are timed, so captions stay locked to the speech: jump cuts never land after
captions are placed.
"""

from __future__ import annotations

import bisect
import json
import logging
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Protocol

from ..config import TightenSettings
from .transcript import Word

log = logging.getLogger(__name__)

#: A cut shorter than this isn't worth a join: it saves nothing visible and adds
#: a possible click or jump.
MIN_CUT_S = 0.12


class _Interval(Protocol):
    """Anything with a start and an end in seconds (a silence, a cut)."""

    @property
    def start(self) -> float: ...

    @property
    def end(self) -> float: ...


@dataclass(frozen=True)
class Cut:
    """A stretch of the source removed from the clip, in absolute source seconds."""

    start: float
    end: float

    @property
    def duration(self) -> float:
        return self.end - self.start


@dataclass(frozen=True)
class TightenPlan:
    """The cuts for one clip, and how they move every later moment earlier.

    Times are absolute source seconds. ``map_time`` gives where a source moment
    lands on the tightened timeline, still counted from the source's zero so
    callers can keep subtracting the clip start as before.
    """

    start_s: float
    end_s: float
    cuts: tuple[Cut, ...] = ()

    @property
    def removed_s(self) -> float:
        return sum(c.duration for c in self.cuts)

    @property
    def duration_s(self) -> float:
        """Length of the tightened clip."""
        return self.end_s - self.start_s - self.removed_s

    @property
    def kept(self) -> list[tuple[float, float]]:
        """The stretches that stay, in order, in absolute source seconds."""
        ranges: list[tuple[float, float]] = []
        cursor = self.start_s
        for cut in self.cuts:
            if cut.start > cursor:
                ranges.append((cursor, cut.start))
            cursor = cut.end
        if cursor < self.end_s:
            ranges.append((cursor, self.end_s))
        return ranges

    def map_time(self, t: float) -> float:
        """Where source time ``t`` lands once the cuts are removed.

        A moment inside a cut lands on the join, where the cut was.
        """
        shift = 0.0
        for cut in self.cuts:
            if t >= cut.end:
                shift += cut.duration
            elif t > cut.start:
                shift += t - cut.start
                break
            else:
                break
        return t - shift


def plan_cuts(
    words: Sequence[Word],
    silences: Sequence[_Interval],
    *,
    start_s: float,
    end_s: float,
    min_gap_s: float = 0.40,
    pad_s: float = 0.08,
) -> TightenPlan:
    """Choose the cuts for a clip spanning ``start_s``-``end_s`` of the source.

    Preconditions:
        words are the clip's words in order, in absolute source seconds;
        silences are quiet spans of the source, in absolute seconds.
    """
    if end_s <= start_s:
        return TightenPlan(start_s, end_s)

    inside = [w for w in words if w.end > start_s and w.start < end_s]
    # The candidate gaps: before the first word, between words, after the last.
    edges = [start_s] + [x for w in inside for x in (w.start, w.end)] + [end_s]
    gaps: list[tuple[float, float, bool, bool]] = []  # start, end, pad left, pad right
    for i in range(0, len(edges), 2):
        left, right = edges[i], edges[i + 1]
        # No padding against the clip's own edges: there is no word to protect.
        gaps.append((left, right, i > 0, i + 2 < len(edges)))

    quiet = sorted((max(start_s, s.start), min(end_s, s.end)) for s in silences)
    quiet = [(a, b) for a, b in quiet if b > a]
    quiet_starts = [a for a, _ in quiet]

    cuts: list[Cut] = []
    for left, right, pad_left, pad_right in gaps:
        if right - left <= min_gap_s:
            continue
        lo = left + (pad_s if pad_left else 0.0)
        hi = right - (pad_s if pad_right else 0.0)
        if hi - lo < MIN_CUT_S:
            continue
        # Cut only where the audio is quiet.
        first = max(0, bisect.bisect_right(quiet_starts, lo) - 1)
        for q_start, q_end in quiet[first:]:
            if q_start >= hi:
                break
            a, b = max(lo, q_start), min(hi, q_end)
            if b - a >= MIN_CUT_S:
                cuts.append(Cut(round(a, 4), round(b, 4)))

    return TightenPlan(start_s, end_s, tuple(cuts))


def remap_words(words: Sequence[Word], plan: TightenPlan) -> list[Word]:
    """The words with their timings moved onto the tightened timeline."""
    if not plan.cuts:
        return list(words)
    return [replace(w, start=plan.map_time(w.start), end=plan.map_time(w.end)) for w in words]


def load_silences(path: Path) -> list[Cut]:
    """The quiet spans prepare saved for the whole source (``silences.json``).

    Missing or unreadable means no known quiet spans, so nothing gets cut:
    without them a pause can't be told from a laugh or music.
    """
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return [Cut(float(item["start"]), float(item["end"])) for item in raw]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        log.info("No silence data at %s (%s); nothing will be cut.", path, exc)
        return []


def plan_for_clip(
    words: Sequence[Word],
    silences: Sequence[_Interval],
    *,
    start_s: float,
    end_s: float,
    settings: TightenSettings,
) -> TightenPlan | None:
    """The cuts for one clip under the user's settings, or None when switched off."""
    if not settings.enabled:
        return None
    return plan_cuts(
        words,
        silences,
        start_s=start_s,
        end_s=end_s,
        min_gap_s=settings.min_gap_s,
        pad_s=settings.pad_s,
    )
