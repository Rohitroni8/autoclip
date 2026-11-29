"""Silence removal: which pauses are cut, and how times move."""

from __future__ import annotations

import json

import pytest
from autoclip.config import TightenSettings
from autoclip.pipeline import tighten
from autoclip.pipeline.tighten import Cut, TightenPlan, plan_cuts, remap_words
from autoclip.pipeline.transcript import Word


def words(*spans: tuple[float, float]) -> list[Word]:
    return [Word(text=f"w{i}", start=a, end=b) for i, (a, b) in enumerate(spans)]


def quiet(*spans: tuple[float, float]) -> list[Cut]:
    return [Cut(a, b) for a, b in spans]


class TestPlanCuts:
    def test_cuts_a_silent_pause_keeping_padding(self) -> None:
        plan = plan_cuts(
            words((10.0, 10.5), (11.5, 12.0)), quiet((10.5, 11.5)), start_s=10.0, end_s=12.0
        )
        assert plan.cuts == (Cut(10.58, 11.42),)

    def test_short_pauses_stay(self) -> None:
        plan = plan_cuts(
            words((10.0, 10.5), (10.8, 11.2)), quiet((10.5, 10.8)), start_s=10.0, end_s=11.2
        )
        assert plan.cuts == ()

    def test_a_pause_that_isnt_quiet_stays(self) -> None:
        # The transcript shows a gap, but the audio has a laugh in it.
        plan = plan_cuts(words((10.0, 10.5), (11.5, 12.0)), [], start_s=10.0, end_s=12.0)
        assert plan.cuts == ()

    def test_only_the_quiet_part_of_a_pause_is_cut(self) -> None:
        # A breath at 10.6-10.9; quiet only from 10.9.
        plan = plan_cuts(
            words((10.0, 10.5), (11.5, 12.0)), quiet((10.9, 11.5)), start_s=10.0, end_s=12.0
        )
        assert plan.cuts == (Cut(10.9, 11.42),)

    def test_dead_air_at_the_clip_edges_is_cut_without_padding(self) -> None:
        plan = plan_cuts(
            words((11.0, 12.0)), quiet((10.0, 11.0), (12.0, 13.0)), start_s=10.0, end_s=13.0
        )
        assert plan.cuts == (Cut(10.0, 10.92), Cut(12.08, 13.0))

    def test_tiny_quiet_slivers_arent_cut(self) -> None:
        plan = plan_cuts(
            words((10.0, 10.5), (11.5, 12.0)),
            quiet((10.6, 10.65), (11.0, 11.05)),
            start_s=10.0,
            end_s=12.0,
        )
        assert plan.cuts == ()

    def test_settings_change_the_threshold_and_padding(self) -> None:
        spoken = words((10.0, 10.5), (11.0, 11.5))
        silent = quiet((10.5, 11.0))
        assert plan_cuts(spoken, silent, start_s=10.0, end_s=11.5).cuts == (Cut(10.58, 10.92),)
        assert plan_cuts(spoken, silent, start_s=10.0, end_s=11.5, min_gap_s=0.6).cuts == ()
        assert plan_cuts(spoken, silent, start_s=10.0, end_s=11.5, pad_s=0.0).cuts == (
            Cut(10.5, 11.0),
        )

    def test_words_outside_the_clip_are_ignored(self) -> None:
        plan = plan_cuts(
            words((5.0, 6.0), (10.0, 10.5), (11.5, 12.0), (20.0, 21.0)),
            quiet((10.5, 11.5)),
            start_s=10.0,
            end_s=12.0,
        )
        assert plan.cuts == (Cut(10.58, 11.42),)

    def test_an_empty_or_inverted_clip_has_no_cuts(self) -> None:
        assert plan_cuts([], quiet((0.0, 5.0)), start_s=5.0, end_s=5.0).cuts == ()

    def test_cuts_never_touch_a_word(self) -> None:
        spoken = words((10.0, 10.5), (11.5, 12.4), (13.6, 14.0), (14.2, 15.0))
        plan = plan_cuts(spoken, quiet((10.0, 16.0)), start_s=10.0, end_s=16.0)
        for cut in plan.cuts:
            for w in spoken:
                assert cut.end <= w.start or cut.start >= w.end


class TestPlan:
    plan = TightenPlan(10.0, 20.0, (Cut(12.0, 13.0), Cut(15.0, 15.5)))

    def test_durations(self) -> None:
        assert self.plan.removed_s == pytest.approx(1.5)
        assert self.plan.duration_s == pytest.approx(8.5)

    def test_kept_ranges(self) -> None:
        assert self.plan.kept == [(10.0, 12.0), (13.0, 15.0), (15.5, 20.0)]

    def test_kept_ranges_with_a_cut_at_each_edge(self) -> None:
        plan = TightenPlan(10.0, 20.0, (Cut(10.0, 11.0), Cut(19.0, 20.0)))
        assert plan.kept == [(11.0, 19.0)]

    @pytest.mark.parametrize(
        ("t", "expected"),
        [(10.0, 10.0), (11.9, 11.9), (13.0, 12.0), (14.0, 13.0), (16.0, 14.5), (20.0, 18.5)],
    )
    def test_map_time(self, t: float, expected: float) -> None:
        assert self.plan.map_time(t) == pytest.approx(expected)

    def test_a_moment_inside_a_cut_lands_on_the_join(self) -> None:
        assert self.plan.map_time(12.5) == pytest.approx(12.0)

    def test_remap_words_keeps_durations(self) -> None:
        spoken = words((11.0, 11.8), (13.2, 14.0), (16.0, 17.0))
        moved = remap_words(spoken, self.plan)
        assert [(w.start, w.end) for w in moved] == [
            pytest.approx((11.0, 11.8)),
            pytest.approx((12.2, 13.0)),
            pytest.approx((14.5, 15.5)),
        ]
        assert [w.text for w in moved] == [w.text for w in spoken]

    def test_no_cuts_no_change(self) -> None:
        spoken = words((11.0, 11.8))
        assert remap_words(spoken, TightenPlan(10.0, 20.0)) == spoken


class TestSettingsAndSilences:
    def test_switched_off_gives_no_plan(self) -> None:
        plan = tighten.plan_for_clip(
            words((10.0, 10.5), (11.5, 12.0)),
            quiet((10.5, 11.5)),
            start_s=10.0,
            end_s=12.0,
            settings=TightenSettings(enabled=False),
        )
        assert plan is None

    def test_settings_are_applied(self) -> None:
        plan = tighten.plan_for_clip(
            words((10.0, 10.5), (11.5, 12.0)),
            quiet((10.5, 11.5)),
            start_s=10.0,
            end_s=12.0,
            settings=TightenSettings(pad_s=0.0),
        )
        assert plan is not None and plan.cuts == (Cut(10.5, 11.5),)

    def test_load_silences(self, tmp_path) -> None:
        path = tmp_path / "silences.json"
        path.write_text(json.dumps([{"start": 1.0, "end": 2.5}]), encoding="utf-8")
        assert tighten.load_silences(path) == [Cut(1.0, 2.5)]

    def test_missing_or_broken_silences_mean_no_cuts(self, tmp_path) -> None:
        assert tighten.load_silences(tmp_path / "missing.json") == []
        broken = tmp_path / "broken.json"
        broken.write_text("not json", encoding="utf-8")
        assert tighten.load_silences(broken) == []


# --------------------------------------------------------------------------
# Export filtergraph
# --------------------------------------------------------------------------

from pathlib import Path  # noqa: E402

from autoclip.config import ExportSettings  # noqa: E402
from autoclip.pipeline import captions, export  # noqa: E402
from autoclip.pipeline.reframe.croppath import (  # noqa: E402
    CropKeyframe,
    CropPath,
    CropSegment,
    centre_crop,
)


def request(plan: TightenPlan | None, crop_path: CropPath | None = None) -> export.ExportRequest:
    return export.ExportRequest(
        source=Path("source.mp4"),
        destination=Path("out.mp4"),
        start_s=10.0,
        end_s=20.0,
        crop_path=crop_path or centre_crop(1920, 1080, 10.0),
        words=words((11.0, 11.8), (13.2, 14.0)),
        style=captions.get_style("bold_pop"),
        tighten=plan,
    )


class TestExportGraph:
    def test_off_and_nothing_to_cut_render_exactly_as_before(self) -> None:
        before = export.build_video_filtergraph(request(None), subtitle_name="c.ass")
        nothing = export.build_video_filtergraph(
            request(TightenPlan(10.0, 20.0)), subtitle_name="c.ass"
        )
        assert nothing == before
        assert request(TightenPlan(10.0, 20.0)).duration_s == 10.0

    def test_each_kept_stretch_is_trimmed_and_joined(self) -> None:
        plan = TightenPlan(10.0, 20.0, (Cut(12.0, 13.0), Cut(15.0, 15.5)))
        graph = export.build_video_filtergraph(request(plan), subtitle_name="c.ass")
        assert "trim=start=0.0000:end=2.0000" in graph
        assert "trim=start=3.0000:end=5.0000" in graph
        assert "trim=start=5.5000:end=10.0000" in graph
        assert "concat=n=3:v=1:a=0" in graph

    def test_a_single_kept_stretch_is_still_trimmed(self) -> None:
        plan = TightenPlan(10.0, 20.0, (Cut(10.0, 11.0),))
        graph = export.build_video_filtergraph(request(plan), subtitle_name="c.ass")
        assert "trim=start=1.0000:end=10.0000" in graph

    def test_pieces_keep_their_shots_crop(self) -> None:
        shots = CropPath(
            source_width=1920,
            source_height=1080,
            segments=[
                CropSegment(0.0, 4.0, 608, 1080, [CropKeyframe(0.0, 100, 0)]),
                CropSegment(4.0, 10.0, 608, 1080, [CropKeyframe(4.0, 900, 0)]),
            ],
        )
        plan = TightenPlan(10.0, 20.0, (Cut(13.5, 14.5),))  # straddles the shot change
        pieces = export.kept_pieces(shots.segments, request(plan).kept_relative)
        assert [(p.start_s, p.end_s, p.keyframes[0].x) for p in pieces] == [
            (0.0, 3.5, 100),
            (4.5, 10.0, 900),
        ]

    def test_audio_is_cut_at_the_same_places_with_fades_at_the_joins(self) -> None:
        plan = TightenPlan(10.0, 20.0, (Cut(12.0, 13.0),))
        graph = export.build_tightened_audio_filtergraph(request(plan), ExportSettings())
        assert "atrim=start=0.0000:end=2.0000" in graph
        assert "atrim=start=3.0000:end=10.0000" in graph
        assert graph.count("afade=t=out") == 1  # end of the first piece only
        assert graph.count("afade=t=in") == 1  # start of the second piece only
        assert "concat=n=2:v=0:a=1" in graph
        assert "loudnorm" in graph

    def test_captions_use_the_tightened_timeline(self) -> None:
        plan = TightenPlan(10.0, 20.0, (Cut(12.0, 13.0),))
        moved = request(plan).caption_words
        assert [w.start for w in moved] == [pytest.approx(11.0), pytest.approx(12.2)]
        assert request(None).caption_words[1].start == 13.2
