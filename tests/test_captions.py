"""Caption grouping and ASS generation."""

from __future__ import annotations

import pysubs2
import pytest
from autoclip.pipeline import captions
from autoclip.pipeline.transcript import Word


def words_from(spec: list[tuple[str, float, float]]) -> list[Word]:
    return [Word(text=t, start=s, end=e) for t, s, e in spec]


def evenly_spaced(texts: list[str], *, step: float = 0.4) -> list[Word]:
    return [
        Word(text=text, start=i * step, end=i * step + step * 0.8) for i, text in enumerate(texts)
    ]


class TestGrouping:
    def test_respects_the_word_ceiling(self) -> None:
        groups = captions.group_words(evenly_spaced([f"w{i}" for i in range(12)]), max_words=4)

        assert all(len(g.words) <= 4 for g in groups)
        assert sum(len(g.words) for g in groups) == 12

    def test_breaks_on_a_long_pause(self) -> None:
        words = words_from([("one", 0.0, 0.3), ("two", 0.3, 0.6), ("three", 2.0, 2.3)])

        groups = captions.group_words(words, max_words=10, max_gap_s=0.4)

        assert len(groups) == 2
        assert groups[1].words[0].text == "three"

    def test_breaks_after_sentence_punctuation(self) -> None:
        words = words_from([("Hello.", 0.0, 0.3), ("Next", 0.4, 0.7), ("thing", 0.8, 1.0)])

        groups = captions.group_words(words, max_words=10)

        assert len(groups) == 2
        assert groups[0].text == "Hello."

    def test_trailing_sentence_end_does_not_make_an_empty_group(self) -> None:
        words = words_from([("Hello", 0.0, 0.3), ("world.", 0.4, 0.7)])

        groups = captions.group_words(words, max_words=10)

        assert len(groups) == 1
        assert all(g.words for g in groups)

    def test_every_word_appears_exactly_once(self) -> None:
        words = evenly_spaced([f"w{i}" for i in range(37)])

        grouped = [w for g in captions.group_words(words, max_words=4) for w in g.words]

        assert [w.text for w in grouped] == [w.text for w in words]

    def test_empty_input_gives_no_groups(self) -> None:
        assert captions.group_words([]) == []

    def test_group_times_span_its_words(self) -> None:
        groups = captions.group_words(evenly_spaced(["a", "b", "c"]), max_words=3)

        assert groups[0].start == 0.0
        assert groups[0].end == pytest.approx(0.8 + 0.32, abs=0.01)


class TestColour:
    def test_hex_converts_to_rgb(self) -> None:
        colour = captions.hex_to_ass("#FFE500")

        assert (colour.r, colour.g, colour.b) == (255, 229, 0)

    def test_leading_hash_is_optional(self) -> None:
        assert captions.hex_to_ass("FFFFFF").r == 255

    def test_bad_hex_raises(self) -> None:
        with pytest.raises(ValueError):
            captions.hex_to_ass("#FFF")


class TestPresets:
    def test_all_four_presets_exist(self) -> None:
        assert set(captions.PRESETS) == {
            "bold_pop",
            "karaoke_fill",
            "clean_lower",
            "boxed",
        }

    @pytest.mark.parametrize("key", list(captions.PRESETS))
    def test_every_preset_ships_its_font(self, key: str) -> None:
        # A missing font file means libass silently substitutes, and the caption
        # looks nothing like the preview.
        assert captions.get_style(key).font_path.exists()

    def test_unknown_style_raises(self) -> None:
        with pytest.raises(ValueError, match="Unknown caption style"):
            captions.get_style("neon-explosion")


class TestAssGeneration:
    @pytest.fixture
    def words(self) -> list[Word]:
        return evenly_spaced(["the", "quick", "brown", "fox", "jumps", "over."])

    @pytest.mark.parametrize("key", list(captions.PRESETS))
    def test_every_preset_produces_events(self, key: str, words: list[Word]) -> None:
        subs = captions.build_ass(words, captions.get_style(key), width=1080, height=1920)

        assert len(subs.events) > 0
        assert captions.STYLE_NAME in subs.styles

    def test_resolution_is_recorded(self, words: list[Word]) -> None:
        subs = captions.build_ass(words, captions.get_style("bold_pop"), width=1080, height=1920)

        assert subs.info["PlayResX"] == "1080"
        assert subs.info["PlayResY"] == "1920"

    def test_font_size_scales_with_height(self, words: list[Word]) -> None:
        tall = captions.build_ass(words, captions.get_style("bold_pop"), width=1080, height=1920)
        square = captions.build_ass(words, captions.get_style("bold_pop"), width=1080, height=1080)

        assert (
            tall.styles[captions.STYLE_NAME].fontsize > square.styles[captions.STYLE_NAME].fontsize
        )

    def test_time_offset_rebases_to_clip_relative(self, words: list[Word]) -> None:
        offset = captions.build_ass(
            words,
            captions.get_style("clean_lower"),
            width=1080,
            height=1920,
            time_offset_s=100.0,
        )

        # Absolute times were 0-2.7s, so everything clamps to zero rather than
        # going negative.
        assert offset.events[0].start == 0

    def test_offset_preserves_relative_spacing(self) -> None:
        words = [Word(text=t, start=100.0 + i, end=100.5 + i) for i, t in enumerate("abc")]

        subs = captions.build_ass(
            words,
            captions.get_style("clean_lower"),
            width=1080,
            height=1920,
            time_offset_s=100.0,
        )

        assert subs.events[0].start == pytest.approx(0, abs=20)

    def test_all_caps_is_applied(self, words: list[Word]) -> None:
        subs = captions.build_ass(words, captions.get_style("bold_pop"), width=1080, height=1920)

        assert "QUICK" in " ".join(e.text for e in subs.events)

    def test_clean_lower_preserves_case(self, words: list[Word]) -> None:
        subs = captions.build_ass(words, captions.get_style("clean_lower"), width=1080, height=1920)

        assert "quick" in " ".join(e.text for e in subs.events)

    def test_karaoke_emits_kf_tags(self, words: list[Word]) -> None:
        subs = captions.build_ass(
            words, captions.get_style("karaoke_fill"), width=1080, height=1920
        )

        assert any("\\kf" in event.text for event in subs.events)

    def test_bold_pop_emits_one_event_per_word(self, words: list[Word]) -> None:
        # Per-word highlighting has no per-glyph timeline in libass, so each
        # word needs its own event showing the whole group.
        subs = captions.build_ass(words, captions.get_style("bold_pop"), width=1080, height=1920)

        assert len(subs.events) == len(words)

    def test_clean_lower_emits_one_event_per_group(self, words: list[Word]) -> None:
        style = captions.get_style("clean_lower")
        groups = captions.group_words(words, max_words=style.max_words)

        subs = captions.build_ass(words, style, width=1080, height=1920)

        assert len(subs.events) == len(groups)

    def test_boxed_uses_an_opaque_border_style(self, words: list[Word]) -> None:
        subs = captions.build_ass(words, captions.get_style("boxed"), width=1080, height=1920)

        assert subs.styles[captions.STYLE_NAME].borderstyle == 3

    def test_events_never_start_before_zero(self, words: list[Word]) -> None:
        subs = captions.build_ass(
            words,
            captions.get_style("bold_pop"),
            width=1080,
            height=1920,
            time_offset_s=1.0,
        )

        assert all(event.start >= 0 for event in subs.events)

    def test_written_file_is_valid_ass(self, words: list[Word], tmp_path) -> None:
        path = captions.write_ass(
            tmp_path / "out.ass",
            words,
            captions.get_style("bold_pop"),
            width=1080,
            height=1920,
        )

        reloaded = pysubs2.load(str(path), encoding="utf-8")

        assert len(reloaded.events) > 0

    def test_srt_sidecar_is_written(self, words: list[Word], tmp_path) -> None:
        path = captions.write_srt(tmp_path / "out.srt", words)

        assert path.exists()
        assert len(pysubs2.load(str(path), encoding="utf-8").events) > 0


class TestHeadline:
    @pytest.fixture
    def words(self) -> list[Word]:
        return evenly_spaced(["this", "is", "the", "spoken", "caption"])

    def build(self, words: list[Word], headline: str, **kwargs) -> pysubs2.SSAFile:
        style = captions.get_style("bold_pop")
        return captions.build_ass(
            words, style, width=1080, height=1920, headline=headline, **kwargs
        )

    def headline_events(self, subs: pysubs2.SSAFile) -> list[pysubs2.SSAEvent]:
        return [e for e in subs.events if e.style == captions.HEADLINE_STYLE_NAME]

    def test_adds_one_event_over_the_opening(self, words: list[Word]) -> None:
        subs = self.build(words, "He studied aviation. Watch him land this.")
        [event] = self.headline_events(subs)
        assert event.start == 0
        assert event.end == pysubs2.make_time(s=captions.DEFAULT_HEADLINE_S)
        assert "HE STUDIED AVIATION. WATCH HIM LAND THIS." in event.text
        assert r"\fad(" in event.text

    def test_sits_in_the_top_safe_area(self, words: list[Word]) -> None:
        style = self.build(words, "A headline").styles[captions.HEADLINE_STYLE_NAME]
        assert style.alignment == pysubs2.Alignment.TOP_CENTER
        # Top edge between 12% and 25% of a 1920 px frame.
        assert 0.12 * 1920 <= style.marginv <= 0.25 * 1920
        assert style.borderstyle == 3  # boxed
        assert style.fontname == "Anton"

    def test_duration_is_configurable(self, words: list[Word]) -> None:
        [event] = self.headline_events(self.build(words, "A headline", headline_s=2.5))
        assert event.end == pysubs2.make_time(s=2.5)

    def test_captions_are_unchanged(self, words: list[Word]) -> None:
        plain = captions.build_ass(words, captions.get_style("bold_pop"), width=1080, height=1920)
        with_headline = self.build(words, "A headline")
        assert [e for e in with_headline.events if e.style == captions.STYLE_NAME] == plain.events

    @pytest.mark.parametrize("empty", ["", "   ", "\n"])
    def test_no_headline_no_event(self, words: list[Word], empty: str) -> None:
        subs = self.build(words, empty)
        assert self.headline_events(subs) == []
        assert captions.HEADLINE_STYLE_NAME not in subs.styles

    def test_override_tags_in_user_text_are_neutralised(self) -> None:
        text = captions.headline_text("{\\pos(0,0)}big\nnews \\N here")
        assert "{" not in text and "}" not in text and "\\" not in text
        assert "\n" not in text
        assert text == "(/POS(0,0))BIG NEWS /N HERE"

    def test_headline_only_file_without_words(self) -> None:
        subs = self.build([], "Nobody speaks here")
        assert len(subs.events) == 1

    def test_write_ass_round_trips(self, words: list[Word], tmp_path) -> None:
        path = captions.write_ass(
            tmp_path / "c.ass",
            words,
            captions.get_style("bold_pop"),
            width=1080,
            height=1920,
            headline="Round trip",
        )
        loaded = pysubs2.load(str(path))
        assert captions.HEADLINE_STYLE_NAME in loaded.styles
        assert any("ROUND TRIP" in e.text for e in loaded.events)


class TestHeadlineScripts:
    def test_a_hindi_headline_uses_the_bundled_devanagari_font(self) -> None:
        subs = captions.build_ass(
            [],
            captions.get_style("bold_pop"),
            width=1080,
            height=1920,
            headline="जेल से निकलने का एक ही रास्ता",
        )
        [event] = [e for e in subs.events if e.style == captions.HEADLINE_STYLE_NAME]
        assert r"\fn" + captions.DEVANAGARI_FONT in event.text
        assert "जेल" in event.text

    def test_an_english_headline_has_no_font_switch(self) -> None:
        subs = captions.build_ass(
            [], captions.get_style("bold_pop"), width=1080, height=1920, headline="Plain"
        )
        [event] = subs.events
        assert r"\fn" not in event.text
