"""Caption generation — word timings to burned-in ASS subtitles.

Word grouping decides readability; ASS styling decides whether it looks like a
real short or like a subtitle track. Four presets cover the range from
attention-grabbing to professional.

Per-word animation (Bold Pop, Boxed) is done by emitting one Dialogue event per
word, each showing the whole caption group with the active word overridden.
That's how libass does word highlighting — there's no per-glyph timeline — and
it's why event counts look high relative to word counts.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import pysubs2

from .transcript import Word

log = logging.getLogger(__name__)

FONT_DIR = Path(__file__).resolve().parent.parent / "assets" / "fonts"

#: Words are grouped into caption events; more than this is hard to read at a
#: glance on a phone.
DEFAULT_MAX_WORDS = 4
#: A pause longer than this ends a caption group regardless of word count.
DEFAULT_MAX_GAP_S = 0.4

#: Reference canvas. Styles are authored against this and scaled to the real
#: output size, so a preset looks identical at 9:16, 1:1, and 16:9.
REFERENCE_HEIGHT = 1920

#: Bundled OFL font for Hindi and other Devanagari text. The preset fonts
#: (Anton, Inter) have no Devanagari, and without this libass silently falls
#: back to whatever system font it finds — on Windows, Nirmala UI.
DEVANAGARI_FONT = "Noto Sans Devanagari"
DEVANAGARI_FONT_FILES = ("NotoSansDevanagari-Regular.ttf", "NotoSansDevanagari-Bold.ttf")
#: libass sizes text by the font's ascent + descent, and Noto Sans Devanagari
#: reserves far more of that for vowel signs than Anton or Inter do, so at the
#: same size its letters come out about two thirds as tall. 1.5 brings the
#: Devanagari body (up to the headline) level with the presets' capitals:
#: cap height / (winAscent + winDescent) is 0.496 for Anton and 0.509 for
#: Inter, against 0.326 for the Devanagari body.
DEVANAGARI_SIZE_SCALE = 1.5


def _needs_devanagari_font(char: str) -> bool:
    """True for characters only the Devanagari font can draw.

    Covers the Devanagari block (dandas included), Devanagari Extended and
    Vedic Extensions, plus the zero-width joiners that shape conjuncts. Latin,
    digits and ASCII punctuation stay in the preset font, which has them; the
    Devanagari font has no Latin letters at all.
    """
    code = ord(char)
    return (
        0x0900 <= code <= 0x097F
        or 0xA8E0 <= code <= 0xA8FF
        or 0x1CD0 <= code <= 0x1CFF
        or code in (0x200C, 0x200D)
    )


def with_script_fonts(text: str, base_font: str, base_size: int | None = None) -> str:
    r"""Wrap Devanagari runs in ``\fn`` overrides so each run uses a bundled font.

    Switching per run rather than per word keeps mixed Hinglish words and
    trailing punctuation ("है?") on fonts that actually contain the glyphs.
    Given ``base_size`` (the style's font size in pixels), each run also sets
    ``\fs`` so Devanagari matches the Latin letter height; see
    :data:`DEVANAGARI_SIZE_SCALE`.
    """
    if not any(_needs_devanagari_font(c) for c in text):
        return text

    if base_size is None:
        enter = f"{{\\fn{DEVANAGARI_FONT}}}"
        leave = f"{{\\fn{base_font}}}"
    else:
        enter = f"{{\\fn{DEVANAGARI_FONT}\\fs{round(base_size * DEVANAGARI_SIZE_SCALE)}}}"
        leave = f"{{\\fn{base_font}\\fs{base_size}}}"

    parts: list[str] = []
    in_devanagari = False
    for char in text:
        needs = _needs_devanagari_font(char)
        # Spaces inside a Devanagari run don't end it.
        if needs != in_devanagari and not (in_devanagari and char == " "):
            parts.append(enter if needs else leave)
            in_devanagari = needs
        parts.append(char)
    if in_devanagari:
        parts.append(leave)
    return "".join(parts)


def hex_to_ass(colour: str, alpha: int = 0) -> pysubs2.Color:
    """Convert ``#RRGGBB`` to a pysubs2 colour.

    ASS stores colours as ``&HAABBGGRR`` — alpha first, then reversed RGB.
    pysubs2 handles the byte order; we only translate from hex.
    """
    r, g, b = _rgb(colour)
    return pysubs2.Color(r, g, b, alpha)


def _rgb(colour: str) -> tuple[int, int, int]:
    value = colour.lstrip("#")
    if len(value) != 6:
        raise ValueError(f"Expected #RRGGBB, got {colour!r}")
    return tuple(int(value[i : i + 2], 16) for i in (0, 2, 4))  # type: ignore[return-value]


def ass_colour_override(colour: str) -> str:
    r"""Format ``#RRGGBB`` as an inline ASS colour value, e.g. ``&H00E5FF&``.

    Inline ``\c`` overrides take the raw ``&HBBGGRR&`` form — reversed byte
    order and no alpha component, unlike the style-level colour fields.
    """
    r, g, b = _rgb(colour)
    return f"&H{b:02X}{g:02X}{r:02X}&"


@dataclass
class CaptionStyle:
    """A caption preset."""

    key: str
    label: str
    description: str

    font: str = "Anton"
    font_file: str = "Anton-Regular.ttf"
    #: Font size as a fraction of frame height, so presets scale across ratios.
    size_ratio: float = 0.058
    primary: str = "#FFFFFF"
    #: Colour of the currently-spoken word. None disables per-word highlighting.
    accent: str | None = "#FFE500"
    outline: str = "#000000"
    outline_width: float = 4.0
    shadow: float = 0.0
    bold: bool = True
    all_caps: bool = True
    #: Distance from the bottom of the frame, as a fraction of height.
    margin_v_ratio: float = 0.24
    max_words: int = DEFAULT_MAX_WORDS
    #: "none" | "scale" | "karaoke"
    animation: str = "scale"
    #: Percentage the active word grows to. Only used when animation is "scale".
    scale_percent: int = 118
    #: Opaque background box behind the text (ASS BorderStyle 3).
    boxed: bool = False
    box_colour: str = "#000000"
    box_alpha: int = 40

    @property
    def font_path(self) -> Path:
        return FONT_DIR / self.font_file


PRESETS: dict[str, CaptionStyle] = {
    "bold_pop": CaptionStyle(
        key="bold_pop",
        label="Bold Pop",
        description="Chunky white with a heavy outline; the spoken word grows and turns yellow.",
        font="Anton",
        font_file="Anton-Regular.ttf",
        size_ratio=0.062,
        primary="#FFFFFF",
        accent="#FFE500",
        outline_width=5.0,
        all_caps=True,
        animation="scale",
        scale_percent=118,
        max_words=4,
    ),
    "karaoke_fill": CaptionStyle(
        key="karaoke_fill",
        label="Karaoke Fill",
        description="Words fill with colour exactly as they're spoken.",
        font="Anton",
        font_file="Anton-Regular.ttf",
        size_ratio=0.058,
        primary="#FFFFFF",
        accent="#31E981",
        outline_width=4.0,
        all_caps=True,
        animation="karaoke",
        max_words=5,
    ),
    "clean_lower": CaptionStyle(
        key="clean_lower",
        label="Clean Lower",
        description="Minimal lower third, no animation. For talks and professional cuts.",
        font="Inter",
        font_file="Inter-Variable.ttf",
        size_ratio=0.034,
        primary="#FFFFFF",
        accent=None,
        outline_width=2.0,
        shadow=1.0,
        bold=False,
        all_caps=False,
        margin_v_ratio=0.10,
        animation="none",
        max_words=8,
    ),
    "boxed": CaptionStyle(
        key="boxed",
        label="Boxed",
        description="High-contrast text on a solid block. Readable on any footage.",
        font="Anton",
        font_file="Anton-Regular.ttf",
        size_ratio=0.052,
        primary="#FFFFFF",
        accent="#FF4D4D",
        outline_width=0.0,
        all_caps=True,
        animation="scale",
        scale_percent=112,
        max_words=4,
        boxed=True,
        box_colour="#000000",
        box_alpha=30,
    ),
}

DEFAULT_STYLE = "bold_pop"


def get_style(key: str) -> CaptionStyle:
    style = PRESETS.get(key)
    if style is None:
        raise ValueError(f"Unknown caption style {key!r}. Available: {', '.join(PRESETS)}")
    return style


# --------------------------------------------------------------------------
# Grouping
# --------------------------------------------------------------------------


@dataclass
class CaptionGroup:
    words: list[Word] = field(default_factory=list)

    @property
    def start(self) -> float:
        return self.words[0].start if self.words else 0.0

    @property
    def end(self) -> float:
        return self.words[-1].end if self.words else 0.0

    @property
    def text(self) -> str:
        return " ".join(w.text.strip() for w in self.words)


def group_words(
    words: list[Word],
    *,
    max_words: int = DEFAULT_MAX_WORDS,
    max_gap_s: float = DEFAULT_MAX_GAP_S,
) -> list[CaptionGroup]:
    """Split words into caption-sized groups.

    Breaks on three signals, in priority order: sentence-ending punctuation, a
    pause longer than ``max_gap_s``, and the word-count ceiling. Punctuation
    first means a caption rarely spans two sentences, which reads badly even
    when the timing is correct.
    """
    groups: list[CaptionGroup] = []
    current: list[Word] = []

    for index, word in enumerate(words):
        if current:
            gap = word.start - current[-1].end
            if gap > max_gap_s or len(current) >= max_words:
                groups.append(CaptionGroup(words=current))
                current = []

        current.append(word)

        is_last = index == len(words) - 1
        if word.ends_sentence and not is_last:
            groups.append(CaptionGroup(words=current))
            current = []

    if current:
        groups.append(CaptionGroup(words=current))

    return [g for g in groups if g.words]


# --------------------------------------------------------------------------
# ASS generation
# --------------------------------------------------------------------------

STYLE_NAME = "AutoClip"

# --------------------------------------------------------------------------
# Hook headline
# --------------------------------------------------------------------------

HEADLINE_STYLE_NAME = "Headline"
#: How long the hook headline stays up from the clip's first frame. Long
#: enough to read eight words, short enough to be gone before it covers the
#: payoff.
DEFAULT_HEADLINE_S = 2.8
#: The headline's top edge sits this far down the frame: below the platform's
#: own top bar (about the top 12%), inside the 12-25% band viewers read first.
HEADLINE_MARGIN_RATIO = 0.14
#: Text size as a fraction of frame height; a step below the captions so the
#: two don't compete.
HEADLINE_SIZE_RATIO = 0.046
#: Side margins as a fraction of frame width; long headlines wrap inside them.
HEADLINE_SIDE_RATIO = 0.08
HEADLINE_FONT = "Anton"
HEADLINE_PRIMARY = "#FFFFFF"
#: The box behind the text. A box rather than an outline keeps it readable over
#: anything, and sets it apart from the spoken captions.
HEADLINE_BOX = "#000000"
HEADLINE_BOX_ALPHA = 70
#: Fade in and out, in milliseconds.
HEADLINE_FADE_MS = (120, 200)


def headline_text(text: str) -> str:
    r"""The headline as safe, single-line ASS text, upper-cased like the captions.

    Braces and backslashes would start ASS override tags (``{\pos...}``) and a
    newline would split the event, so user-typed text can't use them.
    """
    cleaned = " ".join(text.replace("{", "(").replace("}", ")").replace("\\", "/").split())
    return cleaned.upper()


def _build_headline_style(*, height: int, width: int, scale: float) -> pysubs2.SSAStyle:
    ass_style = pysubs2.SSAStyle()
    ass_style.fontname = HEADLINE_FONT
    ass_style.fontsize = round(height * HEADLINE_SIZE_RATIO)
    ass_style.primarycolor = hex_to_ass(HEADLINE_PRIMARY)
    ass_style.secondarycolor = hex_to_ass(HEADLINE_PRIMARY)
    ass_style.outlinecolor = hex_to_ass(HEADLINE_BOX, alpha=HEADLINE_BOX_ALPHA)
    ass_style.backcolor = hex_to_ass(HEADLINE_BOX, alpha=HEADLINE_BOX_ALPHA)
    ass_style.bold = False
    # BorderStyle 3: an opaque box; ``outline`` is the box's padding.
    ass_style.borderstyle = 3
    ass_style.outline = 14 * scale
    ass_style.shadow = 0
    ass_style.alignment = pysubs2.Alignment.TOP_CENTER
    ass_style.marginv = round(height * HEADLINE_MARGIN_RATIO)
    ass_style.marginl = ass_style.marginr = round(width * HEADLINE_SIDE_RATIO)
    return ass_style


def _headline_event(text: str, duration_s: float, *, size: int) -> pysubs2.SSAEvent:
    fade_in, fade_out = HEADLINE_FADE_MS
    # Devanagari runs switch to the bundled Noto font, as the captions do:
    # Anton has no Devanagari, and libass would otherwise fall back to a
    # system font.
    rendered = with_script_fonts(headline_text(text), HEADLINE_FONT, size)
    return pysubs2.SSAEvent(
        start=0,
        end=pysubs2.make_time(s=duration_s),
        text=f"{{\\fad({fade_in},{fade_out})}}{rendered}",
        style=HEADLINE_STYLE_NAME,
    )


def build_ass(
    words: list[Word],
    style: CaptionStyle,
    *,
    width: int,
    height: int,
    time_offset_s: float = 0.0,
    headline: str = "",
    headline_s: float = DEFAULT_HEADLINE_S,
) -> pysubs2.SSAFile:
    """Build an ASS subtitle file for a clip.

    ``time_offset_s`` is subtracted from every timestamp, so absolute transcript
    times become clip-relative ones. A non-empty ``headline`` is shown at the
    top of the frame for the first ``headline_s`` seconds, in the same file, so
    the render stays a single ``ass`` filter.

    Preconditions:
        words are in chronological order and carry start/end timings.
    """
    subs = pysubs2.SSAFile()
    subs.info["PlayResX"] = str(width)
    subs.info["PlayResY"] = str(height)
    subs.info["ScaledBorderAndShadow"] = "yes"
    subs.info["WrapStyle"] = "0"

    scale = height / REFERENCE_HEIGHT
    subs.styles[STYLE_NAME] = _build_ass_style(style, height=height, scale=scale)

    groups = group_words(words, max_words=style.max_words)
    size = int(subs.styles[STYLE_NAME].fontsize)

    for group in groups:
        if style.animation == "karaoke":
            subs.events.append(_karaoke_event(group, style, time_offset_s, size=size))
        elif style.animation == "scale" and style.accent:
            subs.events.extend(_per_word_events(group, style, time_offset_s, size=size))
        else:
            subs.events.append(_static_event(group, style, time_offset_s, size=size))

    if headline_text(headline) and headline_s > 0:
        subs.styles[HEADLINE_STYLE_NAME] = _build_headline_style(
            height=height, width=width, scale=scale
        )
        subs.events.append(
            _headline_event(headline, headline_s, size=round(height * HEADLINE_SIZE_RATIO))
        )

    return subs


def _build_ass_style(style: CaptionStyle, *, height: int, scale: float) -> pysubs2.SSAStyle:
    ass_style = pysubs2.SSAStyle()
    ass_style.fontname = style.font
    ass_style.fontsize = round(height * style.size_ratio)
    ass_style.primarycolor = hex_to_ass(style.primary)
    ass_style.secondarycolor = hex_to_ass(style.accent or style.primary)
    ass_style.outlinecolor = hex_to_ass(style.outline)
    ass_style.backcolor = hex_to_ass(style.box_colour, alpha=style.box_alpha)
    ass_style.bold = style.bold
    ass_style.outline = style.outline_width * scale
    ass_style.shadow = style.shadow * scale
    # BorderStyle 3 draws an opaque box using backcolor instead of an outline.
    ass_style.borderstyle = 3 if style.boxed else 1
    ass_style.alignment = pysubs2.Alignment.BOTTOM_CENTER
    ass_style.marginv = round(height * style.margin_v_ratio)
    ass_style.marginl = ass_style.marginr = round(height * 0.03)
    return ass_style


def _text_of(word: Word, style: CaptionStyle, size: int | None = None) -> str:
    text = word.text.strip()
    if style.all_caps:
        text = text.upper()
    return with_script_fonts(text, style.font, size)


def _event(start_s: float, end_s: float, text: str, offset: float) -> pysubs2.SSAEvent:
    return pysubs2.SSAEvent(
        start=pysubs2.make_time(s=max(0.0, start_s - offset)),
        end=pysubs2.make_time(s=max(0.0, end_s - offset)),
        text=text,
        style=STYLE_NAME,
    )


def _static_event(
    group: CaptionGroup, style: CaptionStyle, offset: float, *, size: int | None = None
) -> pysubs2.SSAEvent:
    text = " ".join(_text_of(w, style, size) for w in group.words)
    return _event(group.start, group.end, text, offset)


def _karaoke_event(
    group: CaptionGroup, style: CaptionStyle, offset: float, *, size: int | None = None
) -> pysubs2.SSAEvent:
    r"""Build a ``\kf`` karaoke line.

    ``\kf`` sweeps the fill across each word over its own duration; durations
    are in centiseconds, which is the unit ASS karaoke tags use.
    """
    parts: list[str] = []
    for index, word in enumerate(group.words):
        duration_cs = max(1, round(word.duration * 100))
        # Roll the inter-word gap into the preceding word so the sweep stays
        # locked to the audio instead of drifting late across the line.
        if index + 1 < len(group.words):
            gap = group.words[index + 1].start - word.end
            if 0 < gap < 0.5:
                duration_cs += round(gap * 100)
        parts.append(f"{{\\kf{duration_cs}}}{_text_of(word, style, size)}")

    return _event(group.start, group.end, " ".join(parts), offset)


def _per_word_events(
    group: CaptionGroup, style: CaptionStyle, offset: float, *, size: int | None = None
) -> list[pysubs2.SSAEvent]:
    """Emit one event per word, highlighting the active one.

    Every event renders the full group so the line stays stable on screen; only
    the emphasised word changes between them.
    """
    accent_tag = f"\\c{ass_colour_override(style.accent or style.primary)}"
    scale = style.scale_percent
    events: list[pysubs2.SSAEvent] = []

    for active, word in enumerate(group.words):
        rendered: list[str] = []
        for index, other in enumerate(group.words):
            text = _text_of(other, style, size)
            if index == active:
                rendered.append(f"{{{accent_tag}\\fscx{scale}\\fscy{scale}}}{text}{{\\r}}")
            else:
                rendered.append(text)

        # Hold the last word until the group ends so the caption doesn't blink
        # out early when a word's measured end precedes the next word's start.
        end = word.end if active + 1 < len(group.words) else group.end
        next_start = group.words[active + 1].start if active + 1 < len(group.words) else end
        events.append(_event(word.start, max(end, next_start), " ".join(rendered), offset))

    return events


def write_ass(
    path: Path,
    words: list[Word],
    style: CaptionStyle,
    *,
    width: int,
    height: int,
    time_offset_s: float = 0.0,
    headline: str = "",
    headline_s: float = DEFAULT_HEADLINE_S,
) -> Path:
    """Render captions (and the hook headline, if any) to an .ass file."""
    subs = build_ass(
        words,
        style,
        width=width,
        height=height,
        time_offset_s=time_offset_s,
        headline=headline,
        headline_s=headline_s,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    subs.save(str(path), encoding="utf-8")
    return path


def write_srt(path: Path, words: list[Word], *, time_offset_s: float = 0.0) -> Path:
    """Write a plain .srt sidecar — for platforms that want an upload-time file."""
    subs = pysubs2.SSAFile()
    for group in group_words(words, max_words=8):
        subs.events.append(
            pysubs2.SSAEvent(
                start=pysubs2.make_time(s=max(0.0, group.start - time_offset_s)),
                end=pysubs2.make_time(s=max(0.0, group.end - time_offset_s)),
                text=group.text,
            )
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    subs.save(str(path), encoding="utf-8", format_="srt")
    return path
