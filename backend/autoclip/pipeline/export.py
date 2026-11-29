"""Export stage — crop path plus captions plus audio normalisation to an MP4.

The whole render is a single ffmpeg pass. Per-shot crop segments are trimmed out
of the source, cropped independently, scaled to a common output size, and
concatenated in the filtergraph — which is what allows a wide two-shot and a
tight single to sit in one clip without a mid-stream frame-size change.

Silence removal (:mod:`.tighten`) rides on the same mechanism: each stretch that
survives the cuts is trimmed out with the crop of the shot it belongs to, audio
is trimmed to the same stretches with a short fade at each join, and captions
are timed on the tightened timeline. Still one pass, no intermediate file.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

from ..config import ExportSettings
from ..system import report
from . import captions as captions_module
from . import ffmpeg
from .captions import CaptionStyle
from .reframe.croppath import CropPath, CropSegment, Rect, Strategy, segment_crop_filter
from .tighten import TightenPlan, remap_words
from .transcript import Word

log = logging.getLogger(__name__)

#: Output dimensions per aspect ratio. 1080-wide is the platform sweet spot:
#: high enough to avoid re-encode mush, low enough to upload quickly.
RATIOS: dict[str, tuple[int, int]] = {
    "9:16": (1080, 1920),
    "1:1": (1080, 1080),
    "16:9": (1920, 1080),
}

#: Loudness targets. -14 LUFS integrated with -1.5 dBTP is what every major
#: platform normalises toward, so hitting it ourselves avoids their processing.
LOUDNESS_TRUE_PEAK = -1.5
LOUDNESS_RANGE = 11.0

AUDIO_BITRATE = "192k"
AUDIO_SAMPLE_RATE = 48_000


class ExportError(RuntimeError):
    """Rendering a clip failed."""


@dataclass
class ExportRequest:
    source: Path
    destination: Path
    start_s: float
    end_s: float
    crop_path: CropPath
    words: list[Word]
    style: CaptionStyle
    ratio: str = "9:16"
    burn_captions: bool = True
    #: On-screen hook headline for the opening seconds; empty for none. Burned
    #: in even when the spoken captions are off.
    headline: str = ""
    headline_s: float = captions_module.DEFAULT_HEADLINE_S
    #: Pauses to cut out (see :func:`.tighten.plan_cuts`). None, or a plan with
    #: no cuts, renders the clip exactly as before.
    tighten: TightenPlan | None = None
    #: Length of each fade at a join, in seconds.
    join_fade_s: float = 0.010

    @property
    def cuts_active(self) -> bool:
        return self.tighten is not None and bool(self.tighten.cuts)

    @property
    def source_duration_s(self) -> float:
        """How much of the source the clip spans, before any cuts."""
        return self.end_s - self.start_s

    @property
    def duration_s(self) -> float:
        """Length of the rendered clip."""
        if self.cuts_active:
            assert self.tighten is not None
            return self.tighten.duration_s
        return self.source_duration_s

    @property
    def kept_relative(self) -> list[tuple[float, float]]:
        """The stretches that stay, in clip-relative source seconds."""
        if not self.cuts_active:
            return [(0.0, self.source_duration_s)]
        assert self.tighten is not None
        return [(a - self.start_s, b - self.start_s) for a, b in self.tighten.kept]

    @property
    def caption_words(self) -> list[Word]:
        """The words as they fall on the rendered (tightened) timeline."""
        if not self.cuts_active:
            return self.words
        assert self.tighten is not None
        return remap_words(self.words, self.tighten)


def ratio_dimensions(ratio: str) -> tuple[int, int]:
    if ratio not in RATIOS:
        raise ExportError(f"Unknown ratio {ratio!r}. Available: {', '.join(RATIOS)}")
    return RATIOS[ratio]


def slugify_title(title: str, *, max_length: int = 50) -> str:
    """Filename-safe slug for a clip title."""
    slug = re.sub(r"[^\w\s-]", "", title, flags=re.UNICODE).strip().lower()
    slug = re.sub(r"[\s_-]+", "-", slug).strip("-")
    return slug[:max_length] or "clip"


def output_filename(title: str, ratio: str) -> str:
    return f"{slugify_title(title)}_{ratio.replace(':', 'x')}.mp4"


# --------------------------------------------------------------------------
# Filtergraph construction
# --------------------------------------------------------------------------


def build_video_filtergraph(
    request: ExportRequest,
    *,
    subtitle_name: str | None,
    fonts_name: str = "fonts",
) -> str:
    """Build the ``-filter_complex`` video chain for one clip."""
    out_w, out_h = ratio_dimensions(request.ratio)
    segments = request.crop_path.segments
    if not segments:
        raise ExportError("The crop path has no segments.")
    if request.cuts_active:
        segments = kept_pieces(segments, request.kept_relative)

    parts: list[str] = []
    labels: list[str] = []

    for index, segment in enumerate(segments):
        label = f"v{index}"
        labels.append(f"[{label}]")

        if len(segments) == 1 and not request.cuts_active:
            # No trim needed; the input is already seeked to the clip.
            source_label = "[0:v]"
            prefix = ""
        else:
            source_label = f"[s{index}]"
            prefix = (
                f"[0:v]trim=start={segment.start_s:.4f}:end={segment.end_s:.4f},"
                f"setpts=PTS-STARTPTS{source_label}"
            )
            parts.append(prefix)

        if segment.strategy is Strategy.STACKED and segment.stack_top is not None:
            parts.extend(_stacked_chain(source_label, index, segment, out_w, out_h))
            continue

        if segment.fit:
            parts.extend(_fit_chain(source_label, index, segment.window, out_w, out_h))
            continue

        chain = [segment_crop_filter(segment)]
        if segment.zoom > 0:
            chain.append(_zoom_filter(segment.zoom, out_w, out_h))
        chain.append(f"scale={out_w}:{out_h}:flags=lanczos")
        chain.append("setsar=1,format=yuv420p")

        parts.append(f"{source_label}{','.join(chain)}[{label}]")

    if len(segments) == 1:
        current = "[v0]"
    else:
        parts.append(f"{''.join(labels)}concat=n={len(segments)}:v=1:a=0[vcat]")
        current = "[vcat]"

    if subtitle_name is not None:
        # Bare relative names — ffmpeg runs with its cwd set to the render
        # workspace, so there is nothing here that needs escaping.
        parts.append(f"{current}ass=filename={subtitle_name}:fontsdir={fonts_name}[vout]")
    else:
        parts.append(f"{current}null[vout]")

    return ";".join(parts)


def kept_pieces(segments: list[CropSegment], kept: list[tuple[float, float]]) -> list[CropSegment]:
    """Split crop segments into the pieces that survive the cuts, in order.

    Each piece keeps its shot's crop. Its ``start_s`` is where the piece begins,
    which is also where the crop expression's clock starts after the trim, so
    an animated crop stays on the same path through a cut.

    Preconditions:
        segments tile the clip; kept ranges are ordered, clip-relative and
        don't overlap.
    """
    pieces: list[CropSegment] = []
    for lo, hi in kept:
        for segment in segments:
            start, end = max(lo, segment.start_s), min(hi, segment.end_s)
            if end - start > 0.001:
                pieces.append(replace(segment, start_s=start, end_s=end))
    return pieces


def build_tightened_audio_filtergraph(request: ExportRequest, settings: ExportSettings) -> str:
    """Trim the audio to the kept stretches, fade each join, join, normalise.

    The fades sit inside each piece rather than overlapping neighbours, so the
    audio stays exactly as long as the video and the captions stay in sync.
    """
    kept = request.kept_relative
    fade = request.join_fade_s
    parts: list[str] = []
    for index, (lo, hi) in enumerate(kept):
        chain = [f"atrim=start={lo:.4f}:end={hi:.4f}", "asetpts=PTS-STARTPTS"]
        length = hi - lo
        if fade > 0 and length > 2 * fade:
            if index > 0:
                chain.append(f"afade=t=in:st=0:d={fade:.4f}")
            if index + 1 < len(kept):
                chain.append(f"afade=t=out:st={length - fade:.4f}:d={fade:.4f}")
        parts.append(f"[0:a]{','.join(chain)}[a{index}]")
    labels = "".join(f"[a{i}]" for i in range(len(kept)))
    parts.append(f"{labels}concat=n={len(kept)}:v=0:a=1[acat]")
    # After a join, loudnorm emits timestamps that step backwards; the AAC
    # encoder then drops audio to "fix" them, and the captions drift off the
    # words. Restamping from the sample count after it keeps every sample.
    parts.append(
        f"[acat]{build_audio_filtergraph(settings)},"
        f"aresample={AUDIO_SAMPLE_RATE},asetpts=N/SR/TB[aout]"
    )
    return ";".join(parts)


def _fit_chain(
    source_label: str, index: int, window: Rect, out_w: int, out_h: int, *, out_label: str = ""
) -> list[str]:
    """Fit ``window`` of the frame into the output over a blurred copy of itself.

    Used when the subjects are spread wider than any crop can hold. Plain black
    bars would be honest but look cheap on a phone; a blurred fill is what
    viewers are used to seeing and keeps the frame full-bleed. The window is
    usually the whole frame, or the part above the source's own subtitles.
    """
    out_label = out_label or f"v{index}"
    return [
        f"{source_label}{_window_crop(window)}split=2[fitbg{index}][fitfg{index}]",
        (
            f"[fitbg{index}]scale={out_w}:{out_h}:force_original_aspect_ratio=increase,"
            f"crop={out_w}:{out_h},boxblur=24:2[bg{index}]"
        ),
        (
            f"[fitfg{index}]scale={out_w}:{out_h}:force_original_aspect_ratio=decrease:"
            f"flags=lanczos[fg{index}]"
        ),
        (f"[bg{index}][fg{index}]overlay=(W-w)/2:(H-h)/2,setsar=1,format=yuv420p[{out_label}]"),
    ]


def _window_crop(window: Rect) -> str:
    """A static ``crop`` for a source region, followed by a comma."""
    return f"crop=w={int(window.width)}:h={int(window.height)}:x={int(window.x)}:y={int(window.y)},"


def _stacked_chain(
    source_label: str, index: int, segment: CropSegment, out_w: int, out_h: int
) -> list[str]:
    """The facecam in a band on top, the gameplay window filling the band below."""
    assert segment.stack_top is not None
    top_h = round(out_h * segment.stack_split)
    top_h -= top_h % 2
    bottom_h = out_h - top_h
    window = segment.window

    parts = [
        f"{source_label}split=2[stt{index}][stb{index}]",
        (
            f"[stt{index}]{_window_crop(segment.stack_top)}"
            f"scale={out_w}:{top_h}:force_original_aspect_ratio=increase:flags=lanczos,"
            f"crop={out_w}:{top_h},setsar=1,format=yuv420p[top{index}]"
        ),
    ]
    # A gameplay window already at the band's shape just scales; the opening's
    # full-width window is fitted over a blur.
    if abs(window.width / window.height - out_w / bottom_h) < 0.01:
        parts.append(
            f"[stb{index}]{_window_crop(window)}scale={out_w}:{bottom_h}:flags=lanczos,"
            f"setsar=1,format=yuv420p[bot{index}]"
        )
    else:
        parts.extend(
            _fit_chain(f"[stb{index}]", index, window, out_w, bottom_h, out_label=f"bot{index}")
        )
    parts.append(f"[top{index}][bot{index}]vstack=inputs=2[v{index}]")
    return parts


def _zoom_filter(zoom: float, out_w: int, out_h: int) -> str:
    """A slow push-in over the segment.

    Uses ``zoompan``, which is the only filter that can change apparent scale
    while holding a fixed output size. Off by default — at very small
    increments it can step visibly, and a locked frame beats a stuttering one.
    """
    end_zoom = 1.0 + zoom
    return f"zoompan=z='min(zoom+{zoom / 240:.6f},{end_zoom:.4f})':d=1:s={out_w}x{out_h}:fps=30"


def build_audio_filtergraph(settings: ExportSettings) -> str:
    return f"loudnorm=I={settings.loudness_lufs}:TP={LOUDNESS_TRUE_PEAK}:LRA={LOUDNESS_RANGE}"


#: Encoders that run on dedicated hardware. A render that fails on one of these
#: is retried once in software: a driver can break between the startup probe
#: and the render, and a slower export beats a failed one.
HARDWARE_ENCODERS = ("h264_nvenc", "h264_qsv")

#: Quick Sync's ICQ scale runs a little hotter than x264's CRF for the same
#: look; this offset keeps the two at about the same quality and file size.
QSV_QUALITY_OFFSET = 2


def encoder_args(settings: ExportSettings) -> list[str]:
    """Pick the video encoder, its quality settings and its pixel format.

    Preference: NVENC, then Intel Quick Sync, then libx264. Each hardware
    encoder is used only when the startup probe saw it actually encode.

    NVENC's quality knob is ``-cq`` and Quick Sync's is ``-global_quality``
    (ICQ); both are close enough to CRF that the configured value keeps output
    consistent between machines. Quick Sync takes ``nv12``, the same 4:2:0
    layout as ``yuv420p`` with the chroma interleaved.
    """
    if settings.prefer_hardware_encoder:
        ffmpeg_info = report().ffmpeg
        if ffmpeg_info.nvenc_works:
            return [
                "-c:v",
                "h264_nvenc",
                "-preset",
                "p5",
                "-rc",
                "vbr",
                "-cq",
                str(settings.crf),
                "-b:v",
                "0",
                "-profile:v",
                "high",
                "-pix_fmt",
                "yuv420p",
            ]
        if ffmpeg_info.qsv_works:
            return [
                "-c:v",
                "h264_qsv",
                # veryfast: 18 s for a 45 s 1080x1920 clip on an i5-10210U,
                # against 98 s for libx264 medium (BENCHMARKS.md).
                "-preset",
                "veryfast",
                "-global_quality",
                str(settings.crf + QSV_QUALITY_OFFSET),
                "-profile:v",
                "high",
                "-pix_fmt",
                "nv12",
            ]
    return software_encoder_args(settings)


def software_encoder_args(settings: ExportSettings) -> list[str]:
    """libx264: available everywhere ffmpeg is, and the fallback for hardware."""
    return [
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        str(settings.crf),
        "-profile:v",
        "high",
        "-pix_fmt",
        "yuv420p",
    ]


def _uses_hardware(video_args: list[str]) -> bool:
    return any(arg in HARDWARE_ENCODERS for arg in video_args)


# --------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------


def export_clip(
    request: ExportRequest,
    *,
    work_dir: Path,
    settings: ExportSettings | None = None,
    on_progress: Callable[[float], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> Path:
    """Render one clip to an MP4 and return the output path.

    Preconditions:
        request.source exists; request.crop_path segments span the clip duration
        in clip-relative seconds.
    """
    settings = settings or ExportSettings()
    out_w, out_h = ratio_dimensions(request.ratio)

    # Each clip renders in its own workspace so concurrent exports can't collide
    # on the shared `captions.ass` name that the relative-path scheme requires.
    workspace = work_dir / request.destination.stem
    workspace.mkdir(parents=True, exist_ok=True)

    subtitle_name: str | None = None
    fonts_name = "fonts"
    render_cwd: Path | None = None

    words = request.caption_words if request.burn_captions else []
    if words or captions_module.headline_text(request.headline):
        ass_path = captions_module.write_ass(
            workspace / "captions.ass",
            words,
            request.style,
            width=out_w,
            height=out_h,
            time_offset_s=request.start_s,
            headline=request.headline,
            headline_s=request.headline_s,
        )
        render_cwd, subtitle_name, fonts_name = ffmpeg.relative_filter_workspace(
            ass_path, captions_module.FONT_DIR
        )

    filtergraph = build_video_filtergraph(
        request, subtitle_name=subtitle_name, fonts_name=fonts_name
    )
    if request.cuts_active:
        # The audio is cut with the video, so it joins the same filtergraph.
        filtergraph += ";" + build_tightened_audio_filtergraph(request, settings)
        audio_args = ["-map", "[aout]"]
    else:
        audio_args = ["-map", "0:a?", "-af", build_audio_filtergraph(settings)]

    request.destination.parent.mkdir(parents=True, exist_ok=True)

    def command(video_args: list[str]) -> list[str]:
        if "-pix_fmt" not in video_args:
            video_args = [*video_args, "-pix_fmt", "yuv420p"]
        # Input and output paths are ordinary argv arguments, so they stay
        # absolute and need no escaping regardless of the working directory.
        return [
            # Seeking before -i decodes from the nearest keyframe and is far
            # faster than an output-side seek; modern ffmpeg keeps it
            # frame-accurate.
            "-ss",
            f"{request.start_s:.4f}",
            "-t",
            f"{request.source_duration_s:.4f}",
            "-i",
            str(request.source),
            "-filter_complex",
            filtergraph,
            "-map",
            "[vout]",
            *audio_args,
            *video_args,
            "-c:a",
            "aac",
            "-b:a",
            AUDIO_BITRATE,
            "-ar",
            str(AUDIO_SAMPLE_RATE),
            "-movflags",
            "+faststart",
            str(request.destination),
        ]

    def render(video_args: list[str]) -> None:
        ffmpeg.run(
            command(video_args),
            total_duration_s=request.duration_s,
            on_progress=on_progress,
            cancelled=cancelled,
            cwd=render_cwd,
        )

    video_args = encoder_args(settings)
    try:
        try:
            render(video_args)
        except ffmpeg.FFmpegError as exc:
            if not _uses_hardware(video_args) or (cancelled is not None and cancelled()):
                raise
            log.warning(
                "Hardware encode failed for %s; rendering it in software instead.\n%s",
                request.destination.name,
                exc,
            )
            render(software_encoder_args(settings))
    except ffmpeg.FFmpegError as exc:
        raise ExportError(f"Could not render {request.destination.name}.\n{exc}") from exc

    if not request.destination.exists() or request.destination.stat().st_size == 0:
        raise ExportError(f"ffmpeg reported success but {request.destination.name} is empty.")

    if settings.write_srt and request.words:
        captions_module.write_srt(
            request.destination.with_suffix(".srt"),
            request.caption_words,
            time_offset_s=request.start_s,
        )

    log.info(
        "Exported %s (%.1fs, %s)",
        request.destination.name,
        request.duration_s,
        request.ratio,
    )
    return request.destination
