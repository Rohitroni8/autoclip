"""Encoder choice: NVENC, then Intel Quick Sync, then libx264, with a software retry."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from autoclip import system
from autoclip.config import ExportSettings
from autoclip.pipeline import captions, export, ffmpeg
from autoclip.pipeline.reframe.croppath import centre_crop


def fake_report(monkeypatch: pytest.MonkeyPatch, *, nvenc: bool, qsv: bool) -> None:
    info = SimpleNamespace(ffmpeg=SimpleNamespace(nvenc_works=nvenc, qsv_works=qsv))
    monkeypatch.setattr(export, "report", lambda: info)


def codec(args: list[str]) -> str:
    return args[args.index("-c:v") + 1]


def pix_fmt(args: list[str]) -> str:
    return args[args.index("-pix_fmt") + 1]


class TestChoice:
    def test_quick_sync_when_it_works(self, monkeypatch) -> None:
        fake_report(monkeypatch, nvenc=False, qsv=True)
        args = export.encoder_args(ExportSettings(crf=18))
        assert codec(args) == "h264_qsv"
        assert pix_fmt(args) == "nv12"
        assert args[args.index("-global_quality") + 1] == "20"

    def test_nvenc_beats_quick_sync(self, monkeypatch) -> None:
        fake_report(monkeypatch, nvenc=True, qsv=True)
        args = export.encoder_args(ExportSettings())
        assert codec(args) == "h264_nvenc"
        assert pix_fmt(args) == "yuv420p"

    def test_software_when_no_hardware_works(self, monkeypatch) -> None:
        fake_report(monkeypatch, nvenc=False, qsv=False)
        args = export.encoder_args(ExportSettings())
        assert codec(args) == "libx264"
        assert pix_fmt(args) == "yuv420p"

    def test_hardware_can_be_switched_off(self, monkeypatch) -> None:
        fake_report(monkeypatch, nvenc=True, qsv=True)
        args = export.encoder_args(ExportSettings(prefer_hardware_encoder=False))
        assert codec(args) == "libx264"


def request(tmp_path: Path) -> export.ExportRequest:
    return export.ExportRequest(
        source=tmp_path / "source.mp4",
        destination=tmp_path / "out" / "clip.mp4",
        start_s=0.0,
        end_s=5.0,
        crop_path=centre_crop(1280, 720, 5.0),
        words=[],
        style=captions.get_style("bold_pop"),
    )


class TestSoftwareRetry:
    def capture_runs(self, monkeypatch, *, fail_codecs: set[str]) -> list[str]:
        """Fake ffmpeg.run: fail for the listed codecs, else write the output."""
        seen: list[str] = []

        def run(args, **kwargs) -> None:
            seen.append(codec(list(args)))
            if codec(list(args)) in fail_codecs:
                raise ffmpeg.FFmpegError("encoder failed", command=list(args))
            Path(args[-1]).write_bytes(b"x")

        monkeypatch.setattr(ffmpeg, "run", run)
        return seen

    def test_failed_quick_sync_falls_back_to_software(self, monkeypatch, tmp_path) -> None:
        fake_report(monkeypatch, nvenc=False, qsv=True)
        seen = self.capture_runs(monkeypatch, fail_codecs={"h264_qsv"})

        out = export.export_clip(request(tmp_path), work_dir=tmp_path / "work")

        assert seen == ["h264_qsv", "libx264"]
        assert out.exists()

    def test_a_software_failure_is_not_retried(self, monkeypatch, tmp_path) -> None:
        fake_report(monkeypatch, nvenc=False, qsv=False)
        seen = self.capture_runs(monkeypatch, fail_codecs={"libx264"})

        with pytest.raises(export.ExportError):
            export.export_clip(request(tmp_path), work_dir=tmp_path / "work")
        assert seen == ["libx264"]

    def test_a_cancelled_render_is_not_retried(self, monkeypatch, tmp_path) -> None:
        fake_report(monkeypatch, nvenc=False, qsv=True)
        seen = self.capture_runs(monkeypatch, fail_codecs={"h264_qsv"})

        with pytest.raises(export.ExportError):
            export.export_clip(
                request(tmp_path), work_dir=tmp_path / "work", cancelled=lambda: True
            )
        assert seen == ["h264_qsv"]

    def test_both_failing_reports_the_error(self, monkeypatch, tmp_path) -> None:
        fake_report(monkeypatch, nvenc=False, qsv=True)
        self.capture_runs(monkeypatch, fail_codecs={"h264_qsv", "libx264"})

        with pytest.raises(export.ExportError):
            export.export_clip(request(tmp_path), work_dir=tmp_path / "work")


class TestProbe:
    def test_a_working_encode_passes(self, monkeypatch) -> None:
        monkeypatch.setattr(system, "_run", lambda args: "frame=    2 fps=0.0 q=-0.0 Lsize=N/A")
        assert system._probe_qsv("ffmpeg") == (True, "")

    def test_a_driver_error_fails_with_its_message(self, monkeypatch) -> None:
        output = (
            "[h264_qsv @ 000001] Error initializing an internal MFX session: unsupported (-3)\n"
            "Error while opening encoder"
        )
        monkeypatch.setattr(system, "_run", lambda args: output)
        works, error = system._probe_qsv("ffmpeg")
        assert works is False
        assert "MFX session" in error
