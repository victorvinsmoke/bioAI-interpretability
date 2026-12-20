"""Tests for lightweight hardware, container, and headless environment detection."""

from __future__ import annotations

import json
import os
import sys

from bioai_interp.env import EnvironmentReport, configure_headless_env, detect_environment


def test_detect_environment_schema_and_cpu_first() -> None:
    report = detect_environment()
    assert isinstance(report, EnvironmentReport)
    assert report.cpu_count_logical >= 1
    assert report.recommended_threads >= 1
    assert report.recommended_threads <= max(report.cpu_count_logical, 1)
    assert report.recommended_profile in {"cpu-minimal", "cpu-scientific", "gpu-accelerated"}
    assert report.optional_packages["numpy"] is True
    assert report.optional_packages["scipy"] is True
    assert report.optional_packages["pydantic"] is True
    assert report.optional_packages["yaml"] is True
    # Probing must never force-import torch
    assert "torch" not in sys.modules

    serialized = json.dumps(report.model_dump())
    assert "recommended_profile" in serialized


def test_configure_headless_env_sets_defaults(monkeypatch) -> None:
    monkeypatch.delenv("MPLBACKEND", raising=False)
    monkeypatch.delenv("QT_QPA_PLATFORM", raising=False)

    applied = configure_headless_env()
    assert applied["MPLBACKEND"] == "Agg"
    assert applied["QT_QPA_PLATFORM"] == "offscreen"
    assert os.environ["MPLBACKEND"] == "Agg"
