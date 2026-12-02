"""Testes unitários da camada experimental MACVI."""

from __future__ import annotations

import numpy as np

from src.config import MacviConfig
from src.macvi import Detection, MacviMonitor, compute_iou, evaluate_image_quality


def test_compute_iou_basic() -> None:
    assert compute_iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert compute_iou((0, 0, 10, 10), (20, 20, 30, 30)) == 0.0
    assert round(compute_iou((0, 0, 10, 10), (5, 0, 15, 10)), 3) == 0.333


def test_macvi_auto_approves_high_confidence_consistent_detection() -> None:
    monitor = MacviMonitor(MacviConfig())
    dets = [Detection(category="pavimento_danificado", confidence=0.89, bbox=(100, 150, 260, 290))]
    flipped = [Detection(category="pavimento_danificado", confidence=0.86, bbox=(104, 150, 262, 292))]

    report = monitor.evaluate(
        detections=dets,
        image_shape=(480, 640),
        image_metrics={"sharpness": 160.0, "brightness": 130.0, "contrast": 55.0},
        flipped_detections=flipped,
    )

    assert report.status == "aprovado_auto"
    assert report.needs_human_review is False
    assert report.alerts == []
    assert report.trust_score >= 0.85


def test_macvi_flags_class_overlap_and_tta_inconsistency() -> None:
    monitor = MacviMonitor(MacviConfig())
    dets = [
        Detection(category="pavimento_danificado", confidence=0.78, bbox=(100, 100, 220, 220)),
        Detection(category="desnivel", confidence=0.75, bbox=(105, 105, 225, 225)),
    ]
    # Simula espelhamento onde nenhuma caixa sobrevive
    report = monitor.evaluate(
        detections=dets,
        image_shape=(480, 640),
        image_metrics={"sharpness": 140.0, "brightness": 125.0, "contrast": 48.0},
        flipped_detections=[],
    )

    codes = {a.code for a in report.alerts}
    assert report.status == "revisao_humana"
    assert report.needs_human_review is True
    assert "CLASS_OVERLAP_CONFLICT" in codes
    assert "TTA_FLIP_INCONSISTENCY" in codes
    assert all(d.is_uncertain for d in dets)


def test_macvi_flags_degraded_image_with_no_detections() -> None:
    monitor = MacviMonitor(MacviConfig())
    report = monitor.evaluate(
        detections=[],
        image_shape=(480, 640),
        image_metrics={"sharpness": 12.0, "brightness": 25.0, "contrast": 8.0},
    )
    codes = {a.code for a in report.alerts}
    assert report.status == "revisao_humana"
    assert "LOW_SHARPNESS" in codes
    assert "LOW_BRIGHTNESS" in codes
    assert "POSSIBLE_FALSE_NEGATIVE" in codes


def test_evaluate_image_quality_differentiates_blur_and_sharp() -> None:
    uniform = np.full((200, 200, 3), 120, dtype=np.uint8)
    checker = np.zeros((200, 200, 3), dtype=np.uint8)
    checker[::10, :, :] = 255
    checker[:, ::10, :] = 255

    q_uniform = evaluate_image_quality(uniform)
    q_checker = evaluate_image_quality(checker)
    assert q_checker["sharpness"] > q_uniform["sharpness"]
