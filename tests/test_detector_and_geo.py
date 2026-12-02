"""Testes unitários do detector OpenCV, anotação de imagens e utilitários geográficos."""

from __future__ import annotations

import cv2
import numpy as np

from src.detector import SidewalkDetector, annotate_image
from src.geo_utils import occurrences_to_geojson, validate_coordinates
from src.macvi import Detection
from src.map_builder import build_occurrences_map


def test_opencv_fallback_detects_synthetic_pavement_damage() -> None:
    # Cria uma calçada sintética cinza com um "buraco" escuro texturizado no centro
    img = np.full((480, 640, 3), 185, dtype=np.uint8)
    cv2.ellipse(img, (320, 330), (75, 45), 0, 0, 360, (35, 35, 35), -1)
    cv2.line(img, (250, 330), (390, 325), (15, 15, 15), 3)
    cv2.line(img, (290, 295), (345, 365), (15, 15, 15), 3)

    detector = SidewalkDetector(mode="opencv_fallback")
    outcome = detector.detect(img, conf_threshold=0.25, run_tta_flip=True)

    assert outcome.active_mode == "opencv_fallback"
    assert len(outcome.detections) >= 1
    assert any(d.category == "pavimento_danificado" for d in outcome.detections)

    annotated = annotate_image(img, outcome.detections)
    assert annotated.shape == img.shape
    assert not np.array_equal(annotated, img)


def test_geojson_export_and_map_builder() -> None:
    assert validate_coordinates(-23.55, -46.63) is True
    assert validate_coordinates(95.0, 0.0) is False

    sample_occ = [
        {
            "id": 1,
            "created_at": "2026-12-01T22:00:00+00:00",
            "latitude": -23.5614,
            "longitude": -46.6558,
            "address_note": "Av. Paulista",
            "model_mode": "custom_yolo",
            "macvi_status": "aprovado_auto",
            "macvi_trust_score": 0.91,
            "review_status": "auto_aprovado",
            "reviewer_notes": "",
            "detections": [
                Detection("pavimento_danificado", 0.9, (10, 20, 100, 120)).to_dict()
            ],
        }
    ]

    geojson = occurrences_to_geojson(sample_occ)
    assert geojson["type"] == "FeatureCollection"
    assert len(geojson["features"]) == 1
    assert geojson["features"][0]["geometry"]["coordinates"] == [-46.6558, -23.5614]

    fmap = build_occurrences_map(sample_occ, show_heatmap=True)
    rendered_html = fmap.get_root().render()
    assert "Av. Paulista" in rendered_html
