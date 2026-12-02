"""Testes unitários da camada de persistência SQLite."""

from __future__ import annotations

from pathlib import Path

from src.database import OccurrenceDatabase


def test_save_list_and_review_occurrence(tmp_path: Path) -> None:
    db = OccurrenceDatabase(tmp_path / "test.db")

    occ_id = db.save_occurrence(
        image_filename="img1_orig.jpg",
        annotated_filename="img1_ann.jpg",
        latitude=-23.5614,
        longitude=-46.6558,
        address_note="Av. Paulista",
        model_mode="custom_yolo",
        macvi_status="revisao_humana",
        macvi_trust_score=0.48,
        macvi_alerts=[{"code": "LOW_CONFIDENCE_ZONE", "severity": "media", "title": "Incerto", "detail": "conf=0.45"}],
        image_metrics={"sharpness": 120.0, "brightness": 130.0, "contrast": 45.0},
        detections=[
            {
                "category": "pavimento_danificado",
                "confidence": 0.45,
                "bbox": [10, 20, 100, 120],
                "is_uncertain": True,
                "source_label": "crack",
            }
        ],
    )

    pending = db.list_occurrences(only_pending_review=True)
    assert len(pending) == 1
    assert pending[0]["id"] == occ_id
    assert pending[0]["review_status"] == "pendente"
    det_id = pending[0]["detections"][0]["id"]

    updated = db.submit_human_review(
        occ_id,
        decision="corrigido",
        reviewer_notes="Na verdade é desnível de placa.",
        category_corrections={det_id: "desnivel"},
    )
    assert updated is True

    occ = db.get_occurrence(occ_id)
    assert occ is not None
    assert occ["review_status"] == "corrigido"
    assert occ["detections"][0]["corrected_category"] == "desnivel"
    assert db.list_occurrences(only_pending_review=True) == []

    stats = db.get_summary_metrics()
    assert stats["total_occurrences"] == 1
    assert stats["reviewed_count"] == 1
    assert stats["by_category"]["desnivel"] == 1


def test_seed_demo_occurrences(tmp_path: Path) -> None:
    db = OccurrenceDatabase(tmp_path / "seed.db")
    inserted = db.seed_demo_occurrences()
    assert inserted == 4
    stats = db.get_summary_metrics()
    assert stats["total_occurrences"] == 4
    assert stats["pending_review"] == 2
    assert stats["auto_approved"] == 2
