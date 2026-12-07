"""Testes unitários da integração multimodal com Google Gemini e persistência no SQLite."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from src.database import OccurrenceDatabase
from src.gemini_advisor import (
    DEFAULT_GEMINI_MODEL,
    GeminiAccessibilityReport,
    GeminiConfigurationError,
    analyze_sidewalk_with_gemini,
)
from src.macvi import Detection, MacviAlert, MacviReport


class _FakeInteractions:
    def __init__(self, response_payload: dict[str, Any]) -> None:
        self.calls: list[dict[str, Any]] = []
        self._payload = response_payload

    def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return SimpleNamespace(output_text=json.dumps(self._payload, ensure_ascii=False))


class _FakeGeminiClient:
    def __init__(self, response_payload: dict[str, Any]) -> None:
        self.interactions = _FakeInteractions(response_payload)


def test_gemini_raises_configuration_error_without_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    img = np.full((120, 160, 3), 180, dtype=np.uint8)
    report = MacviReport(status="aprovado_auto", trust_score=0.9, needs_human_review=False)

    with pytest.raises(GeminiConfigurationError):
        analyze_sidewalk_with_gemini(
            image_bgr=img,
            detections=[],
            macvi_report=report,
            api_key="",
        )


def test_gemini_multimodal_call_with_fake_client() -> None:
    expected = {
        "resumo_executivo": "Buraco acentuado no passeio público comprometendo a faixa livre.",
        "nivel_risco": "alto",
        "grupos_mais_afetados": ["cadeirantes", "idosos", "pessoas com deficiência visual"],
        "validacao_macvi": "Confirma a detecção local de pavimento danificado e justifica revisão.",
        "acao_recomendada": "Nivelamento imediato e recomposição do pavimento conforme NBR 9050.",
        "texto_protocolo_prefeitura": (
            "Solicito manutenção urgente de calçada na Av. Borges de Medeiros, Centro Histórico, "
            "devido a buraco que oferece risco de queda e bloqueia a acessibilidade."
        ),
    }
    fake_client = _FakeGeminiClient(expected)
    img = np.full((240, 320, 3), 160, dtype=np.uint8)
    dets = [
        Detection(
            category="pavimento_danificado",
            confidence=0.58,
            bbox=(40, 100, 180, 210),
            source_label="opencv:textura_dano",
            is_uncertain=True,
        )
    ]
    macvi_report = MacviReport(
        status="revisao_humana",
        trust_score=0.45,
        needs_human_review=True,
        alerts=[
            MacviAlert(
                code="LOW_CONFIDENCE_ZONE",
                severity="media",
                title="Detecções em zona de incerteza",
                detail="Confiança abaixo de 65%.",
            )
        ],
        image_metrics={"sharpness": 110.0, "brightness": 135.0, "contrast": 42.0},
    )

    result = analyze_sidewalk_with_gemini(
        image_bgr=img,
        detections=dets,
        macvi_report=macvi_report,
        address_note="Av. Borges de Medeiros, 500",
        latitude=-30.030037,
        longitude=-51.228660,
        client=fake_client,
    )

    assert isinstance(result, GeminiAccessibilityReport)
    assert result.nivel_risco == "alto"
    assert "cadeirantes" in result.grupos_mais_afetados
    assert len(fake_client.interactions.calls) == 1

    call_kwargs = fake_client.interactions.calls[0]
    assert call_kwargs["model"] == DEFAULT_GEMINI_MODEL
    assert call_kwargs["store"] is False
    assert call_kwargs["response_format"]["mime_type"] == "application/json"
    assert call_kwargs["response_format"]["type"] == "text"
    assert "properties" in call_kwargs["response_format"]["schema"]

    input_blocks = call_kwargs["input"]
    assert input_blocks[0]["type"] == "text"
    assert "Av. Borges de Medeiros, 500" in input_blocks[0]["text"]
    assert input_blocks[1]["type"] == "image"
    assert input_blocks[1]["mime_type"] == "image/jpeg"
    assert len(input_blocks[1]["data"]) > 50


def test_database_persists_gemini_report_and_migrates_legacy_schema(tmp_path: Path) -> None:
    db_path = tmp_path / "legacy.db"
    # Simula banco antigo criado antes da coluna `gemini_report_json`
    with sqlite3.connect(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE occurrences (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                image_filename TEXT,
                annotated_filename TEXT,
                latitude REAL,
                longitude REAL,
                address_note TEXT DEFAULT '',
                model_mode TEXT NOT NULL,
                macvi_status TEXT NOT NULL,
                macvi_trust_score REAL NOT NULL,
                macvi_alerts_json TEXT NOT NULL DEFAULT '[]',
                image_metrics_json TEXT NOT NULL DEFAULT '{}',
                review_status TEXT NOT NULL,
                reviewer_notes TEXT DEFAULT '',
                reviewed_at TEXT
            );
            CREATE TABLE detections (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                occurrence_id INTEGER NOT NULL,
                category TEXT NOT NULL,
                confidence REAL NOT NULL,
                x1 REAL NOT NULL,
                y1 REAL NOT NULL,
                x2 REAL NOT NULL,
                y2 REAL NOT NULL,
                is_uncertain INTEGER NOT NULL DEFAULT 0,
                source_label TEXT DEFAULT '',
                corrected_category TEXT
            );
            """
        )

    db = OccurrenceDatabase(db_path)
    gemini_payload = {
        "resumo_executivo": "Placa levantada gera degrau.",
        "nivel_risco": "moderado",
        "grupos_mais_afetados": ["idosos"],
        "validacao_macvi": "Confirmado desnível.",
        "acao_recomendada": "Renivelamento da calçada.",
        "texto_protocolo_prefeitura": "Protocolo 156: placa levantada.",
    }
    occ_id = db.save_occurrence(
        image_filename="a.jpg",
        annotated_filename="b.jpg",
        latitude=-30.034647,
        longitude=-51.217658,
        address_note="Centro Histórico",
        model_mode="yolo_demo",
        macvi_status="aprovado_auto",
        macvi_trust_score=0.88,
        macvi_alerts=[],
        image_metrics={"sharpness": 120.0},
        detections=[],
        gemini_report=gemini_payload,
    )

    loaded = db.get_occurrence(occ_id)
    assert loaded is not None
    assert loaded["gemini_report"] == gemini_payload
