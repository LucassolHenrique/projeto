"""Camada de persistência SQLite para ocorrências, detecções e auditoria MACVI."""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from src.config import DEFAULT_DB_PATH, ensure_directories


class OccurrenceDatabase:
    """Gerencia o banco SQLite de ocorrências de acessibilidade urbana."""

    def __init__(self, db_path: Path | str = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.init_db()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def init_db(self) -> None:
        """Cria as tabelas caso ainda não existam."""
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS occurrences (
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
                    gemini_report_json TEXT NOT NULL DEFAULT '',
                    review_status TEXT NOT NULL,
                    reviewer_notes TEXT DEFAULT '',
                    reviewed_at TEXT
                );

                CREATE TABLE IF NOT EXISTS detections (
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
                    corrected_category TEXT,
                    FOREIGN KEY (occurrence_id) REFERENCES occurrences(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_occurrences_review_status
                    ON occurrences(review_status);
                CREATE INDEX IF NOT EXISTS idx_occurrences_macvi_status
                    ON occurrences(macvi_status);
                CREATE INDEX IF NOT EXISTS idx_detections_occurrence_id
                    ON detections(occurrence_id);
                CREATE INDEX IF NOT EXISTS idx_detections_category
                    ON detections(category);
                """
            )
            # Migração segura para bancos SQLite já existentes antes da integração Gemini
            cols = {
                row["name"]
                for row in conn.execute("PRAGMA table_info(occurrences)").fetchall()
            }
            if "gemini_report_json" not in cols:
                conn.execute(
                    "ALTER TABLE occurrences ADD COLUMN gemini_report_json TEXT NOT NULL DEFAULT ''"
                )

    def save_occurrence(
        self,
        *,
        image_filename: str | None,
        annotated_filename: str | None,
        latitude: float | None,
        longitude: float | None,
        address_note: str,
        model_mode: str,
        macvi_status: str,
        macvi_trust_score: float,
        macvi_alerts: list[dict[str, Any]],
        image_metrics: dict[str, Any],
        detections: list[dict[str, Any]],
        gemini_report: dict[str, Any] | None = None,
    ) -> int:
        """Persiste uma nova ocorrência e suas detecções associadas."""
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        if macvi_status == "revisao_humana":
            review_status = "pendente"
        elif macvi_status == "sem_ocorrencias":
            review_status = "sem_ocorrencias"
        else:
            review_status = "auto_aprovado"

        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO occurrences (
                    created_at, image_filename, annotated_filename,
                    latitude, longitude, address_note, model_mode,
                    macvi_status, macvi_trust_score, macvi_alerts_json,
                    image_metrics_json, gemini_report_json, review_status
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    now,
                    image_filename,
                    annotated_filename,
                    latitude,
                    longitude,
                    address_note.strip(),
                    model_mode,
                    macvi_status,
                    float(macvi_trust_score),
                    json.dumps(macvi_alerts, ensure_ascii=False),
                    json.dumps(image_metrics, ensure_ascii=False),
                    json.dumps(gemini_report, ensure_ascii=False) if gemini_report is not None else "",
                    review_status,
                ),
            )
            occurrence_id = int(cursor.lastrowid)

            for det in detections:
                bbox = det.get("bbox", [0.0, 0.0, 0.0, 0.0])
                conn.execute(
                    """
                    INSERT INTO detections (
                        occurrence_id, category, confidence,
                        x1, y1, x2, y2, is_uncertain, source_label
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        occurrence_id,
                        det["category"],
                        float(det["confidence"]),
                        float(bbox[0]),
                        float(bbox[1]),
                        float(bbox[2]),
                        float(bbox[3]),
                        1 if det.get("is_uncertain") else 0,
                        str(det.get("source_label", "")),
                    ),
                )
            return occurrence_id

    def _hydrate_rows(self, conn: sqlite3.Connection, rows: list[sqlite3.Row]) -> list[dict[str, Any]]:
        if not rows:
            return []

        occ_ids = [row["id"] for row in rows]
        placeholders = ",".join("?" for _ in occ_ids)
        det_rows = conn.execute(
            f"SELECT * FROM detections WHERE occurrence_id IN ({placeholders}) ORDER BY id ASC",
            occ_ids,
        ).fetchall()

        dets_by_occ: dict[int, list[dict[str, Any]]] = {oid: [] for oid in occ_ids}
        for d in det_rows:
            dets_by_occ[d["occurrence_id"]].append(
                {
                    "id": d["id"],
                    "category": d["category"],
                    "confidence": d["confidence"],
                    "bbox": [d["x1"], d["y1"], d["x2"], d["y2"]],
                    "is_uncertain": bool(d["is_uncertain"]),
                    "source_label": d["source_label"],
                    "corrected_category": d["corrected_category"],
                }
            )

        result: list[dict[str, Any]] = []
        for row in rows:
            result.append(
                {
                    "id": row["id"],
                    "created_at": row["created_at"],
                    "image_filename": row["image_filename"],
                    "annotated_filename": row["annotated_filename"],
                    "latitude": row["latitude"],
                    "longitude": row["longitude"],
                    "address_note": row["address_note"] or "",
                    "model_mode": row["model_mode"],
                    "macvi_status": row["macvi_status"],
                    "macvi_trust_score": row["macvi_trust_score"],
                    "macvi_alerts": json.loads(row["macvi_alerts_json"] or "[]"),
                    "image_metrics": json.loads(row["image_metrics_json"] or "{}"),
                    "gemini_report": json.loads(row["gemini_report_json"]) if row["gemini_report_json"] else None,
                    "review_status": row["review_status"],
                    "reviewer_notes": row["reviewer_notes"] or "",
                    "reviewed_at": row["reviewed_at"],
                    "detections": dets_by_occ.get(row["id"], []),
                }
            )
        return result

    def list_occurrences(
        self,
        *,
        categories: list[str] | None = None,
        review_statuses: list[str] | None = None,
        only_pending_review: bool = False,
        limit: int = 500,
    ) -> list[dict[str, Any]]:
        """Lista ocorrências com filtros opcionais."""
        clauses: list[str] = []
        params: list[Any] = []

        if only_pending_review:
            clauses.append("o.review_status = 'pendente'")
        elif review_statuses:
            placeholders = ",".join("?" for _ in review_statuses)
            clauses.append(f"o.review_status IN ({placeholders})")
            params.extend(review_statuses)

        if categories:
            placeholders = ",".join("?" for _ in categories)
            clauses.append(
                f"""EXISTS (
                    SELECT 1 FROM detections d
                    WHERE d.occurrence_id = o.id
                      AND COALESCE(d.corrected_category, d.category) IN ({placeholders})
                )"""
            )
            params.extend(categories)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"SELECT o.* FROM occurrences o {where_sql} ORDER BY o.id DESC LIMIT ?"
        params.append(limit)

        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
            return self._hydrate_rows(conn, rows)

    def get_occurrence(self, occurrence_id: int) -> dict[str, Any] | None:
        """Retorna uma ocorrência específica pelo ID."""
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM occurrences WHERE id = ?", (occurrence_id,)).fetchone()
            if not row:
                return None
            return self._hydrate_rows(conn, [row])[0]

    def submit_human_review(
        self,
        occurrence_id: int,
        *,
        decision: str,
        reviewer_notes: str = "",
        category_corrections: dict[int, str] | None = None,
    ) -> bool:
        """Registra a avaliação humana para uma ocorrência sinalizada pela MACVI."""
        if decision not in {"aprovado", "corrigido", "rejeitado"}:
            raise ValueError(f"Decisão inválida: {decision}")

        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE occurrences
                SET review_status = ?, reviewer_notes = ?, reviewed_at = ?
                WHERE id = ?
                """,
                (decision, reviewer_notes.strip(), now, occurrence_id),
            )
            if cur.rowcount == 0:
                return False

            if category_corrections:
                for det_id, new_category in category_corrections.items():
                    conn.execute(
                        """
                        UPDATE detections
                        SET corrected_category = ?
                        WHERE id = ? AND occurrence_id = ?
                        """,
                        (new_category, det_id, occurrence_id),
                    )
            return True

    def delete_occurrence(self, occurrence_id: int) -> bool:
        """Remove uma ocorrência e suas detecções."""
        with self._connect() as conn:
            cur = conn.execute("DELETE FROM occurrences WHERE id = ?", (occurrence_id,))
            return cur.rowcount > 0

    def get_summary_metrics(self) -> dict[str, Any]:
        """Calcula estatísticas consolidadas para o painel da aplicação."""
        with self._connect() as conn:
            total = conn.execute("SELECT COUNT(*) FROM occurrences").fetchone()[0]
            pending = conn.execute(
                "SELECT COUNT(*) FROM occurrences WHERE review_status = 'pendente'"
            ).fetchone()[0]
            auto_approved = conn.execute(
                "SELECT COUNT(*) FROM occurrences WHERE review_status = 'auto_aprovado'"
            ).fetchone()[0]
            reviewed = conn.execute(
                "SELECT COUNT(*) FROM occurrences WHERE review_status IN ('aprovado', 'corrigido', 'rejeitado')"
            ).fetchone()[0]
            rejected = conn.execute(
                "SELECT COUNT(*) FROM occurrences WHERE review_status = 'rejeitado'"
            ).fetchone()[0]
            avg_trust = conn.execute(
                "SELECT COALESCE(AVG(macvi_trust_score), 0.0) FROM occurrences"
            ).fetchone()[0]

            cat_rows = conn.execute(
                """
                SELECT COALESCE(d.corrected_category, d.category) AS effective_category, COUNT(*) AS qty
                FROM detections d
                JOIN occurrences o ON o.id = d.occurrence_id
                WHERE o.review_status != 'rejeitado'
                  AND COALESCE(d.corrected_category, d.category) != 'nenhum'
                GROUP BY effective_category
                """
            ).fetchall()

            by_category = {row["effective_category"]: row["qty"] for row in cat_rows}
            return {
                "total_occurrences": total,
                "pending_review": pending,
                "auto_approved": auto_approved,
                "reviewed_count": reviewed,
                "rejected_count": rejected,
                "avg_trust_score": round(float(avg_trust), 3),
                "by_category": by_category,
            }

    def seed_demo_occurrences(self) -> int:
        """Insere ocorrências demonstrativas em Porto Alegre (RS) para testes do mapa e da fila MACVI."""
        samples = [
            {
                "latitude": -30.030037,
                "longitude": -51.228660,
                "address_note": "Av. Borges de Medeiros, próximo à Praça da Alfândega (Centro Histórico)",
                "model_mode": "demo_seed",
                "macvi_status": "aprovado_auto",
                "macvi_trust_score": 0.91,
                "macvi_alerts": [],
                "image_metrics": {"sharpness": 182.4, "brightness": 134.2, "contrast": 54.1},
                "detections": [
                    {
                        "category": "pavimento_danificado",
                        "confidence": 0.88,
                        "bbox": [120, 260, 390, 420],
                        "is_uncertain": False,
                        "source_label": "buraco_demo",
                    }
                ],
            },
            {
                "latitude": -30.036818,
                "longitude": -51.214315,
                "address_note": "Av. José Bonifácio — calçada junto ao Parque Farroupilha (Redenção)",
                "model_mode": "demo_seed",
                "macvi_status": "revisao_humana",
                "macvi_trust_score": 0.46,
                "macvi_alerts": [
                    {
                        "code": "LOW_CONFIDENCE_ZONE",
                        "severity": "media",
                        "title": "Detecção em zona de incerteza",
                        "detail": "1 detecção apresentou confiança entre 25% e 65% (0.48).",
                    },
                    {
                        "code": "CLASS_OVERLAP_CONFLICT",
                        "severity": "alta",
                        "title": "Conflito entre categorias sobrepostas",
                        "detail": "Caixas de 'pavimento_danificado' e 'desnivel' com IoU=0.62.",
                    },
                ],
                "image_metrics": {"sharpness": 94.0, "brightness": 112.5, "contrast": 42.8},
                "detections": [
                    {
                        "category": "desnivel",
                        "confidence": 0.48,
                        "bbox": [180, 210, 440, 360],
                        "is_uncertain": True,
                        "source_label": "placa_levantada_demo",
                    },
                    {
                        "category": "pavimento_danificado",
                        "confidence": 0.52,
                        "bbox": [195, 220, 430, 355],
                        "is_uncertain": True,
                        "source_label": "rachadura_demo",
                    },
                ],
            },
            {
                "latitude": -30.027712,
                "longitude": -51.221560,
                "address_note": "Rua dos Andradas (Rua da Praia) — trecho com mobiliário urbano",
                "model_mode": "demo_seed",
                "macvi_status": "aprovado_auto",
                "macvi_trust_score": 0.86,
                "macvi_alerts": [],
                "image_metrics": {"sharpness": 210.5, "brightness": 141.0, "contrast": 61.3},
                "detections": [
                    {
                        "category": "obstaculo",
                        "confidence": 0.84,
                        "bbox": [240, 140, 510, 450],
                        "is_uncertain": False,
                        "source_label": "obstaculo_demo",
                    }
                ],
            },
            {
                "latitude": -30.043912,
                "longitude": -51.219420,
                "address_note": "Av. Ipiranga, próximo à ponte da Av. João Pessoa",
                "model_mode": "demo_seed",
                "macvi_status": "revisao_humana",
                "macvi_trust_score": 0.51,
                "macvi_alerts": [
                    {
                        "code": "LOW_SHARPNESS",
                        "severity": "media",
                        "title": "Imagem com baixa nitidez (borrada)",
                        "detail": "Variância do Laplaciano=38.2 abaixo do mínimo configurado (55.0).",
                    }
                ],
                "image_metrics": {"sharpness": 38.2, "brightness": 98.4, "contrast": 31.2},
                "detections": [
                    {
                        "category": "desnivel",
                        "confidence": 0.59,
                        "bbox": [90, 290, 370, 410],
                        "is_uncertain": True,
                        "source_label": "degrau_demo",
                    }
                ],
            },
        ]

        ensure_directories()
        created = 0
        for sample in samples:
            self.save_occurrence(
                image_filename=None,
                annotated_filename=None,
                latitude=sample["latitude"],
                longitude=sample["longitude"],
                address_note=sample["address_note"],
                model_mode=sample["model_mode"],
                macvi_status=sample["macvi_status"],
                macvi_trust_score=sample["macvi_trust_score"],
                macvi_alerts=sample["macvi_alerts"],
                image_metrics=sample["image_metrics"],
                detections=sample["detections"],
            )
            created += 1
        return created
