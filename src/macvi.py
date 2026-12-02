"""Camada experimental MACVI — Monitoramento de Confiança e Verificação de Inconsistências.

A MACVI atua após a inferência do detector para auditar a confiabilidade dos resultados:
1. Qualidade visual da entrada (nitidez e exposição via OpenCV).
2. Faixa de confiança das predições (zona de incerteza).
3. Conflitos inter-classe (caixas sobrepostas com categorias distintas).
4. Consistência sob perturbação geométrica (espelhamento horizontal / TTA).
5. Anomalias de geometria (caixas desproporcionais ou excesso de detecções).

Quando identifica incerteza ou inconsistência relevante, encaminha a ocorrência para
revisão humana (human-in-the-loop) com justificativas rastreáveis.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import cv2
import numpy as np

from src.config import CATEGORIES, MacviConfig


@dataclass
class Detection:
    """Representa uma ocorrência detectada em uma imagem de calçada."""

    category: str
    confidence: float
    bbox: tuple[float, float, float, float]  # (x1, y1, x2, y2) em pixels
    source_label: str = ""
    is_uncertain: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "category": self.category,
            "confidence": round(float(self.confidence), 4),
            "bbox": [round(float(v), 2) for v in self.bbox],
            "source_label": self.source_label,
            "is_uncertain": bool(self.is_uncertain),
        }


@dataclass
class MacviAlert:
    """Alerta individual produzido pela camada MACVI."""

    code: str
    severity: str  # "baixa" | "media" | "alta"
    title: str
    detail: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


@dataclass
class MacviReport:
    """Diagnóstico consolidado da MACVI para uma imagem analisada."""

    status: str  # "aprovado_auto" | "revisao_humana" | "sem_ocorrencias"
    trust_score: float
    needs_human_review: bool
    alerts: list[MacviAlert] = field(default_factory=list)
    image_metrics: dict[str, float] = field(default_factory=dict)
    summary: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "trust_score": round(float(self.trust_score), 3),
            "needs_human_review": bool(self.needs_human_review),
            "alerts": [a.to_dict() for a in self.alerts],
            "image_metrics": self.image_metrics,
            "summary": self.summary,
        }


def compute_iou(
    box_a: tuple[float, float, float, float],
    box_b: tuple[float, float, float, float],
) -> float:
    """Calcula Intersection over Union (IoU) entre duas bounding boxes (x1, y1, x2, y2)."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    inter_x1 = max(ax1, bx1)
    inter_y1 = max(ay1, by1)
    inter_x2 = min(ax2, bx2)
    inter_y2 = min(ay2, by2)

    inter_w = max(0.0, inter_x2 - inter_x1)
    inter_h = max(0.0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h
    if inter_area <= 0.0:
        return 0.0

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter_area
    return float(inter_area / union) if union > 0.0 else 0.0


def evaluate_image_quality(image_bgr: np.ndarray) -> dict[str, float]:
    """Calcula métricas objetivas de nitidez, brilho e contraste com OpenCV."""
    if image_bgr is None or image_bgr.size == 0:
        return {"sharpness": 0.0, "brightness": 0.0, "contrast": 0.0}

    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))
    return {
        "sharpness": round(sharpness, 2),
        "brightness": round(brightness, 2),
        "contrast": round(contrast, 2),
    }


class MacviMonitor:
    """Avalia confiança e inconsistências de detecções em calçadas."""

    def __init__(self, config: MacviConfig | None = None) -> None:
        self.config = config or MacviConfig()

    def evaluate(
        self,
        detections: list[Detection],
        image_shape: tuple[int, int],
        image_metrics: dict[str, float],
        flipped_detections: list[Detection] | None = None,
    ) -> MacviReport:
        """Executa todas as checagens da MACVI e retorna o relatório consolidado.

        Também marca `det.is_uncertain = True` nas detecções diretamente envolvidas
        em baixa confiança, conflito de classes ou instabilidade sob espelhamento.
        """
        height, width = image_shape
        image_area = float(max(1, height * width))
        alerts: list[MacviAlert] = []
        penalty = 0.0

        # 1. Qualidade visual da imagem
        sharpness = float(image_metrics.get("sharpness", 0.0))
        brightness = float(image_metrics.get("brightness", 128.0))
        image_degraded = False

        if sharpness < self.config.min_sharpness_laplacian:
            image_degraded = True
            penalty += 0.18
            alerts.append(
                MacviAlert(
                    code="LOW_SHARPNESS",
                    severity="media",
                    title="Imagem com baixa nitidez (borrada)",
                    detail=(
                        f"Variância do Laplaciano={sharpness:.1f} abaixo do limiar "
                        f"({self.config.min_sharpness_laplacian:.1f})."
                    ),
                )
            )

        if brightness < self.config.min_brightness:
            image_degraded = True
            penalty += 0.16
            alerts.append(
                MacviAlert(
                    code="LOW_BRIGHTNESS",
                    severity="media",
                    title="Iluminação insuficiente",
                    detail=(
                        f"Brilho médio={brightness:.1f} abaixo do mínimo recomendado "
                        f"({self.config.min_brightness:.1f})."
                    ),
                )
            )
        elif brightness > self.config.max_brightness:
            image_degraded = True
            penalty += 0.14
            alerts.append(
                MacviAlert(
                    code="OVEREXPOSED_IMAGE",
                    severity="media",
                    title="Imagem superexposta",
                    detail=(
                        f"Brilho médio={brightness:.1f} acima do limite recomendado "
                        f"({self.config.max_brightness:.1f})."
                    ),
                )
            )

        # Caso sem detecções
        if not detections:
            if image_degraded:
                alerts.append(
                    MacviAlert(
                        code="POSSIBLE_FALSE_NEGATIVE",
                        severity="media",
                        title="Possível falso negativo em imagem degradada",
                        detail=(
                            "Nenhum problema foi detectado, mas a qualidade visual está "
                            "comprometida; recomenda-se conferência humana."
                        ),
                    )
                )
                trust = max(0.05, 0.72 - penalty)
                return MacviReport(
                    status="revisao_humana",
                    trust_score=round(trust, 3),
                    needs_human_review=True,
                    alerts=alerts,
                    image_metrics=image_metrics,
                    summary="Nenhuma ocorrência encontrada em foto de baixa qualidade; encaminhada para revisão.",
                )

            return MacviReport(
                status="sem_ocorrencias",
                trust_score=0.95,
                needs_human_review=False,
                alerts=[],
                image_metrics=image_metrics,
                summary="Imagem nítida e sem problemas de acessibilidade detectados.",
            )

        # 2. Análise da zona de incerteza de confiança
        low_conf_indices: list[int] = []
        for idx, det in enumerate(detections):
            if det.confidence < self.config.high_confidence_threshold:
                det.is_uncertain = True
                low_conf_indices.append(idx)

        if low_conf_indices:
            min_conf = min(detections[i].confidence for i in low_conf_indices)
            penalty += min(0.28, 0.14 + 0.05 * len(low_conf_indices))
            alerts.append(
                MacviAlert(
                    code="LOW_CONFIDENCE_ZONE",
                    severity="media" if min_conf >= 0.45 else "alta",
                    title="Detecções em zona de incerteza",
                    detail=(
                        f"{len(low_conf_indices)} detecção(ões) com confiança abaixo de "
                        f"{self.config.high_confidence_threshold:.0%} (menor={min_conf:.0%})."
                    ),
                )
            )

        # 3. Conflitos inter-classe (sobreposição ambígua)
        conflict_pairs: list[tuple[int, int, float]] = []
        for i in range(len(detections)):
            for j in range(i + 1, len(detections)):
                if detections[i].category == detections[j].category:
                    continue
                iou = compute_iou(detections[i].bbox, detections[j].bbox)
                if iou >= self.config.iou_conflict_threshold:
                    detections[i].is_uncertain = True
                    detections[j].is_uncertain = True
                    conflict_pairs.append((i, j, iou))

        if conflict_pairs:
            penalty += min(0.32, 0.22 + 0.05 * (len(conflict_pairs) - 1))
            first_i, first_j, first_iou = conflict_pairs[0]
            label_a = CATEGORIES.get(detections[first_i].category)
            label_b = CATEGORIES.get(detections[first_j].category)
            name_a = label_a.label if label_a else detections[first_i].category
            name_b = label_b.label if label_b else detections[first_j].category
            alerts.append(
                MacviAlert(
                    code="CLASS_OVERLAP_CONFLICT",
                    severity="alta",
                    title="Conflito entre categorias sobrepostas",
                    detail=(
                        f"{len(conflict_pairs)} par(es) sobreposto(s) com classes distintas "
                        f"(ex.: '{name_a}' vs '{name_b}', IoU={first_iou:.2f})."
                    ),
                )
            )

        # 4. Anomalias geométricas (caixas gigantes ou superlotação)
        oversized = 0
        for det in detections:
            x1, y1, x2, y2 = det.bbox
            ratio = (max(0.0, x2 - x1) * max(0.0, y2 - y1)) / image_area
            if ratio > self.config.max_box_area_ratio:
                det.is_uncertain = True
                oversized += 1

        if oversized:
            penalty += 0.20
            alerts.append(
                MacviAlert(
                    code="OVERSIZED_BBOX",
                    severity="media",
                    title="Caixa delimitadora desproporcional",
                    detail=(
                        f"{oversized} detecção(ões) cobre(m) mais de "
                        f"{self.config.max_box_area_ratio:.0%} da imagem."
                    ),
                )
            )

        if len(detections) > self.config.max_detections_per_image:
            penalty += 0.18
            alerts.append(
                MacviAlert(
                    code="DETECTION_OVERCROWDING",
                    severity="media",
                    title="Excesso de detecções simultâneas",
                    detail=(
                        f"Foram detectadas {len(detections)} ocorrências "
                        f"(acima do limite esperado de {self.config.max_detections_per_image})."
                    ),
                )
            )

        # 5. Verificação de consistência sob espelhamento horizontal (TTA)
        if flipped_detections is not None:
            unstable_count = 0
            for det in detections:
                best_same_class_iou = 0.0
                best_conf_diff = 1.0
                for fdet in flipped_detections:
                    if fdet.category != det.category:
                        continue
                    iou = compute_iou(det.bbox, fdet.bbox)
                    if iou > best_same_class_iou:
                        best_same_class_iou = iou
                        best_conf_diff = abs(det.confidence - fdet.confidence)

                if (
                    best_same_class_iou < self.config.tta_min_iou
                    or best_conf_diff > self.config.tta_max_conf_delta
                ):
                    det.is_uncertain = True
                    unstable_count += 1

            if unstable_count > 0:
                penalty += min(0.30, 0.18 + 0.06 * (unstable_count - 1))
                alerts.append(
                    MacviAlert(
                        code="TTA_FLIP_INCONSISTENCY",
                        severity="alta" if unstable_count >= len(detections) else "media",
                        title="Inconsistência sob espelhamento horizontal (TTA)",
                        detail=(
                            f"{unstable_count} de {len(detections)} detecção(ões) não se "
                            "manteve consistente quando a imagem foi espelhada."
                        ),
                    )
                )

        # Pontuação final consolidada
        avg_conf = float(np.mean([d.confidence for d in detections]))
        trust_score = max(0.05, min(1.0, avg_conf - penalty))
        needs_review = len(alerts) > 0 or trust_score < self.config.high_confidence_threshold

        if needs_review:
            status = "revisao_humana"
            summary = (
                f"MACVI detectou {len(alerts)} sinal(is) de incerteza/inconsistência "
                f"(confiabilidade {trust_score:.0%}). Encaminhado para avaliação humana."
            )
        else:
            status = "aprovado_auto"
            summary = (
                f"Detecções consistentes e com alta confiança "
                f"(confiabilidade {trust_score:.0%}). Aprovado automaticamente."
            )

        return MacviReport(
            status=status,
            trust_score=round(trust_score, 3),
            needs_human_review=needs_review,
            alerts=alerts,
            image_metrics=image_metrics,
            summary=summary,
        )
