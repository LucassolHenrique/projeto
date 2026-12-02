"""Detector de problemas em calçadas combinando YOLO (Ultralytics) e OpenCV.

Suporta três modos de operação:
1. `custom_yolo`: usa um modelo YOLO treinado especificamente nas 3 categorias
   do projeto (`models/best.pt`).
2. `yolo_demo`: usa um modelo YOLO pré-treinado (ex.: `yolo11n.pt`) para
   detectar obstáculos urbanos + análise visual OpenCV para identificar
   rachaduras/buracos e desníveis enquanto o modelo dedicado ainda está em treino.
3. `opencv_fallback`: modo 100% offline baseado em OpenCV (útil para testes
   rápidos ou ambientes sem pesos `.pt`).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from src.config import CATEGORIES, CATEGORY_ID_TO_KEY, CUSTOM_MODEL_PATH
from src.macvi import Detection, compute_iou

# Mapeamento de nomes de classes comuns em datasets públicos (Roboflow/Zenodo/COCO)
# para as 3 categorias padronizadas do projeto.
CLASS_NAME_ALIASES: dict[str, str] = {
    # Pavimento danificado
    "pavimento_danificado": "pavimento_danificado",
    "damaged_pavement": "pavimento_danificado",
    "pavement_damage": "pavimento_danificado",
    "crack": "pavimento_danificado",
    "cracks": "pavimento_danificado",
    "pothole": "pavimento_danificado",
    "potholes": "pavimento_danificado",
    "hole": "pavimento_danificado",
    "broken": "pavimento_danificado",
    "broken_pavement": "pavimento_danificado",
    "missing_tile": "pavimento_danificado",
    "missing_tiles": "pavimento_danificado",
    "surface_problem": "pavimento_danificado",
    "buraco": "pavimento_danificado",
    "rachadura": "pavimento_danificado",
    # Desníveis
    "desnivel": "desnivel",
    "uneven": "desnivel",
    "uneven_pavement": "desnivel",
    "lifted_tile": "desnivel",
    "lifted_tiles": "desnivel",
    "raised_pavement": "desnivel",
    "heave": "desnivel",
    "step": "desnivel",
    "steps": "desnivel",
    "stairs": "desnivel",
    "curb": "desnivel",
    "placa_levantada": "desnivel",
    "degrau": "desnivel",
    # Obstáculos
    "obstaculo": "obstaculo",
    "obstacle": "obstaculo",
    "obstacles": "obstaculo",
    "barrier": "obstaculo",
    "pole": "obstaculo",
    "trash": "obstaculo",
    "garbage": "obstaculo",
}

# Classes do COCO que frequentemente representam obstáculos em calçadas no modo protótipo
COCO_OBSTACLE_CLASSES: dict[str, str] = {
    "bicycle": "bicicleta",
    "car": "carro estacionado",
    "motorcycle": "motocicleta",
    "bus": "veículo grande",
    "truck": "caminhão",
    "fire hydrant": "hidrante",
    "stop sign": "placa",
    "parking meter": "parquímetro",
    "bench": "banco",
    "backpack": "volume no piso",
    "suitcase": "objeto/mala",
    "potted plant": "vaso/planta",
    "chair": "cadeira na passagem",
    "dining table": "mesa na calçada",
}


@dataclass
class DetectionOutcome:
    """Resultado bruto de uma rodada de detecção."""

    detections: list[Detection]
    flipped_detections: list[Detection] | None
    active_mode: str
    mode_notice: str


def _normalize_class_name(raw_name: str, class_id: int) -> str | None:
    normalized = raw_name.strip().lower().replace("-", "_").replace(" ", "_")
    if normalized in CLASS_NAME_ALIASES:
        return CLASS_NAME_ALIASES[normalized]
    if class_id in CATEGORY_ID_TO_KEY:
        return CATEGORY_ID_TO_KEY[class_id]
    return None


def _unflip_detections_horizontally(
    detections: list[Detection],
    image_width: int,
) -> list[Detection]:
    """Reverte coordenadas horizontais de detecções feitas em imagem espelhada."""
    unflipped: list[Detection] = []
    for det in detections:
        x1, y1, x2, y2 = det.bbox
        nx1 = max(0.0, float(image_width) - x2)
        nx2 = min(float(image_width), float(image_width) - x1)
        unflipped.append(
            Detection(
                category=det.category,
                confidence=det.confidence,
                bbox=(nx1, y1, nx2, y2),
                source_label=det.source_label,
                is_uncertain=det.is_uncertain,
            )
        )
    return unflipped


def _nms_per_category(detections: list[Detection], iou_threshold: float = 0.45) -> list[Detection]:
    """Aplica Non-Maximum Suppression simples por categoria."""
    kept: list[Detection] = []
    for category in CATEGORIES:
        cat_dets = sorted(
            [d for d in detections if d.category == category],
            key=lambda d: d.confidence,
            reverse=True,
        )
        while cat_dets:
            best = cat_dets.pop(0)
            kept.append(best)
            cat_dets = [
                other for other in cat_dets if compute_iou(best.bbox, other.bbox) < iou_threshold
            ]
    return sorted(kept, key=lambda d: d.confidence, reverse=True)


class SidewalkDetector:
    """Orquestra a detecção de problemas de acessibilidade com YOLO e OpenCV."""

    def __init__(
        self,
        mode: str = "auto",
        custom_model_path: Path | str = CUSTOM_MODEL_PATH,
        pretrained_weights: str = "yolo11n.pt",
    ) -> None:
        self.requested_mode = mode
        self.custom_model_path = Path(custom_model_path)
        self.pretrained_weights = pretrained_weights
        self._yolo_model: Any = None
        self._loaded_weights: str | None = None

    def resolve_mode(self) -> str:
        """Determina o modo efetivo de detecção conforme disponibilidade do modelo."""
        if self.requested_mode == "opencv_fallback":
            return "opencv_fallback"
        if self.requested_mode == "custom_yolo":
            return "custom_yolo" if self.custom_model_path.exists() else "yolo_demo"
        if self.requested_mode == "yolo_demo":
            return "yolo_demo"
        # auto
        if self.custom_model_path.exists():
            return "custom_yolo"
        return "yolo_demo"

    def _load_yolo(self, weights_ref: str) -> Any | None:
        if self._yolo_model is not None and self._loaded_weights == weights_ref:
            return self._yolo_model
        try:
            from ultralytics import YOLO

            self._yolo_model = YOLO(weights_ref)
            self._loaded_weights = weights_ref
            return self._yolo_model
        except Exception:
            return None

    def _run_custom_yolo(self, image_bgr: np.ndarray, conf_threshold: float) -> list[Detection]:
        model = self._load_yolo(str(self.custom_model_path))
        if model is None:
            return self._run_opencv_surface_heuristics(image_bgr, conf_threshold, include_obstacles=True)

        results = model.predict(source=image_bgr, conf=conf_threshold, verbose=False)
        detections: list[Detection] = []
        for res in results:
            names = res.names or {}
            boxes = res.boxes
            if boxes is None:
                continue
            for box in boxes:
                cls_id = int(box.cls[0].item())
                conf = float(box.conf[0].item())
                raw_name = str(names.get(cls_id, cls_id))
                category = _normalize_class_name(raw_name, cls_id)
                if not category:
                    continue
                x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
                detections.append(
                    Detection(
                        category=category,
                        confidence=conf,
                        bbox=(x1, y1, x2, y2),
                        source_label=raw_name,
                    )
                )
        return _nms_per_category(detections)

    def _run_yolo_demo(self, image_bgr: np.ndarray, conf_threshold: float) -> tuple[list[Detection], bool]:
        """Combina YOLO pré-treinado (obstáculos) com heurísticas OpenCV (pavimento/desnível)."""
        detections: list[Detection] = []
        yolo_ok = False
        model = self._load_yolo(self.pretrained_weights)
        if model is not None:
            yolo_ok = True
            results = model.predict(source=image_bgr, conf=conf_threshold, verbose=False)
            for res in results:
                names = res.names or {}
                boxes = res.boxes
                if boxes is None:
                    continue
                for box in boxes:
                    cls_id = int(box.cls[0].item())
                    conf = float(box.conf[0].item())
                    raw_name = str(names.get(cls_id, "")).lower()
                    if raw_name in COCO_OBSTACLE_CLASSES:
                        x1, y1, x2, y2 = [float(v) for v in box.xyxy[0].tolist()]
                        detections.append(
                            Detection(
                                category="obstaculo",
                                confidence=conf,
                                bbox=(x1, y1, x2, y2),
                                source_label=f"yolo:{COCO_OBSTACLE_CLASSES[raw_name]}",
                            )
                        )

        surface_dets = self._run_opencv_surface_heuristics(
            image_bgr,
            conf_threshold=conf_threshold,
            include_obstacles=not yolo_ok,
        )
        detections.extend(surface_dets)
        return _nms_per_category(detections), yolo_ok

    def _run_opencv_surface_heuristics(
        self,
        image_bgr: np.ndarray,
        conf_threshold: float,
        *,
        include_obstacles: bool = False,
    ) -> list[Detection]:
        """Analisa textura, bordas e sombras no plano da calçada com OpenCV.

        Serve como protótipo imediato para pavimento danificado e desníveis antes
        do treinamento do modelo YOLO dedicado nas bases de calçadas.
        """
        h, w = image_bgr.shape[:2]
        if h < 40 or w < 40:
            return []

        # Foca nos 75% inferiores (onde normalmente aparece a superfície da calçada)
        roi_y0 = int(h * 0.25)
        roi = image_bgr[roi_y0:, :]
        roi_h, roi_w = roi.shape[:2]
        roi_area = float(roi_h * roi_w)

        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        detections: list[Detection] = []

        # 1) Buracos / áreas escuras irregulares + alta densidade de bordas -> pavimento_danificado
        mean_val = float(np.mean(blurred))
        std_val = float(np.std(blurred))
        dark_thresh = max(25, int(mean_val - 1.15 * std_val))
        _, dark_mask = cv2.threshold(blurred, dark_thresh, 255, cv2.THRESH_BINARY_INV)
        edges = cv2.Canny(blurred, 70, 160)
        combined_damage = cv2.bitwise_or(
            cv2.morphologyEx(dark_mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)),
            cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1),
        )
        combined_damage = cv2.morphologyEx(combined_damage, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))

        contours, _ = cv2.findContours(combined_damage, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for cnt in contours:
            x, y, cw, ch = cv2.boundingRect(cnt)
            box_area = float(cw * ch)
            area_ratio = box_area / roi_area
            if area_ratio < 0.015 or area_ratio > 0.45:
                continue

            patch_edges = edges[y : y + ch, x : x + cw]
            edge_density = float(np.count_nonzero(patch_edges)) / max(1.0, box_area)
            patch_dark = dark_mask[y : y + ch, x : x + cw]
            dark_ratio = float(np.count_nonzero(patch_dark)) / max(1.0, box_area)

            if edge_density < 0.055 and dark_ratio < 0.22:
                continue

            aspect = cw / max(1.0, float(ch))
            # Faixas horizontais longas com sombra forte sugerem placa levantada / desnível
            if aspect >= 2.8 and dark_ratio >= 0.14 and ch < roi_h * 0.28:
                score = min(0.78, 0.34 + 0.9 * dark_ratio + 0.8 * edge_density)
                if score >= conf_threshold:
                    detections.append(
                        Detection(
                            category="desnivel",
                            confidence=round(score, 3),
                            bbox=(float(x), float(y + roi_y0), float(x + cw), float(y + ch + roi_y0)),
                            source_label="opencv:desnivel_sombra",
                        )
                    )
            else:
                score = min(0.82, 0.32 + 1.4 * edge_density + 0.55 * dark_ratio)
                if score >= conf_threshold:
                    detections.append(
                        Detection(
                            category="pavimento_danificado",
                            confidence=round(score, 3),
                            bbox=(float(x), float(y + roi_y0), float(x + cw), float(y + ch + roi_y0)),
                            source_label="opencv:textura_dano",
                        )
                    )

        # 2) Opcional: objetos verticais destacados (fallback sem YOLO) -> obstaculo
        if include_obstacles:
            hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
            sat_mask = cv2.inRange(hsv[:, :, 1], 115, 255)
            sat_mask = cv2.morphologyEx(sat_mask, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
            obs_contours, _ = cv2.findContours(sat_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            img_area = float(h * w)
            for cnt in obs_contours:
                x, y, cw, ch = cv2.boundingRect(cnt)
                ratio = (cw * ch) / img_area
                if 0.025 <= ratio <= 0.45 and ch >= cw * 0.7:
                    score = min(0.72, 0.38 + ratio * 1.4)
                    if score >= conf_threshold:
                        detections.append(
                            Detection(
                                category="obstaculo",
                                confidence=round(score, 3),
                                bbox=(float(x), float(y), float(x + cw), float(y + ch)),
                                source_label="opencv:objeto_destacado",
                            )
                        )

        return _nms_per_category(detections)[:8]

    def detect(
        self,
        image_bgr: np.ndarray,
        *,
        conf_threshold: float = 0.25,
        run_tta_flip: bool = True,
    ) -> DetectionOutcome:
        """Executa a detecção principal e, opcionalmente, a passagem espelhada para a MACVI."""
        effective_mode = self.resolve_mode()
        width = image_bgr.shape[1]

        if effective_mode == "custom_yolo":
            detections = self._run_custom_yolo(image_bgr, conf_threshold)
            flipped_unflipped = None
            if run_tta_flip:
                flipped_img = cv2.flip(image_bgr, 1)
                flipped_raw = self._run_custom_yolo(flipped_img, conf_threshold)
                flipped_unflipped = _unflip_detections_horizontally(flipped_raw, width)
            return DetectionOutcome(
                detections=detections,
                flipped_detections=flipped_unflipped,
                active_mode="custom_yolo",
                mode_notice=f"Modelo YOLO treinado carregado: {self.custom_model_path.name}",
            )

        if effective_mode == "yolo_demo":
            detections, yolo_ok = self._run_yolo_demo(image_bgr, conf_threshold)
            flipped_unflipped = None
            if run_tta_flip:
                flipped_img = cv2.flip(image_bgr, 1)
                flipped_raw, _ = self._run_yolo_demo(flipped_img, conf_threshold)
                flipped_unflipped = _unflip_detections_horizontally(flipped_raw, width)

            if yolo_ok:
                notice = (
                    "Modo Protótipo ativo (YOLO pré-treinado para obstáculos + heurística OpenCV "
                    "para pavimento/desníveis). Treine e salve `models/best.pt` para detecção dedicada."
                )
                return DetectionOutcome(
                    detections=detections,
                    flipped_detections=flipped_unflipped,
                    active_mode="yolo_demo",
                    mode_notice=notice,
                )

            return DetectionOutcome(
                detections=detections,
                flipped_detections=flipped_unflipped,
                active_mode="opencv_fallback",
                mode_notice=(
                    "Pesos YOLO indisponíveis no momento — operando em modo OpenCV offline "
                    "para demonstração."
                ),
            )

        # opencv_fallback explícito
        detections = self._run_opencv_surface_heuristics(
            image_bgr,
            conf_threshold=conf_threshold,
            include_obstacles=True,
        )
        flipped_unflipped = None
        if run_tta_flip:
            flipped_img = cv2.flip(image_bgr, 1)
            flipped_raw = self._run_opencv_surface_heuristics(
                flipped_img,
                conf_threshold=conf_threshold,
                include_obstacles=True,
            )
            flipped_unflipped = _unflip_detections_horizontally(flipped_raw, width)

        return DetectionOutcome(
            detections=detections,
            flipped_detections=flipped_unflipped,
            active_mode="opencv_fallback",
            mode_notice="Modo OpenCV offline selecionado (sem inferência de pesos YOLO).",
        )


def annotate_image(image_bgr: np.ndarray, detections: list[Detection]) -> np.ndarray:
    """Desenha caixas delimitadoras, rótulos e marcações de incerteza MACVI com OpenCV."""
    canvas = image_bgr.copy()
    h, w = canvas.shape[:2]
    thickness = max(2, int(round(min(h, w) / 260)))
    font_scale = max(0.5, min(0.95, min(h, w) / 900.0))

    for idx, det in enumerate(detections, start=1):
        spec = CATEGORIES.get(det.category)
        color = spec.color_bgr if spec else (0, 200, 255)
        label_name = spec.label if spec else det.category

        x1, y1, x2, y2 = [int(round(v)) for v in det.bbox]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w - 1, x2), min(h - 1, y2)

        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)

        # Destaque visual extra quando a MACVI sinalizou incerteza nessa caixa
        tag = f"#{idx} {label_name} {det.confidence:.0%}"
        if det.is_uncertain:
            tag += " [MACVI?]"
            cv2.rectangle(
                canvas,
                (max(0, x1 - 3), max(0, y1 - 3)),
                (min(w - 1, x2 + 3), min(h - 1, y2 + 3)),
                (0, 215, 255),
                1,
            )

        (tw, th), baseline = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
        text_y = y1 - 8 if y1 - th - 12 >= 0 else min(h - 6, y1 + th + 10)
        bg_top = max(0, text_y - th - 6)
        bg_bottom = min(h - 1, text_y + baseline + 2)
        bg_right = min(w - 1, x1 + tw + 10)

        cv2.rectangle(canvas, (x1, bg_top), (bg_right, bg_bottom), color, -1)
        cv2.putText(
            canvas,
            tag,
            (x1 + 5, text_y - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    return canvas
