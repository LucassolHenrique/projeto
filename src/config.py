"""Configurações centrais do projeto de detecção de problemas em calçadas."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
UPLOADS_DIR = DATA_DIR / "uploads"
MODELS_DIR = BASE_DIR / "models"
DEFAULT_DB_PATH = DATA_DIR / "occurrences.db"
CUSTOM_MODEL_PATH = MODELS_DIR / "best.pt"

# Coordenadas padrão (São Paulo - referência do Project Sidewalk)
DEFAULT_MAP_CENTER = (-23.55052, -46.633308)
DEFAULT_MAP_ZOOM = 13


@dataclass(frozen=True)
class CategorySpec:
    id: int
    key: str
    label: str
    description: str
    color_hex: str
    color_bgr: tuple[int, int, int]
    folium_color: str
    folium_icon: str


CATEGORIES: dict[str, CategorySpec] = {
    "pavimento_danificado": CategorySpec(
        id=0,
        key="pavimento_danificado",
        label="Pavimento Danificado",
        description="Buracos, rachaduras, piso quebrado ou placas ausentes.",
        color_hex="#E53935",
        color_bgr=(53, 57, 229),
        folium_color="red",
        folium_icon="exclamation-triangle",
    ),
    "desnivel": CategorySpec(
        id=1,
        key="desnivel",
        label="Desnível",
        description="Placas levantadas, degraus abruptos e diferenças de altura.",
        color_hex="#FB8C00",
        color_bgr=(0, 140, 251),
        folium_color="orange",
        folium_icon="arrows-v",
    ),
    "obstaculo": CategorySpec(
        id=2,
        key="obstaculo",
        label="Obstáculo",
        description="Objetos, postes, entulho ou veículos que bloqueiam a passagem.",
        color_hex="#8E24AA",
        color_bgr=(170, 36, 142),
        folium_color="purple",
        folium_icon="ban",
    ),
}

CATEGORY_ID_TO_KEY: dict[int, str] = {spec.id: key for key, spec in CATEGORIES.items()}
CATEGORY_KEYS: list[str] = list(CATEGORIES.keys())

REVIEW_STATUS_LABELS: dict[str, str] = {
    "auto_aprovado": "Aprovado automaticamente (MACVI)",
    "pendente": "Aguardando revisão humana (MACVI)",
    "aprovado": "Confirmado por revisor",
    "corrigido": "Corrigido por revisor",
    "rejeitado": "Rejeitado (falso positivo)",
    "sem_ocorrencias": "Sem problemas detectados",
}

MACVI_STATUS_LABELS: dict[str, str] = {
    "aprovado_auto": "Confiável",
    "revisao_humana": "Revisão Humana Recomendada",
    "sem_ocorrencias": "Sem Ocorrências",
}


@dataclass
class MacviConfig:
    """Parâmetros ajustáveis da camada experimental MACVI."""

    min_detection_conf: float = 0.25
    high_confidence_threshold: float = 0.65
    iou_conflict_threshold: float = 0.50
    max_box_area_ratio: float = 0.72
    max_detections_per_image: int = 12
    min_sharpness_laplacian: float = 55.0
    min_brightness: float = 42.0
    max_brightness: float = 220.0
    enable_tta_consistency: bool = True
    tta_min_iou: float = 0.40
    tta_max_conf_delta: float = 0.25


def ensure_directories() -> None:
    """Garante que os diretórios de dados e modelos existam."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
