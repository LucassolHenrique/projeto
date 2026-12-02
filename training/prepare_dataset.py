"""Padroniza e remapeia datasets no formato YOLO (ex.: Roboflow Sidewalk Damage)
para as 3 categorias oficiais do projeto:
  0: pavimento_danificado (buracos, rachaduras, piso quebrado, placas ausentes)
  1: desnivel (placas levantadas, degraus, diferenças de altura)
  2: obstaculo (objetos, barreiras ou mobiliário bloqueando a passagem)

Exemplo de uso:
  python training/prepare_dataset.py --source ./downloads/sidewalk-damage-roboflow --output ./data/dataset
"""

from __future__ import annotations

import argparse
import shutil
import sys
from collections import Counter
from pathlib import Path

import yaml

# Permite executar o script diretamente a partir da raiz do projeto
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CATEGORIES
from src.detector import CLASS_NAME_ALIASES

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def load_source_class_names(source_dir: Path) -> dict[int, str]:
    """Lê o arquivo data.yaml do dataset de origem (padrão Roboflow/Ultralytics)."""
    yaml_candidates = [source_dir / "data.yaml", source_dir / "dataset.yaml"]
    yaml_path = next((p for p in yaml_candidates if p.exists()), None)
    if yaml_path is None:
        raise FileNotFoundError(
            f"Nenhum arquivo data.yaml ou dataset.yaml encontrado em {source_dir}"
        )

    data = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    names = data.get("names", {})
    if isinstance(names, list):
        return {idx: str(name) for idx, name in enumerate(names)}
    if isinstance(names, dict):
        return {int(k): str(v) for k, v in names.items()}
    raise ValueError("Campo `names` inválido em data.yaml.")


def build_id_remapping(source_names: dict[int, str]) -> tuple[dict[int, int], list[str]]:
    """Mapeia IDs das classes originais para os IDs (0, 1, 2) do projeto."""
    remap: dict[int, int] = {}
    unmapped: list[str] = []

    for src_id, raw_name in source_names.items():
        norm = raw_name.strip().lower().replace("-", "_").replace(" ", "_")
        target_key = CLASS_NAME_ALIASES.get(norm)
        if target_key and target_key in CATEGORIES:
            remap[src_id] = CATEGORIES[target_key].id
        else:
            unmapped.append(f"{src_id}:{raw_name}")

    return remap, unmapped


def remap_split(
    source_dir: Path,
    output_dir: Path,
    split_name: str,
    id_remap: dict[int, int],
) -> tuple[int, Counter[int]]:
    """Copia imagens e reescreve labels YOLO remapeados para um split (train/val/test)."""
    split_aliases = {
        "train": ["train"],
        "val": ["valid", "val"],
        "test": ["test"],
    }

    src_images_dir = None
    src_labels_dir = None
    for alias in split_aliases[split_name]:
        cand_img_a = source_dir / alias / "images"
        cand_lbl_a = source_dir / alias / "labels"
        cand_img_b = source_dir / "images" / alias
        cand_lbl_b = source_dir / "labels" / alias
        if cand_img_a.exists():
            src_images_dir, src_labels_dir = cand_img_a, cand_lbl_a
            break
        if cand_img_b.exists():
            src_images_dir, src_labels_dir = cand_img_b, cand_lbl_b
            break

    if src_images_dir is None:
        return 0, Counter()

    dst_img_dir = output_dir / "images" / split_name
    dst_lbl_dir = output_dir / "labels" / split_name
    dst_img_dir.mkdir(parents=True, exist_ok=True)
    dst_lbl_dir.mkdir(parents=True, exist_ok=True)

    copied_images = 0
    class_counter: Counter[int] = Counter()

    for img_path in sorted(src_images_dir.iterdir()):
        if img_path.suffix.lower() not in IMAGE_EXTS:
            continue

        lbl_path = (src_labels_dir / f"{img_path.stem}.txt") if src_labels_dir else None
        new_lines: list[str] = []

        if lbl_path and lbl_path.exists():
            for raw_line in lbl_path.read_text(encoding="utf-8").splitlines():
                parts = raw_line.strip().split()
                if len(parts) < 5:
                    continue
                src_cls = int(float(parts[0]))
                if src_cls not in id_remap:
                    continue
                target_cls = id_remap[src_cls]
                class_counter[target_cls] += 1
                new_lines.append(" ".join([str(target_cls), *parts[1:]]))

        shutil.copy2(img_path, dst_img_dir / img_path.name)
        (dst_lbl_dir / f"{img_path.stem}.txt").write_text(
            "\n".join(new_lines) + ("\n" if new_lines else ""),
            encoding="utf-8",
        )
        copied_images += 1

    return copied_images, class_counter


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Padroniza datasets YOLO para as 3 categorias de calçadas."
    )
    parser.add_argument("--source", type=Path, required=True, help="Diretório do dataset YOLO baixado.")
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "data" / "dataset",
        help="Diretório de saída padronizado (padrão: data/dataset).",
    )
    args = parser.parse_args()

    source_names = load_source_class_names(args.source)
    id_remap, unmapped = build_id_remapping(source_names)

    print("Mapeamento de classes encontrado:")
    for src_id, dst_id in id_remap.items():
        target_name = next(k for k, v in CATEGORIES.items() if v.id == dst_id)
        print(f"  [{src_id}] {source_names[src_id]} -> [{dst_id}] {target_name}")

    if unmapped:
        print("\nClasses ignoradas (adicione em src/detector.py -> CLASS_NAME_ALIASES se quiser incluí-las):")
        for item in unmapped:
            print(f"  - {item}")

    total_counter: Counter[int] = Counter()
    for split in ("train", "val", "test"):
        n_imgs, counts = remap_split(args.source, args.output, split, id_remap)
        total_counter.update(counts)
        print(f"\nSplit '{split}': {n_imgs} imagens | anotações por classe: {dict(counts)}")

    yaml_out = args.output / "dataset.yaml"
    yaml_payload = {
        "path": str(args.output.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": {spec.id: key for key, spec in CATEGORIES.items()},
    }
    yaml_out.write_text(yaml.safe_dump(yaml_payload, sort_keys=False, allow_unicode=True), encoding="utf-8")
    print(f"\nDataset padronizado com sucesso! Configuração salva em: {yaml_out}")
    print(f"Total geral de anotações: {dict(total_counter)}")


if __name__ == "__main__":
    main()
