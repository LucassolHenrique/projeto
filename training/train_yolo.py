"""Script de treinamento e validação do modelo YOLO para problemas em calçadas.

Ao finalizar o treino, copia automaticamente o melhor peso (`best.pt`) para `models/best.pt`,
permitindo que o aplicativo Streamlit passe a usar o modelo treinado imediatamente.

Exemplo de uso:
  python training/train_yolo.py --data data/dataset/dataset.yaml --epochs 50 --model yolo11n.pt
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CUSTOM_MODEL_PATH, ensure_directories


def main() -> None:
    parser = argparse.ArgumentParser(description="Treina um modelo YOLO nas 3 categorias de calçadas.")
    parser.add_argument(
        "--data",
        type=Path,
        default=PROJECT_ROOT / "training" / "dataset.yaml",
        help="Caminho para o arquivo dataset.yaml.",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolo11n.pt",
        help="Peso base Ultralytics (ex.: yolo11n.pt, yolo11s.pt, yolov8n.pt).",
    )
    parser.add_argument("--epochs", type=int, default=50, help="Número de épocas de treinamento.")
    parser.add_argument("--imgsz", type=int, default=640, help="Resolução de entrada.")
    parser.add_argument("--batch", type=int, default=16, help="Tamanho do batch.")
    parser.add_argument("--device", type=str, default="", help="Dispositivo ('0' para GPU, 'cpu' ou vazio para auto).")
    parser.add_argument("--name", type=str, default="calcadas_yolo", help="Nome do experimento.")
    args = parser.parse_args()

    if not args.data.exists():
        raise FileNotFoundError(
            f"Arquivo de dataset não encontrado: {args.data}. "
            "Execute `python training/prepare_dataset.py` primeiro."
        )

    from ultralytics import YOLO

    ensure_directories()
    model = YOLO(args.model)
    train_kwargs = {
        "data": str(args.data.resolve()),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "project": str(PROJECT_ROOT / "runs" / "detect"),
        "name": args.name,
    }
    if args.device:
        train_kwargs["device"] = args.device

    results = model.train(**train_kwargs)

    # Validação no split de validação
    metrics = model.val(data=str(args.data.resolve()))
    print("\n=== Métricas de Validação ===")
    print(f"mAP@50:    {metrics.box.map50:.4f}")
    print(f"mAP@50-95: {metrics.box.map:.4f}")
    print(f"Precisão:  {metrics.box.mp:.4f}")
    print(f"Recall:    {metrics.box.mr:.4f}")

    best_weights = Path(results.save_dir) / "weights" / "best.pt"
    if best_weights.exists():
        shutil.copy2(best_weights, CUSTOM_MODEL_PATH)
        print(f"\nMelhor modelo copiado para: {CUSTOM_MODEL_PATH}")
        print("O aplicativo Streamlit já carregará este modelo automaticamente!")
    else:
        print(f"\nAviso: arquivo best.pt não encontrado em {best_weights}")


if __name__ == "__main__":
    main()
