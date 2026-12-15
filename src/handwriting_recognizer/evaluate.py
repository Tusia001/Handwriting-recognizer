"""Skrypt ewaluacyjny: sprawdza wytrenowany model na odłożonym zbiorze testowym i rysuje wykresy."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

from handwriting_recognizer.config import TrainConfig
from handwriting_recognizer.dataset import HandwritingDataset
from handwriting_recognizer.train import evaluate_loader


def plot_history(history_path: Path, out_path: Path) -> None:
    """Czyta history.json i rysuje dwa wykresy obok siebie: Train Loss oraz Val CER / Exact Match."""
    # Jeśli nie ma pliku history.json albo jest pusty, po prostu pomijamy rysowanie
    if not history_path.exists():
        return
    with history_path.open("r", encoding="utf-8") as f:
        history = json.load(f)
    if not history:
        return

    # Wyciągamy numery epok na oś X
    epochs = [h["epoch"] for h in history]
    # Tworzymy figurę z dwoma wykresami (1 wiersz, 2 kolumny) o rozmiarze 11x4 cale
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))

    # Lewy wykres: jak spadała funkcja straty na treningu w kolejnych epokach
    ax1.plot(epochs, [h["train_loss"] for h in history], marker="o", label="Train Loss")
    ax1.set_title("Training Loss")
    ax1.set_xlabel("Epoch")
    ax1.grid(True, alpha=0.3)
    ax1.legend()

    # Prawy wykres: jak spadał błąd znaków (Val CER) i rosła dokładność całych słów (Val Exact Match)
    ax2.plot(epochs, [h["val_cer"] for h in history], marker="o", label="Val CER")
    ax2.plot(
        epochs,
        [h["val_exact_match"] for h in history],
        marker="s",
        label="Val Exact Match",
    )
    ax2.set_title("Validation Metrics")
    ax2.set_xlabel("Epoch")
    ax2.grid(True, alpha=0.3)
    ax2.legend()

    # tight_layout poprawia marginesy, żeby opisy osi nie nachodziły na siebie
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    # Zamykamy wykres, żeby nie wisiał w pamięci
    plt.close(fig)


def evaluate_test(
    checkpoint_dir: Path,
    output_dir: Path,
    batch_size: int = 32,
    num_beams: int = 4,
    num_workers: int = 2,
) -> dict[str, float]:
    """Ładuje najlepszy zapisany model i testuje go na 1489 nieznanych próbkach testowych."""
    # Sprawdzamy, czy istnieje wygenerowany wcześniej zbiór testowy
    test_csv = output_dir / "splits" / "test.csv"
    if not test_csv.exists():
        raise FileNotFoundError(f"Test split not found at {test_csv}")

    # Wczytujemy test.csv jako czyste napisy (keep_default_na=False + dtype=str),
    # żeby słowa typu "nan" czy "NA" nie zamieniły się w pustą wartość float NaN w pandasie.
    test_df = pd.read_csv(test_csv, keep_default_na=False, dtype=str)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    # Ładujemy procesor i wagi naszego dostrojonego modelu z folderu checkpoints/trocr-polish/
    # (nie z internetu, tylko już z lokalnego checkpointu!).
    processor = TrOCRProcessor.from_pretrained(checkpoint_dir)
    model = VisionEncoderDecoderModel.from_pretrained(
        checkpoint_dir, use_kernels=False
    ).to(device)

    # Tworzymy Dataset testowy (bez augmentacji! chcemy ocenić prawdziwe, nieprzekrzywione obrazki)
    test_ds = HandwritingDataset(
        test_df, processor, max_target_length=32, augment=False
    )
    # DataLoader wczytuje obrazy paczkami po batch_size (domyślnie 32)
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,  # Kolejność musi zostać taka jak w test.csv, żeby potem dopasować nazwy plików
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    # Uruchamiamy generowanie tekstu na całym zbiorze testowym.
    # num_beams=4 oznacza Beam Search: dekoder na każdym kroku pamięta 4 najbardziej prawdopodobne warianty
    # całego słowa zamiast brać tylko 1 najlepszą literę na ślepo (poprawia dokładność).
    metrics, preds, refs = evaluate_loader(
        model,
        processor,
        test_loader,
        device,
        max_new_tokens=32,
        num_beams=num_beams,
        use_amp=use_amp,
    )

    # Zapisujemy końcowe metryki (cer, wer, exact_match, ci_match) do pliku JSON
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "test_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    # Zapisujemy wszystkie predykcje obok prawdziwych etykiet do CSV, żeby móc łatwo przejrzeć błędy modelu
    pred_df = pd.DataFrame(
        {
            "filename": test_df["filename"],
            "ground_truth": refs,
            "prediction": preds,
            "correct": [p.strip() == r.strip() for p, r in zip(preds, refs)],
        }
    )
    # utf-8-sig żeby Excel poprawnie wyświetlał polskie znaki przy otwarciu CSV
    pred_df.to_csv(output_dir / "test_predictions.csv", index=False, encoding="utf-8-sig")

    # Rysujemy wykres z przebiegu treningu (training_curves.png)
    plot_history(output_dir / "history.json", output_dir / "training_curves.png")

    # Wypisujemy podsumowanie w terminalu
    print("=== Test Set Results ===")
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")
    return metrics


if __name__ == "__main__":
    # Obsługa parametrów z linii poleceń (np. --num-beams 4 --batch-size 32)
    parser = argparse.ArgumentParser(description="Evaluate TrOCR on test split")
    parser.add_argument("--checkpoint-dir", type=Path, default=TrainConfig.checkpoint_dir)
    parser.add_argument("--output-dir", type=Path, default=TrainConfig.output_dir)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-beams", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()

    evaluate_test(
        checkpoint_dir=args.checkpoint_dir,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        num_beams=args.num_beams,
        num_workers=args.num_workers,
    )
