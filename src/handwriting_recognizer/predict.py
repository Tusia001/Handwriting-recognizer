"""Prosty skrypt CLI do odczytywania pisma odręcznego z pojedynczego obrazka albo całego folderu."""

import argparse
from pathlib import Path

import torch
from PIL import Image
from transformers import TrOCRProcessor, VisionEncoderDecoderModel

from handwriting_recognizer.config import TrainConfig


def predict_images(
    paths: list[Path],
    checkpoint_dir: Path,
    num_beams: int = 4,
    max_new_tokens: int = 32,
) -> list[tuple[Path, str]]:
    """Odczytuje tekst z listy ścieżek do obrazków za pomocą naszego wytrenowanego modelu."""
    # Sprawdzamy czy jest GPU (CUDA), jeśli nie to odpalamy na zwykłym procesorze (CPU)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Ładujemy zapisany procesor i model z folderu checkpoints/trocr-polish/
    processor = TrOCRProcessor.from_pretrained(checkpoint_dir)
    model = VisionEncoderDecoderModel.from_pretrained(
        checkpoint_dir, use_kernels=False
    ).to(device)
    # Tryb ewaluacji - wyłącza dropout i inne mechanizmy potrzebne tylko w trakcie treningu
    model.eval()

    results: list[tuple[Path, str]] = []
    # torch.no_grad() wyłącza liczenie gradientów, bo robimy samą predykcję (szybciej i mniej RAM/VRAM)
    with torch.no_grad():
        for p in paths:
            # Otwieramy obrazek i konwertujemy do RGB (3 kanały, nawet jeśli skan był czarno-biały)
            image = Image.open(p).convert("RGB")
            # Processor skaluje obrazek do formatu wejściowego ViT (384x384), normalizuje piksele
            # i zwraca tensor o kształcie [1, 3, 384, 384], który od razu przerzucamy na GPU/CPU
            pixel_values = processor(images=image, return_tensors="pt").pixel_values.to(
                device
            )
            # Dekoder generuje sekwencję ID tokenów;
            # num_beams=4 oznacza Beam Search (sprawdza 4 najbardziej obiecujące ścieżki naraz)
            generated_ids = model.generate(
                pixel_values, max_new_tokens=max_new_tokens, num_beams=num_beams
            )
            # Zamieniamy wygenerowane ID z powrotem na polski napis (pomijając tokeny specjalne <s>, </s>)
            text = processor.batch_decode(generated_ids, skip_special_tokens=True)[0]
            results.append((p, text.strip()))
    return results


def main() -> None:
    """Punkt wejścia z linii poleceń: przyjmuje ścieżkę do pliku lub folderu."""
    parser = argparse.ArgumentParser(
        description="Recognize Polish handwriting from an image or directory"
    )
    parser.add_argument("input_path", type=Path, help="Path to an image or directory")
    parser.add_argument(
        "--checkpoint-dir", type=Path, default=TrainConfig.checkpoint_dir
    )
    parser.add_argument("--num-beams", type=int, default=4)
    args = parser.parse_args()

    # Jeśli użytkownik podał folder, bierzemy wszystkie pliki graficzne z tego folderu (posortowane po nazwie)
    if args.input_path.is_dir():
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        img_paths = sorted(
            p for p in args.input_path.iterdir() if p.suffix.lower() in exts
        )
    else:
        # W przeciwnym razie traktujemy input_path jako pojedynczy plik
        img_paths = [args.input_path]

    # Jeśli nic nie znaleziono (np. pusty folder albo literówka w ścieżce), rzucamy czytelny błąd
    if not img_paths:
        raise FileNotFoundError(f"No images found at {args.input_path}")

    # Wywołujemy predykcję i wypisujemy wynik dla każdego obrazka w formacie "nazwa_pliku: tekst"
    for path, text in predict_images(
        img_paths, checkpoint_dir=args.checkpoint_dir, num_beams=args.num_beams
    ):
        print(f"{path.name}: {text}")


if __name__ == "__main__":
    main()
