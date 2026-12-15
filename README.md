# Rozpoznawanie polskiego pisma odręcznego (Handwriting Recognizer)

Projekt realizuje zadanie rozpoznawania polskiego pisma odręcznego (imiona, nazwiska, adresy) na zbiorze **14 881** wycinków wyrazów z wykorzystaniem pretrennowanego modelu **TrOCR** (`microsoft/trocr-base-handwritten`) dostrojonego (*fine-tuning*) na posiadanych danych.

> **Uwaga:** Zgodnie z informacją w `polecenia.jpg` (*„brak zgody na udostępnianie danych”*), katalog ze zbiorem danych (`Rozpoznawanie pisma odręcznego dataset/`), prezentacje oraz wagi modelu są wykluczone z repozytorium w `.gitignore`.

## Struktura projektu

```text
handwriting-recognizer/
├── pyproject.toml                  # Konfiguracja projektu i zależności (uv)
├── README.md                       # Dokumentacja projektu
├── .gitignore                      # Wykluczenie danych, wag i plików tymczasowych
└── src/
    └── handwriting_recognizer/
        ├── __init__.py
        ├── config.py               # Parametry treningu i ścieżki
        ├── dataset.py              # Ładowanie summary.csv, podział train/val/test, augmentacja
        ├── metrics.py              # Metryki CER, WER, Exact Match
        ├── train.py                # Fine-tuning TrOCR z AMP (fp16) i zapisem najlepszego modelu
        ├── evaluate.py             # Ewaluacja na zbiorze testowym i wykresy uczenia
        └── predict.py              # Skrypt CLI do rozpoznawania nowych obrazów
```

## Wymagania i instalacja

Projekt wykorzystuje [uv](https://docs.astral.sh/uv/) oraz Python 3.12 z PyTorch CUDA:

```powershell
uv sync
```

## Uruchomienie

### 1. Trening (fine-tuning)

```powershell
.venv\Scripts\python.exe -m handwriting_recognizer.train --epochs 10 --batch-size 16
```

Podział danych (80% train / 10% val / 10% test, `seed=42`) jest zapisywany w `outputs/splits/`. Najlepszy model (według najniższego `val_cer`) trafia do `checkpoints/trocr-polish/`.

### 2. Ewaluacja na zbiorze testowym

```powershell
.venv\Scripts\python.exe -m handwriting_recognizer.evaluate
```

Wyniki zapisywane są w `outputs/test_metrics.json`, `outputs/test_predictions.csv` oraz `outputs/training_curves.png`.

### 3. Predykcja na własnych obrazach

```powershell
.venv\Scripts\python.exe -m handwriting_recognizer.predict sciezka/do/obrazu.jpg
```

## Wyniki (zbiór testowy, 1 489 próbek, `num_beams=4`)

- **CER (Character Error Rate):** `4,82%` (`0.0482`)
- **WER (Word Error Rate):** `17,60%` (`0.1760`)
- **Exact Match:** `82,40%` (`0.8240`)
- **Case-Insensitive Match:** `84,96%` (`0.8496`)

