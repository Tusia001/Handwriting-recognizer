"""Centralna konfiguracja ścieżek i hiperparametrów do treningu i ewaluacji."""

from dataclasses import dataclass
from pathlib import Path


# @dataclass automatycznie generuje __init__ itd. - wygodniejsze niż trzymanie luźnych zmiennych
@dataclass
class TrainConfig:
    """Parametry uczenia i ścieżki do danych/modelu."""

    # Ścieżka do folderu ze zdjęciami wycinków słów i pliku summary.csv
    data_dir: Path = Path("Rozpoznawanie pisma odręcznego dataset/natural_data")
    summary_csv: Path = Path(
        "Rozpoznawanie pisma odręcznego dataset/natural_data/summary.csv"
    )

    # Nazwa gotowego (pretrennowanego) modelu z Hugging Face - TrOCR od Microsoftu
    # Jest to sieć Encoder-Decoder (ViT dla obrazu + RoBERTa jako dekoder tekstu)
    model_name: str = "microsoft/trocr-base-handwritten"

    # Gdzie zapisujemy logi, podziały zbioru, metryki i wykresy
    output_dir: Path = Path("outputs")
    # Gdzie zapisujemy wagi najlepszego wytrenowanego modelu
    checkpoint_dir: Path = Path("checkpoints/trocr-polish")

    # Ziarno losowości, żeby przy każdym uruchomieniu podział i wyniki były powtarzalne
    seed: int = 42
    # Proporcje podziału zbioru: 10% walidacja, 10% test, czyli 80% zostaje na trening
    val_ratio: float = 0.1
    test_ratio: float = 0.1

    # Rozmiar batcha: przy 8GB VRAM na RTX 2060 Super większy batch (np. 16) powodował OOM- brak pamięci
    batch_size: int = 16
    # Przy walidacji/teście nie liczymy gradientów, więc można dać większy batch
    eval_batch_size: int = 32
    # Akumulacja gradientów: np. batch 8 * grad_accum 4 daje efektywny batch = 32
    grad_accum_steps: int = 2
    # Ile razy model przejdzie przez cały zbiór treningowy
    epochs: int = 10
    # Learning rate dla AdamW (typowy do fine-tuningu transformerów, nie za duży żeby nie zepsuć wag)
    lr: float = 5e-5
    # Regularyzacja wag (zapobiega przeuczeniu)
    weight_decay: float = 0.01
    # Pierwsze 10% kroków to łagodne rozgrzewanie lr od 0 do docelowego lr
    warmup_ratio: float = 0.1
    # Najdłuższe słowo w naszym zbiorze ma 19 znaków, więc 32 tokeny w zupełności wystarczą
    max_target_length: int = 32
    # Ile ścieżek sprawdza dekoder przy generowaniu (1 = greedy, 4 = beam search, dokładniejsze)
    num_beams: int = 1
    # Liczba wątków ładujących obrazki w DataLoaderze
    num_workers: int = 2
    # Trening w połowicznej precyzji (fp16) - przyspiesza liczenie na GPU i oszczędza pamięć
    fp16: bool = True
