"""Ładowanie zbioru z summary.csv, podział na train/val/test i Dataset dla PyTorcha."""

import csv
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from torchvision import transforms


def load_samples(summary_csv: Path, data_dir: Path) -> pd.DataFrame:
    """Wczytuje nazwy plików i etykiety z pliku summary.csv i sprawdza czy obrazki istnieją."""
    records: list[dict[str, str]] = []
    # utf-8-sig automatycznie ogarnia ewentualny BOM(niewidoczne znaki specjalne na poczatku pliku) na początku pliku CSV z Windowsa/Excela
    with summary_csv.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.reader(f):
            # Pomijamy puste albo uszkodzone wiersze (każdy powinien mieć 2 kolumny: plik, tekst)
            if len(row) < 2:
                continue
            filename, text = row[0].strip(), row[1].strip()
            if not filename or not text:
                continue
            img_path = data_dir / filename
            # Dodajemy tylko te próbki, dla których faktycznie istnieje plik .jpg na dysku
            if img_path.exists():
                records.append(
                    {
                        "filename": filename,
                        "image_path": str(img_path),
                        "text": text,
                        # Wyciągamy prefix dokumentu przed pierwszym "_" (przydatne do analizy skąd pochodzi skan)
                        "doc_id": filename.split("_")[0],
                    }
                )
    return pd.DataFrame(records)


def make_splits(
    df: pd.DataFrame,
    val_ratio: float = 0.1,
    test_ratio: float = 0.1,
    seed: int = 42,
    split_dir: Path | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Dzieli dane na zbiór treningowy (80%), walidacyjny (10%) i testowy (10%)."""
    # Jeśli podział był już wcześniej wygenerowany i zapisany w outputs/splits/, to go wczytujemy,
    # żeby zawsze testować na dokładnie tym samym zbiorze testowym!
    if split_dir is not None:
        train_p = split_dir / "train.csv"
        val_p = split_dir / "val.csv"
        test_p = split_dir / "test.csv"
        if train_p.exists() and val_p.exists() and test_p.exists():
            # WAŻNE: keep_default_na=False i dtype=str!
            # Bez tego pandas zamienia słowa typu "nan" albo "NA" na float NaN i potem tokenizer wywala błąd
            return (
                pd.read_csv(train_p, keep_default_na=False, dtype=str),
                pd.read_csv(val_p, keep_default_na=False, dtype=str),
                pd.read_csv(test_p, keep_default_na=False, dtype=str),
            )

    # Krok 1: odkładamy 10% danych na zbiór testowy (reszta 90% idzie dalej)
    train_val_df, test_df = train_test_split(
        df, test_size=test_ratio, random_state=seed, shuffle=True
    )
    # Krok 2: z pozostałych 90% wydzielamy 10% całości na walidację (czyli 0.1 / 0.9 ≈ 11.1% z train_val)
    relative_val = val_ratio / (1.0 - test_ratio)
    train_df, val_df = train_test_split(
        train_val_df, test_size=relative_val, random_state=seed, shuffle=True
    )

    # Resetujemy indeksy wierszy od 0, żeby potem iloc[idx] w Dataset działał czysto
    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    # Zapisujemy gotowe pliki CSV na dysk
    if split_dir is not None:
        split_dir.mkdir(parents=True, exist_ok=True)
        train_df.to_csv(split_dir / "train.csv", index=False)
        val_df.to_csv(split_dir / "val.csv", index=False)
        test_df.to_csv(split_dir / "test.csv", index=False)

    return train_df, val_df, test_df


class HandwritingDataset(Dataset):
    """Dataset PyTorch zwracający przetworzony obraz (pixel_values) i tokeny tekstu (labels)."""

    def __init__(
        self,
        df: pd.DataFrame,
        processor,
        max_target_length: int = 32,
        augment: bool = False,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.processor = processor
        self.max_target_length = max_target_length
        self.augment = augment

        # Augmentację włączamy TYLKO na zbiorze treningowym (na walidacji i teście mają być czyste obrazy).
        # Delikatnie przekrzywiamy/skalujemy obraz i zmieniamy jasność, żeby model nie uczył się na pamięć
        # konkretnych pikseli, tylko ogólnego kształtu liter (tło dopełniamy na biało fill=(255,255,255)).
        self.aug_transform = (
            transforms.Compose(
                [
                    transforms.RandomAffine(
                        degrees=2.5,
                        translate=(0.02, 0.03),
                        scale=(0.95, 1.05),
                        shear=2.0,
                        fill=(255, 255, 255),
                    ),
                    transforms.ColorJitter(brightness=0.15, contrast=0.15),
                ]
            )
            if augment
            else None
        )

    def __len__(self) -> int:
        # PyTorch wymaga tej metody - zwraca ile mamy próbek w tym zbiorze
        return len(self.df)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        # Pobieramy jeden wiersz i otwieramy obrazek w trybie RGB (TrOCR oczekuje 3 kanałów)
        row = self.df.iloc[idx]
        image = Image.open(row["image_path"]).convert("RGB")
        if self.aug_transform is not None:
            image = self.aug_transform(image)

        # Processor zmienia rozmiar obrazu (do 384x384 dla ViT) i normalizuje wartości pikseli
        # squeeze(0) usuwa wymiar batcha (z [1, 3, 384, 384] robi [3, 384, 384]), bo DataLoader sam złoży batch
        pixel_values = self.processor(
            images=image, return_tensors="pt"
        ).pixel_values.squeeze(0)

        # Zamieniamy tekst (np. "Józefę") na listę ID tokenów BPE o stałej długości max_target_length
        labels = self.processor.tokenizer(
            str(row["text"]),
            padding="max_length",
            max_length=self.max_target_length,
            truncation=True,
            return_tensors="pt",
        ).input_ids.squeeze(0)

        # W PyTorch funkcja straty CrossEntropyLoss domyślnie ignoruje indeks -100.
        # Zamieniamy więc tokeny dopełnienia (PAD) na -100, żeby model nie uczył się przewidywać pustego tła.
        labels[labels == self.processor.tokenizer.pad_token_id] = -100

        return {"pixel_values": pixel_values, "labels": labels}
