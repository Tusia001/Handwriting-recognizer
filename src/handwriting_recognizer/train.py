"""Główny skrypt treningowy: fine-tuning pretrennowanego modelu TrOCR na polskim piśmie."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import (
    TrOCRProcessor,
    VisionEncoderDecoderModel,
    get_cosine_schedule_with_warmup,
)

from handwriting_recognizer.config import TrainConfig
from handwriting_recognizer.dataset import HandwritingDataset, load_samples, make_splits
from handwriting_recognizer.metrics import compute_metrics


def set_seed(seed: int) -> None:
    """Ustawia ziarno losowości we wszystkich bibliotekach, żeby wyniki były powtarzalne."""
    # Zwykły generator losowy Pythona (używany np. przez transformacje)
    random.seed(seed)
    # Generator NumPy (używany np. przy podziale zbioru w scikit-learn)
    np.random.seed(seed)
    # Generator PyTorch na CPU
    torch.manual_seed(seed)
    # Generator PyTorch na GPU (dla wszystkich kart CUDA)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# @torch.no_grad() to dekorator, który wyłącza śledzenie operacji pod gradienty (autograd).
# Podczas walidacji nie uczymy modelu, więc oszczędzamy mnóstwo pamięci VRAM i przyspieszamy obliczenia.
@torch.no_grad()
def evaluate_loader(
    model: VisionEncoderDecoderModel,
    processor: TrOCRProcessor,
    loader: DataLoader,
    device: torch.device,
    max_new_tokens: int = 32,
    num_beams: int = 1,
    use_amp: bool = True,
) -> tuple[dict[str, float], list[str], list[str]]:
    """Przepuszcza zbiór walidacyjny/testowy przez model i generuje tekst znak po znaku."""
    # Przełączamy model w tryb ewaluacji: wyłącza dropout (losowe zerowanie neuronów),
    # żeby wyniki były deterministyczne i stabilne.
    model.eval()
    preds: list[str] = []
    refs: list[str] = []

    # Lecimy po kolejnych paczkach (batchach) obrazków; tqdm rysuje pasek postępu w terminalu
    for batch in tqdm(loader, desc="Eval", leave=False):
        # Przenosimy tensory obrazków na GPU; non_blocking=True przyspiesza transfer z pin_memory
        pixel_values = batch["pixel_values"].to(device, non_blocking=True)

        # Kopiujemy etykiety wzorcowe, żeby móc je zdekodować z powrotem na napisy.
        # W Dataset zamieniliśmy tokeny PAD na -100 (dla CrossEntropyLoss), więc tutaj przywracamy
        # prawdziwy pad_token_id, bo tokenizer.batch_decode wywaliłby błąd na wartości -100.
        labels = batch["labels"].clone()
        labels[labels == -100] = processor.tokenizer.pad_token_id

        # Uruchamiamy w fp16 (jeśli GPU dostępne), żeby generowanie szło szybciej
        with torch.amp.autocast("cuda", enabled=use_amp):
            # model.generate() robi autoregresyjne generowanie tekstu:
            # enkoder (ViT) zamienia obraz na cechy, a dekoder (RoBERTa) dopisuje kolejne tokeny
            # aż wygeneruje token końca słowa </s> albo osiągnie limit max_new_tokens.
            generated_ids = model.generate(
                pixel_values,
                max_new_tokens=max_new_tokens,
                num_beams=num_beams,
            )

        # Zamieniamy listy ID tokenów na zwykłe polskie napisy;
        # skip_special_tokens=True wycina znaczniki techniczne typu <s>, </s>, <pad>.
        pred_str = processor.batch_decode(generated_ids, skip_special_tokens=True)
        ref_str = processor.batch_decode(labels, skip_special_tokens=True)
        preds.extend(pred_str)
        refs.extend(ref_str)

    # Na koniec liczymy CER, WER, exact_match i ci_match dla całego zbioru
    return compute_metrics(preds, refs), preds, refs


def train(
    cfg: TrainConfig,
    max_train_samples: int | None = None,
    gradient_checkpointing: bool = False,
) -> None:
    """Cała pętla uczenia (fine-tuningu) modelu TrOCR z zapisem najlepszego checkpointu."""
    set_seed(cfg.seed)

    # Sprawdzamy, czy mamy kartę NVIDIA z CUDA; jeśli nie, program spadnie na CPU (ale na CPU będzie wolno)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # Mieszana precyzja (fp16) ma sens tylko na GPU CUDA
    use_amp = cfg.fp16 and device.type == "cuda"
    print(f"Using device: {device} | AMP fp16: {use_amp} | Model: {cfg.model_name}")

    # 1. Wczytujemy listę wszystkich obrazków i etykiet z summary.csv (powinno być 14881 par)
    df = load_samples(cfg.summary_csv, cfg.data_dir)
    print(f"Loaded {len(df)} valid image-label pairs.")

    # 2. Dzielimy dane na 3 rozłączne części: train (80%), val (10%) i test (10%).
    # Zbiór testowy w ogóle nie bierze udziału w treningu ani wyborze najlepszej epoki!
    split_dir = cfg.output_dir / "splits"
    train_df, val_df, test_df = make_splits(
        df,
        val_ratio=cfg.val_ratio,
        test_ratio=cfg.test_ratio,
        seed=cfg.seed,
        split_dir=split_dir,
    )
    # Opcja pomocnicza do szybkiego testu dymnego (np. --max-train-samples 200), żeby nie czekać 40 minut
    if max_train_samples is not None:
        train_df = train_df.iloc[:max_train_samples].reset_index(drop=True)
    print(
        f"Splits -> train: {len(train_df)}, val: {len(val_df)}, test: {len(test_df)}"
    )

    # 3. Ładujemy procesor (przygotowanie obrazka + tokenizer BPE) oraz wagi pretrennowanego TrOCR.
    # use_kernels=False wyłącza próby pobierania dodatkowych kerneli CUDA z internetu (ważne w trybie offline).
    processor = TrOCRProcessor.from_pretrained(cfg.model_name)
    model = VisionEncoderDecoderModel.from_pretrained(
        cfg.model_name, use_kernels=False
    )

    # VisionEncoderDecoderModel wymaga jawnego wskazania ID tokenów startu i paddingu dla dekodera
    model.config.decoder_start_token_id = processor.tokenizer.cls_token_id
    model.config.pad_token_id = processor.tokenizer.pad_token_id
    model.config.vocab_size = model.config.decoder.vocab_size
    model.generation_config.max_new_tokens = cfg.max_target_length
    model.generation_config.num_beams = cfg.num_beams

    # Gradient checkpointing (oszczędzanie VRAM):
    # Zamiast trzymać w pamięci karty wszystkie pośrednie wyniki z forward(), model pamięta tylko wybrane punkty
    # i w trakcie backward() przelicza resztę na bieżąco. Trochę wolniej, ale bez tego na 8GB VRAM był OOM!
    if gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False  # use_cache koliduje z gradient checkpointing podczas treningu

    # Przenosimy wszystkie wagi modelu do pamięci karty graficznej (VRAM)
    model.to(device)

    # 4. Tworzymy Datasety i DataLoadery.
    # Na zbiorze treningowym włączamy augment=True (lekkie przekrzywienia i zmiana jasności), na walidacji False.
    train_ds = HandwritingDataset(
        train_df, processor, max_target_length=cfg.max_target_length, augment=True
    )
    val_ds = HandwritingDataset(
        val_df, processor, max_target_length=cfg.max_target_length, augment=False
    )

    # DataLoader składa pojedyncze próbki w batche i ładuje je równolegle w tle (num_workers).
    # shuffle=True miesza kolejność w każdej epoce, żeby model nie uczył się kolejności plików.
    # pin_memory=True rezerwuje pamięć RAM pod szybszy transfer na GPU; persistent_workers utrzymuje procesy między epokami.
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(cfg.num_workers > 0),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.eval_batch_size,
        shuffle=False,  # Przy walidacji nie musimy tasować
        num_workers=cfg.num_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(cfg.num_workers > 0),
    )

    # 5. Konfiguracja optymalizatora i harmonogramu współczynnika uczenia (learning rate).
    # AdamW to ulepszony Adam z poprawnym weight_decay (regularyzacja wag przeciw przeuczeniu).
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
    )
    # Liczymy ile razy faktycznie zaktualizujemy wagi (uwzględniając akumulację gradientów)
    steps_per_epoch = max(1, len(train_loader) // cfg.grad_accum_steps)
    total_steps = steps_per_epoch * cfg.epochs
    warmup_steps = int(total_steps * cfg.warmup_ratio)
    # Cosine schedule: przez warmup_steps lr rośnie liniowo od 0 do cfg.lr, a potem spada po krzywej cosinusowej do 0
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
    )
    # GradScaler skaluje wartość funkcji straty w fp16, żeby bardzo małe gradienty nie zamieniły się w 0 (underflow)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # Tworzymy foldery na checkpointy i logi, jeśli jeszcze nie istnieją
    cfg.checkpoint_dir.mkdir(parents=True, exist_ok=True)
    cfg.output_dir.mkdir(parents=True, exist_ok=True)

    # Zmienna do śledzenia najlepszego dotąd wyniku CER na walidacji (na starcie nieskończoność)
    best_cer = float("inf")
    history: list[dict[str, float | int]] = []

    # 6. Główna pętla treningowa po kolejnych epokach
    for epoch in range(1, cfg.epochs + 1):
        # Przełączamy model w tryb treningowy (włącza m.in. dropout)
        model.train()
        running_loss = 0.0
        # Zerujemy gradienty na start epoki (set_to_none=True jest szybsze i oszczędza pamięć niż zerowanie tensorów)
        optimizer.zero_grad(set_to_none=True)

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{cfg.epochs}")
        for step, batch in enumerate(pbar, start=1):
            # Wrzucamy aktualny batch obrazków i tokenów docelowych na GPU
            pixel_values = batch["pixel_values"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)

            # Przejście w przód (forward pass) w mieszanej precyzji fp16:
            # Model sam liczy funkcję straty CrossEntropyLoss między przewidzianymi a prawdziwymi tokenami.
            with torch.amp.autocast("cuda", enabled=use_amp):
                outputs = model(pixel_values=pixel_values, labels=labels)
                # Dzielimy loss przez grad_accum_steps, bo gradienty z kilku kroków się sumują,
                # więc bez dzielenia efektywny gradient byłby grad_accum_steps razy za duży.
                loss = outputs.loss / cfg.grad_accum_steps

            # Propagacja wsteczna (backward pass): liczy gradienty wag i dopisuje je do param.grad
            scaler.scale(loss).backward()
            # Do logowania zbieramy oryginalny (niepodzielony) loss z tego batcha
            running_loss += outputs.loss.item()

            # Co grad_accum_steps batchy (albo na samym końcu epoki) robimy faktyczną aktualizację wag
            if step % cfg.grad_accum_steps == 0 or step == len(train_loader):
                # Odskalowujemy gradienty przed przycinaniem ich normy
                scaler.unscale_(optimizer)
                # Gradient clipping: przycinamy łączną normę gradientów do 1.0, żeby pojedynczy dziwny przykład
                # nie rozwalił wag ("wybuch gradientów")
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                # Aktualizacja wag modelu
                scaler.step(optimizer)
                scaler.update()
                # Przesunięcie harmonogramu learning rate o jeden krok
                scheduler.step()
                # Czyścimy gradienty przed kolejną serią akumulacji
                optimizer.zero_grad(set_to_none=True)

            # Aktualizujemy średni loss wyświetlany na bieżąco na pasku postępu tqdm
            pbar.set_postfix(loss=f"{running_loss / step:.4f}")

        avg_loss = running_loss / max(1, len(train_loader))

        # Po zakończeniu epoki sprawdzamy jakość modelu na zbiorze walidacyjnym (1488 próbek)
        val_metrics, _, _ = evaluate_loader(
            model,
            processor,
            val_loader,
            device,
            max_new_tokens=cfg.max_target_length,
            num_beams=cfg.num_beams,
            use_amp=use_amp,
        )

        # Zbieramy wyniki z tej epoki do słownika
        record = {
            "epoch": epoch,
            "train_loss": round(avg_loss, 5),
            "val_cer": round(val_metrics["cer"], 5),
            "val_wer": round(val_metrics["wer"], 5),
            "val_exact_match": round(val_metrics["exact_match"], 5),
            "val_ci_match": round(val_metrics["ci_match"], 5),
        }
        history.append(record)
        print(
            f"[Epoch {epoch}/{cfg.epochs}] "
            f"loss={avg_loss:.4f} | val_CER={val_metrics['cer']:.4f} | "
            f"val_WER={val_metrics['wer']:.4f} | "
            f"exact={val_metrics['exact_match']:.4f}"
        )

        # Zapisujemy historię po każdej epoce do pliku JSON (żeby mieć podgląd i dane do wykresów)
        with (cfg.output_dir / "history.json").open("w", encoding="utf-8") as f:
            json.dump(history, f, indent=2)

        # Early-best checkpointing: zapisujemy wagi TYLKO jeśli model pobił dotychczasowy najlepszy val_CER.
        # Dzięki temu nawet jakby w późniejszej epoce model się przeuczył, zostaje nam najlepsza wersja!
        if val_metrics["cer"] < best_cer:
            best_cer = val_metrics["cer"]
            processor.save_pretrained(cfg.checkpoint_dir)
            model.save_pretrained(cfg.checkpoint_dir)
            print(f"  -> Saved new best checkpoint (val_CER={best_cer:.4f})")


def parse_args() -> argparse.Namespace:
    """Definiuje flagi, które można podać w terminalu przy uruchamianiu treningu."""
    parser = argparse.ArgumentParser(description="Train TrOCR on Polish handwriting")
    parser.add_argument("--model-name", type=str, default=TrainConfig.model_name)
    parser.add_argument("--epochs", type=int, default=TrainConfig.epochs)
    parser.add_argument("--batch-size", type=int, default=TrainConfig.batch_size)
    parser.add_argument(
        "--eval-batch-size", type=int, default=TrainConfig.eval_batch_size
    )
    parser.add_argument("--grad-accum", type=int, default=TrainConfig.grad_accum_steps)
    parser.add_argument("--lr", type=float, default=TrainConfig.lr)
    parser.add_argument("--num-workers", type=int, default=TrainConfig.num_workers)
    parser.add_argument("--gradient-checkpointing", action="store_true")
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument(
        "--checkpoint-dir", type=Path, default=TrainConfig.checkpoint_dir
    )
    parser.add_argument("--output-dir", type=Path, default=TrainConfig.output_dir)
    return parser.parse_args()


if __name__ == "__main__":
    # Na Windowsie multiprocessing w DataLoader (num_workers > 0) wymaga ochrony if __name__ == "__main__",
    # inaczej procesy potomne wpadłyby w nieskończoną pętlę importowania tego pliku.
    args = parse_args()
    config = TrainConfig(
        model_name=args.model_name,
        epochs=args.epochs,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        grad_accum_steps=args.grad_accum,
        lr=args.lr,
        num_workers=args.num_workers,
        checkpoint_dir=args.checkpoint_dir,
        output_dir=args.output_dir,
    )
    train(
        config,
        max_train_samples=args.max_train_samples,
        gradient_checkpointing=args.gradient_checkpointing,
    )
