"""Metryki oceny jakości modelu OCR: CER, WER oraz dokładność całych słów."""

from typing import Sequence

import jiwer


def compute_metrics(
    predictions: Sequence[str], references: Sequence[str]
) -> dict[str, float]:
    """Liczy CER, WER, exact match oraz exact match bez wielkości liter."""
    # Sprawdzamy czy listy mają taką samą długość, żeby nie porównywać złych par
    if len(predictions) != len(references):
        raise ValueError("predictions and references must have the same length")
    if not predictions:
        return {"cer": 0.0, "wer": 0.0, "exact_match": 0.0, "ci_match": 0.0}

    # Usuwamy ewentualne spacje na początku/końcu tekstu
    preds = [p.strip() for p in predictions]
    refs = [r.strip() for r in references]

    # Biblioteka jiwer wyrzuca błąd jeśli wzorzec (reference) jest pusty, więc filtrujemy na wszelki wypadek
    non_empty = [(p, r) for p, r in zip(preds, refs) if r]
    if non_empty:
        ne_preds, ne_refs = zip(*non_empty)
        # CER (Character Error Rate) - odsetek błędnych znaków (wstawienia, usunięcia, zamiany)
        # Im mniej tym lepiej (0.048 oznacza ~4.8% błędnych liter, czyli 95.2% poprawnych znaków)
        cer = float(jiwer.cer(list(ne_refs), list(ne_preds)))
        # WER (Word Error Rate) - odsetek błędnych całych wyrazów
        wer = float(jiwer.wer(list(ne_refs), list(ne_preds)))
    else:
        cer, wer = 0.0, 0.0

    # Dokładne dopasowanie całego słowa (musi się zgadzać co do znaku i wielkości liter)
    exact = sum(p == r for p, r in zip(preds, refs)) / len(refs)
    # To samo, ale ignorujemy wielkość liter (np. "Zamiast" vs "zamiast" zaliczy jako poprawne)
    ci_exact = sum(p.lower() == r.lower() for p, r in zip(preds, refs)) / len(refs)

    return {
        "cer": cer,
        "wer": wer,
        "exact_match": exact,
        "ci_match": ci_exact,
    }
