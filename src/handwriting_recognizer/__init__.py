"""Pakiet do rozpoznawania polskiego pisma odręcznego (TrOCR)."""

import os
from pathlib import Path

# Ustawiamy folder cache dla Hugging Face na dysku E: (w folderze projektu),
# bo na dysku C: było za mało miejsca i pobieranie modelu wywalało błąd.
# setdefault znaczy: ustaw tylko jeśli zmienna nie była wcześniej ustawiona.
os.environ.setdefault("HF_HOME", str(Path(".cache/huggingface").resolve()))

# Wyłączamy irytujące ostrzeżenie na Windowsie o braku symlinków w cache HF
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
