"""Constantes do leitor de CSV."""
from pathlib import Path
from typing import Final

RAW_DIR: Final[Path] = Path("data") / "raw"
CSV_PATTERN: Final[str] = "*.csv"
ENCODING_CANDIDATES: Final[list[str]] = ["utf-8", "latin-1", "cp1252", "iso-8859-1"]
SEPARATOR_CANDIDATES: Final[list[str]] = [";", ",", "\t", "|"]
