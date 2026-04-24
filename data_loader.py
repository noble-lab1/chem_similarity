"""
SMILES corpus loader — handles the common formats you'll encounter when pulling
chemistry datasets (ChEMBL, ZINC, DrugBank, PubChem, custom lists).

Supported:
    .smi / .smi.gz           one SMILES per line (optional name after whitespace)
    .csv / .csv.gz           comma-separated, configurable SMILES column
    .tsv / .tsv.gz / .txt    tab-separated, configurable SMILES column
                             (ChEMBL's chembl_*_chemreps.txt.gz fits here)

Terminology (consistent with the rest of the project):
    smiles_db       list[str] of valid SMILES strings for the corpus
    corpus_path     filesystem path to a SMILES file
    smiles_column   column name when reading CSV/TSV
"""
from __future__ import annotations

import csv
import gzip
from pathlib import Path
from typing import Iterator


def _open_text(path: Path):
    """Open a plain or gzip-compressed text file for reading."""
    if path.suffixes and path.suffixes[-1] == ".gz":
        return gzip.open(path, "rt", encoding="utf-8", errors="replace")
    return open(path, "r", encoding="utf-8", errors="replace")


def _iter_smi(path: Path) -> Iterator[str]:
    with _open_text(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            yield line.split()[0]


def _iter_delimited(path: Path, smiles_column: str, delimiter: str) -> Iterator[str]:
    with _open_text(path) as f:
        reader = csv.DictReader(f, delimiter=delimiter)
        if reader.fieldnames is None:
            return
        # Case-insensitive column match
        col = next(
            (c for c in reader.fieldnames if c.lower() == smiles_column.lower()),
            None,
        )
        if col is None:
            raise ValueError(
                f"Column {smiles_column!r} not found in {path.name}. "
                f"Available: {reader.fieldnames}"
            )
        for row in reader:
            smi = (row.get(col) or "").strip()
            if smi:
                yield smi


def load_smiles(
    corpus_path: str | Path,
    smiles_column: str = "canonical_smiles",
    max_molecules: int | None = None,
) -> list[str]:
    """
    Load SMILES from a corpus file. Returns a list of raw SMILES strings —
    validation happens downstream in the index builder.

    `smiles_column` is used for CSV/TSV inputs; default matches ChEMBL's
    chembl_*_chemreps.txt.gz header. Ignored for .smi files.

    `max_molecules` caps the number of rows read (useful for scaling tests).
    """
    path = Path(corpus_path)
    if not path.exists():
        raise FileNotFoundError(f"Corpus file not found: {path}")

    suffixes = [s.lower() for s in path.suffixes]

    if ".csv" in suffixes:
        iterator = _iter_delimited(path, smiles_column, delimiter=",")
    elif ".tsv" in suffixes or ".txt" in suffixes:
        iterator = _iter_delimited(path, smiles_column, delimiter="\t")
    else:
        iterator = _iter_smi(path)

    smiles_db: list[str] = []
    for smi in iterator:
        smiles_db.append(smi)
        if max_molecules is not None and len(smiles_db) >= max_molecules:
            break
    return smiles_db
