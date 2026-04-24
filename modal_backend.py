"""
Chemical Similarity Search — Modal backend.

Two-stage Tanimoto search over a SMILES corpus:

    Stage 1  Morgan packed_bits → FAISS IndexBinaryFlat → top-K Hamming candidates
    Stage 2  Candidates → exact morgan_tanimoto + pharm2d_tanimoto → combined_score

Only Morgan bits are precomputed and persisted; Pharm2D fps are generated on
demand for the handful of ANN candidates per query. This keeps the persistent
index at ~256 bytes per molecule, so multi-million-molecule corpora fit easily
on a single Modal Volume.

Deploy:  modal deploy modal_backend.py
Dev:     modal serve modal_backend.py
"""
from __future__ import annotations

import os
import pickle
from pathlib import Path

import modal

# ---------------------------------------------------------------------------
# Configuration — single source of truth for names, paths, weights
# ---------------------------------------------------------------------------

APP_NAME = "chem-similarity"
VOLUME_NAME = "chem-similarity-vol"
INDEX_DIR = "/data"
MORGAN_INDEX_FILE = "morgan.faiss"
SMILES_DB_FILE = "smiles_db.pkl"
CORPUS_SUBDIR = "corpus"  # place raw corpus uploads at /data/corpus/

MORGAN_N_BITS = 2048
DEFAULT_TOP_K = 10
DEFAULT_PRUNE_FACTOR = 10          # ANN fetches top_k * prune_factor, then rescore
DEFAULT_MORGAN_WEIGHT = 0.6
DEFAULT_PHARM2D_WEIGHT = 0.4

# ---------------------------------------------------------------------------
# Modal image — includes local helpers so the container can import them
# ---------------------------------------------------------------------------

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libxrender1", "libxext6")
    .pip_install(
        "rdkit>=2024.3,<2026",
        "faiss-cpu==1.8.0",
        "numpy>=1.26,<2",
        "packaging",
        "fastapi",
        "python-multipart",
    )
    .add_local_python_source("fingerprints", "data_loader")
    .add_local_file("frontend/index.html", "/root/frontend/index.html")
)

app = modal.App(APP_NAME, image=image)
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


# ---------------------------------------------------------------------------
# Index I/O helpers (run inside Modal containers)
# ---------------------------------------------------------------------------

def _index_paths() -> tuple[Path, Path]:
    base = Path(INDEX_DIR)
    return base / MORGAN_INDEX_FILE, base / SMILES_DB_FILE


def _load_index():
    """Load FAISS binary Morgan index + smiles_db from the volume."""
    import faiss
    morgan_path, smiles_path = _index_paths()
    if not morgan_path.exists() or not smiles_path.exists():
        return None, None
    index = faiss.read_index_binary(str(morgan_path))
    with open(smiles_path, "rb") as f:
        smiles_db = pickle.load(f)
    return index, smiles_db


def _compute_packed(smiles: str):
    """Parallel worker: SMILES → (smiles, packed_bits or None if invalid)."""
    from fingerprints import morgan_fp, morgan_fp_to_packed
    try:
        return smiles, morgan_fp_to_packed(morgan_fp(smiles))
    except (ValueError, Exception):
        return smiles, None


def _build_and_persist(smiles_corpus: list[str], workers: int = 8) -> dict:
    """Compute Morgan packed_bits in parallel, then write FAISS + smiles_db."""
    import numpy as np
    import faiss
    from concurrent.futures import ProcessPoolExecutor

    morgan_path, smiles_path = _index_paths()
    morgan_path.parent.mkdir(parents=True, exist_ok=True)

    total = len(smiles_corpus)
    if total == 0:
        return {"status": "error", "message": "empty corpus", "db_size": 0}

    bits_matrix = np.zeros((total, MORGAN_N_BITS // 8), dtype=np.uint8)
    valid_smiles: list[str] = []
    invalid = 0
    last_report = 0

    print(f"computing Morgan fingerprints for {total:,} SMILES on {workers} workers …")
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, (smi, packed) in enumerate(
            ex.map(_compute_packed, smiles_corpus, chunksize=1000), 1
        ):
            if packed is None:
                invalid += 1
            else:
                bits_matrix[len(valid_smiles)] = packed
                valid_smiles.append(smi)
            if i - last_report >= 100_000:
                last_report = i
                print(f"  … {i:,}/{total:,} processed ({invalid:,} invalid)")

    if not valid_smiles:
        return {"status": "error", "message": "no valid SMILES in corpus", "db_size": 0}

    bits_matrix = bits_matrix[: len(valid_smiles)]
    print(f"building FAISS IndexBinaryFlat over {len(valid_smiles):,} rows …")
    index = faiss.IndexBinaryFlat(MORGAN_N_BITS)
    index.add(bits_matrix)

    print("writing index + smiles_db to volume …")
    faiss.write_index_binary(index, str(morgan_path))
    with open(smiles_path, "wb") as f:
        pickle.dump(valid_smiles, f)
    volume.commit()

    return {
        "status": "built",
        "db_size": len(valid_smiles),
        "invalid_skipped": invalid,
    }


# ---------------------------------------------------------------------------
# Modal functions
# ---------------------------------------------------------------------------

@app.function(volumes={INDEX_DIR: volume}, timeout=3600, cpu=8.0, memory=16384)
def build_index(smiles_corpus: list[str]) -> dict:
    """Rebuild the FAISS Morgan index from an in-memory list of SMILES."""
    return _build_and_persist(smiles_corpus)


@app.function(volumes={INDEX_DIR: volume}, timeout=7200, cpu=8.0, memory=16384)
def fetch_chembl_to_volume(version: int = 35) -> dict:
    """
    Stream the ChEMBL chemreps SMILES dump from EBI FTP directly into the
    Modal volume. No local disk involved; no credentials required (ChEMBL
    is open access).

    Writes to /data/corpus/chembl_{version}_chemreps.txt.gz.
    """
    import urllib.request

    url = (
        f"https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/releases/"
        f"chembl_{version}/chembl_{version}_chemreps.txt.gz"
    )
    dest = Path(INDEX_DIR) / CORPUS_SUBDIR / f"chembl_{version}_chemreps.txt.gz"
    dest.parent.mkdir(parents=True, exist_ok=True)

    if dest.exists() and dest.stat().st_size > 0:
        return {
            "status": "exists",
            "path": str(dest),
            "size_bytes": dest.stat().st_size,
        }

    print(f"downloading {url} …")
    bytes_written = 0
    with urllib.request.urlopen(url, timeout=120) as r, open(dest, "wb") as out:
        while True:
            chunk = r.read(1 << 20)  # 1 MiB
            if not chunk:
                break
            out.write(chunk)
            bytes_written += len(chunk)
            if bytes_written % (50 << 20) < (1 << 20):
                print(f"  … {bytes_written / (1 << 20):.0f} MB")

    volume.commit()
    return {
        "status": "downloaded",
        "path": str(dest),
        "size_bytes": dest.stat().st_size,
    }


@app.function(volumes={INDEX_DIR: volume}, timeout=7200, cpu=8.0, memory=16384)
def build_index_from_volume(
    corpus_filename: str,
    smiles_column: str = "canonical_smiles",
    max_molecules: int | None = None,
) -> dict:
    """
    Build the index from a corpus file already uploaded to the volume, e.g.

        modal volume put chem-similarity-vol chembl_34_chemreps.txt.gz corpus/chembl.txt.gz

    then call with corpus_filename="chembl.txt.gz". This is the path for large
    corpora (ChEMBL, ZINC) where HTTP upload would be impractical.
    """
    from data_loader import load_smiles

    corpus_path = Path(INDEX_DIR) / CORPUS_SUBDIR / corpus_filename
    if not corpus_path.exists():
        return {
            "status": "error",
            "message": f"corpus file not found at {corpus_path}",
        }

    smiles_corpus = load_smiles(
        corpus_path,
        smiles_column=smiles_column,
        max_molecules=max_molecules,
    )
    return _build_and_persist(smiles_corpus)


@app.function(volumes={INDEX_DIR: volume}, timeout=120)
def search(
    query_smiles: str,
    top_k: int = DEFAULT_TOP_K,
    prune_factor: int = DEFAULT_PRUNE_FACTOR,
    morgan_weight: float = DEFAULT_MORGAN_WEIGHT,
    pharm2d_weight: float = DEFAULT_PHARM2D_WEIGHT,
) -> dict:
    """
    Two-stage Tanimoto search:
      1. Morgan Hamming ANN prunes to top_k * prune_factor candidates
      2. Exact Morgan + Pharm2D Tanimoto rescore; combined_score ranks final top_k
    """
    from fingerprints import morgan_fp, pharm2d_fp, morgan_fp_to_packed, tanimoto

    # Validate query
    try:
        q_morgan_fp = morgan_fp(query_smiles)
        q_pharm2d_fp = pharm2d_fp(query_smiles)
    except ValueError as e:
        return {"error": str(e)}

    index, smiles_db = _load_index()
    if index is None:
        return {"error": "no index found — call build_index first"}

    db_size = len(smiles_db)
    prune_k = min(max(top_k * prune_factor, top_k), db_size)

    # Stage 1: Morgan Hamming ANN
    q_packed = morgan_fp_to_packed(q_morgan_fp).reshape(1, -1)
    _, candidate_ids = index.search(q_packed, prune_k)

    # Stage 2: exact Tanimoto rescore on both channels
    results = []
    for idx in candidate_ids[0].tolist():
        if idx < 0:
            continue
        cand_smiles = smiles_db[idx]
        try:
            cand_morgan_fp = morgan_fp(cand_smiles)
            cand_pharm2d_fp = pharm2d_fp(cand_smiles)
        except ValueError:
            continue

        morgan_tanimoto = tanimoto(q_morgan_fp, cand_morgan_fp)
        pharm2d_tanimoto = tanimoto(q_pharm2d_fp, cand_pharm2d_fp)
        combined_score = morgan_weight * morgan_tanimoto + pharm2d_weight * pharm2d_tanimoto

        results.append({
            "smiles": cand_smiles,
            "morgan_tanimoto": round(morgan_tanimoto, 4),
            "pharm2d_tanimoto": round(pharm2d_tanimoto, 4),
            "combined_score": round(combined_score, 4),
        })

    results.sort(key=lambda r: r["combined_score"], reverse=True)
    results = results[:top_k]
    for rank, r in enumerate(results, start=1):
        r["rank"] = rank

    return {
        "query_smiles": query_smiles,
        "db_size": db_size,
        "prune_k": prune_k,
        "weights": {"morgan": morgan_weight, "pharm2d": pharm2d_weight},
        "results": results,
    }


@app.function(volumes={INDEX_DIR: volume}, timeout=60)
def index_status() -> dict:
    """Report whether an index exists and how big it is."""
    morgan_path, smiles_path = _index_paths()
    if not morgan_path.exists() or not smiles_path.exists():
        return {"index": "not built"}
    with open(smiles_path, "rb") as f:
        db_size = len(pickle.load(f))
    return {
        "index": "ready",
        "db_size": db_size,
        "morgan_bytes": morgan_path.stat().st_size,
    }


# ---------------------------------------------------------------------------
# Web API (FastAPI ASGI)
# ---------------------------------------------------------------------------

@app.function(volumes={INDEX_DIR: volume}, timeout=120)
@modal.asgi_app()
def web_app():
    from fastapi import FastAPI
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.responses import HTMLResponse

    api = FastAPI(title="Chemical Similarity Search")
    api.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Load the frontend HTML once at container startup
    _ui_path = Path("/root/frontend/index.html")
    _ui_html = _ui_path.read_text() if _ui_path.exists() else "<h1>UI not bundled</h1>"

    @api.get("/", response_class=HTMLResponse)
    def index():
        return _ui_html

    @api.get("/health")
    def health():
        return index_status.local()

    @api.post("/search")
    def search_endpoint(payload: dict):
        query_smiles = payload.get("query_smiles")
        if not query_smiles:
            return {"error": "missing 'query_smiles' in request body"}
        return search.local(
            query_smiles=query_smiles,
            top_k=int(payload.get("top_k", DEFAULT_TOP_K)),
            prune_factor=int(payload.get("prune_factor", DEFAULT_PRUNE_FACTOR)),
            morgan_weight=float(payload.get("morgan_weight", DEFAULT_MORGAN_WEIGHT)),
            pharm2d_weight=float(payload.get("pharm2d_weight", DEFAULT_PHARM2D_WEIGHT)),
        )

    @api.post("/build_index_from_volume")
    def build_from_volume_endpoint(payload: dict):
        corpus_filename = payload.get("corpus_filename")
        if not corpus_filename:
            return {"error": "missing 'corpus_filename' in request body"}
        return build_index_from_volume.local(
            corpus_filename=corpus_filename,
            smiles_column=payload.get("smiles_column", "canonical_smiles"),
            max_molecules=payload.get("max_molecules"),
        )

    return api


# ---------------------------------------------------------------------------
# Local entrypoint — useful for smoke-testing the pipeline end-to-end
# ---------------------------------------------------------------------------

@app.local_entrypoint()
def main(corpus_path: str = "data/sample.smi", query: str = "CC(=O)Oc1ccccc1C(=O)O"):
    """Build index from a local corpus file, then run a sample query."""
    import json
    from data_loader import load_smiles

    smiles_corpus = load_smiles(corpus_path)
    print(f"Loaded {len(smiles_corpus)} SMILES from {corpus_path}")

    print("Building index...")
    print(json.dumps(build_index.remote(smiles_corpus), indent=2))

    print(f"\nQuery: {query}")
    print(json.dumps(search.remote(query_smiles=query, top_k=5), indent=2))
