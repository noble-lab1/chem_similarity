# Chemical Similarity Search

Fast Tanimoto similarity search over a SMILES corpus, backed by Modal +
FAISS + RDKit. Designed as the similarity-retrieval front end of a
docking / drug-discovery pipeline.

## Architecture

```
query SMILES
    │
    ▼
Morgan fingerprint  (RDKit, 2048-bit ECFP4-like)
    │
    ▼
Stage 1: FAISS IndexBinaryFlat  →  Hamming ANN, top_k * prune_factor candidates
    │
    ▼
Stage 2: For each candidate, compute morgan_fp + pharm2d_fp,
         exact Tanimoto on both channels
    │
    ▼
combined_score = morgan_weight·morgan_tanimoto + pharm2d_weight·pharm2d_tanimoto
    │
    ▼
top_k results ranked by combined_score
```

Only Morgan bits (256 B / molecule) are precomputed and persisted. Pharm2D
fingerprints are generated on demand for the small set of ANN candidates per
query, so the index scales to millions of molecules without a multi-GB
Pharm2D table in the volume.

## Layout

```
chem_similarity/
├── modal_backend.py     # Modal app (index build, search, web API)
├── fingerprints.py      # SMILES → Morgan / Pharm2D / packed bits / Tanimoto
├── data_loader.py       # .smi / .csv / .tsv / .gz corpus parsing
├── data/
│   ├── sample.smi       # ~40 molecules for smoke tests
│   └── README.md        # how to plug in ChEMBL / ZINC
├── frontend/
│   └── index.html       # minimal single-page UI
├── requirements.txt
└── README.md
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
modal setup   # one-time auth
```

## Deploy

```bash
modal deploy modal_backend.py
```

This registers the `chem-similarity` app and exposes `web_app` as a public
HTTPS endpoint. Modal prints the URL after deploy; the search path is
`<url>/search`.

## Build the index

**Small corpora (local file, smoke test):**

```bash
modal run modal_backend.py::main --corpus-path data/sample.smi
```

**Large corpora (ChEMBL-scale):**

1. Upload the SMILES file to the volume:
   ```bash
   modal volume put chem-similarity-vol chembl_34_chemreps.txt.gz corpus/chembl.txt.gz
   ```
2. Trigger the build:
   ```bash
   modal run modal_backend.py::build_index_from_volume \
     --corpus-filename chembl.txt.gz \
     --smiles-column canonical_smiles
   ```

See `data/README.md` for source URLs and expected footprint.

## Query

```bash
curl -X POST https://<your-modal-url>/search \
  -H "Content-Type: application/json" \
  -d '{"query_smiles": "CC(=O)Oc1ccccc1C(=O)O", "top_k": 10}'
```

Or open `frontend/index.html` in a browser and paste the endpoint URL.

Response shape:

```json
{
  "query_smiles": "CC(=O)Oc1ccccc1C(=O)O",
  "db_size": 500000,
  "prune_k": 100,
  "weights": {"morgan": 0.6, "pharm2d": 0.4},
  "results": [
    {
      "rank": 1,
      "smiles": "CC(=O)Oc1ccccc1C(=O)O",
      "morgan_tanimoto": 1.0,
      "pharm2d_tanimoto": 1.0,
      "combined_score": 1.0
    }
  ]
}
```

## Tuning

| Parameter | Default | When to change |
|-----------|---------|----------------|
| `top_k` | 10 | final result count |
| `prune_factor` | 10 | raise for better recall on distant hits; lowers query speed roughly linearly |
| `morgan_weight` | 0.6 | raise to reward scaffold/substructure overlap |
| `pharm2d_weight` | 0.4 | raise to reward pharmacophore similarity (useful for scaffold hopping) |

## Downstream: handing off to docking

The `results` list is ready to feed into a docking pipeline — each entry
carries its SMILES plus two similarity channels so you can filter before
paying for 3D pose generation. Typical next step: threshold on
`combined_score`, pass the survivors to a protein-ligand scoring function
(AutoDock Vina, Glide, AlphaFold3-based workers, etc.).
