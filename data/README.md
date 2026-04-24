# Corpus data

`sample.smi` is a ~40-molecule starter corpus for smoke-testing. For a real
similarity service you'll want to swap it out for something at drug-discovery
scale. Three common options, smallest to largest:

## DrugBank approved drugs (~2.5k molecules)

Good starting scale. Requires (free) academic registration:
<https://go.drugbank.com/releases/latest>. Download the SDF or CSV, convert
to SMILES with RDKit.

## ChEMBL (~2.4M bioactive compounds)

The pragmatic default for virtual-screening-adjacent workflows.

```bash
curl -O https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/latest/chembl_34_chemreps.txt.gz
```

Tab-separated columns: `chembl_id  canonical_smiles  standard_inchi  standard_inchi_key`.
`data_loader.load_smiles(...)` parses this directly when you pass
`smiles_column="canonical_smiles"`.

## ZINC20 / ZINC22 (100M+ purchasable compounds)

Way too big for a single-node FAISS IndexBinaryFlat (~25 GB+ of Morgan bits
alone). If you need this scale, shard the corpus and upgrade to
`IndexBinaryIVF` — out of scope for the current backend.

---

## Uploading a large corpus to the Modal volume

Small corpora (< 50 MB) can ride the `/build_index_from_volume` API after
you `modal volume put` them. For anything bigger, upload directly:

```bash
modal volume put chem-similarity-vol chembl_34_chemreps.txt.gz corpus/chembl.txt.gz
```

Then trigger the build:

```python
import modal
modal.Function.from_name("chem-similarity", "build_index_from_volume").remote(
    corpus_filename="chembl.txt.gz",
    smiles_column="canonical_smiles",
    max_molecules=500_000,  # optional cap for first run
)
```

Expected footprint on the volume:
- Morgan bits:  ~256 B / molecule (2 M mols ≈ 512 MB)
- smiles_db pickle:  ~60-80 MB per 2 M molecules
- Pharm2D:  none (computed on demand per query)
