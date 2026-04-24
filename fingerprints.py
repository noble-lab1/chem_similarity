"""
Fingerprint computation for chemical similarity search.

Terminology (used consistently across this project):
    morgan_fp    : Morgan (ECFP-like) circular fingerprint, RDKit ExplicitBitVect
    pharm2d_fp   : Gobbi 2D pharmacophore fingerprint, RDKit ExplicitBitVect
    packed_bits  : np.uint8 byte array (bits packed 8-per-byte) for FAISS binary index
    tanimoto     : exact Jaccard/Tanimoto similarity on bit vectors

Two-stage search architecture:
    Stage 1 (ANN)      : Morgan packed_bits → FAISS IndexBinaryFlat → top candidates by Hamming
    Stage 2 (rescore)  : candidates → compute both morgan_fp + pharm2d_fp → exact Tanimoto

Only Morgan bits are precomputed (256 B / molecule). Pharm2D fps are computed on demand
for the handful of ANN candidates per query, so the index scales to millions of molecules
without blowing up memory.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Pharm2D import Gobbi_Pharm2D, Generate

MORGAN_RADIUS = 2
MORGAN_N_BITS = 2048


@lru_cache(maxsize=4)
def _morgan_generator(radius: int, n_bits: int):
    return rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)


def smiles_to_mol(smiles: str):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles!r}")
    return mol


def morgan_fp(smiles_or_mol, radius: int = MORGAN_RADIUS, n_bits: int = MORGAN_N_BITS):
    """SMILES (or RDKit Mol) → Morgan ExplicitBitVect for exact Tanimoto."""
    mol = smiles_or_mol if hasattr(smiles_or_mol, "GetNumAtoms") else smiles_to_mol(smiles_or_mol)
    return _morgan_generator(radius, n_bits).GetFingerprint(mol)


def pharm2d_fp(smiles_or_mol):
    """SMILES (or RDKit Mol) → Gobbi 2D pharmacophore ExplicitBitVect (unhashed)."""
    mol = smiles_or_mol if hasattr(smiles_or_mol, "GetNumAtoms") else smiles_to_mol(smiles_or_mol)
    return Generate.Gen2DFingerprint(mol, Gobbi_Pharm2D.factory)


def morgan_fp_to_packed(fp, n_bits: int = MORGAN_N_BITS) -> np.ndarray:
    """Morgan ExplicitBitVect → np.uint8 packed bits (shape: [n_bits // 8])."""
    arr = np.zeros(n_bits, dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(fp, arr)
    return np.packbits(arr)


def tanimoto(fp_a, fp_b) -> float:
    """Exact Tanimoto similarity between two RDKit bit vectors."""
    return DataStructs.TanimotoSimilarity(fp_a, fp_b)
