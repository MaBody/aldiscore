from pathlib import Path

import pytest

from aldiscore.datastructures.ensemble import Ensemble

REPO_ROOT = Path(__file__).resolve().parent.parent
DEMO_DIR = REPO_ROOT / "demo" / "data"


@pytest.fixture(scope="session")
def demo_fasta() -> Path:
    return DEMO_DIR / "protein.0.fasta"


@pytest.fixture(scope="session")
def demo_dir() -> Path:
    """Ensemble of 4 alternative protein alignments of the same 14 sequences."""
    return DEMO_DIR


@pytest.fixture
def demo_ensemble(demo_dir) -> Ensemble:
    # Function-scoped: metrics keep per-instance caches keyed by alignment,
    # a fresh ensemble keeps tests independent of each other.
    return Ensemble.load(demo_dir)


@pytest.fixture(scope="session")
def dna_seqs() -> list[str]:
    return [
        "ATGCGTACGTTAGCATCGATCGATCGTAGCTAGCTAGCTAGGCTAGCTAGCTAGCATCG",
        "ATGCGTACGTTAGCATCGATCGATCGTAGCTAGCTAGCTAGGCTAGCTAGCTAGCTTCG",
        "ATGCGTACGTTAGCATCGATCGATCGTAGCTAGCTTGCTAGGCTAGCTAGCTAGCATCG",
        "ATGCGTACGTTAGCATCGATCGATCGTAGCAAGCTAGCTAGGCTAGCTAGCTAGCATCG",
    ]


# Two alignments of three sequences that only disagree on where s2's gap goes.
# Small enough to compute the expected scores by hand (see test_pairwise.py).
TINY_ENSEMBLE = {
    "a.fasta": [("s1", "ACGT"), ("s2", "AC-T"), ("s3", "ACGT")],
    "b.fasta": [("s1", "ACGT"), ("s2", "A-CT"), ("s3", "ACGT")],
}


@pytest.fixture
def write_ensemble(tmp_path_factory):
    """
    Write alignments as FASTA files into a new directory and return its path.

    Takes a dict mapping file name to a list of (id, gapped sequence) tuples.
    Every call gets its own directory, so a test can build several ensembles.
    """

    def _write(alignments: dict[str, list[tuple[str, str]]]) -> Path:
        ens_dir = tmp_path_factory.mktemp("ensemble")
        for name, records in alignments.items():
            fasta = "".join(f">{seq_id}\n{seq}\n" for seq_id, seq in records)
            (ens_dir / name).write_text(fasta)
        return ens_dir

    return _write


@pytest.fixture
def tiny_ensemble(write_ensemble) -> Ensemble:
    return Ensemble.load(write_ensemble(TINY_ENSEMBLE))
