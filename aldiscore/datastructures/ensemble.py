"""
Ensemble module for handling collections of replicate sequence alignments.
Provides an Ensemble class for storing, referencing, and accessing alignment sets and their associated datasets.
"""

from pathlib import Path
from typing import Union
from aldiscore.datastructures.alignment import Alignment
from aldiscore.datastructures.dataset import Dataset
from typing import List, Literal, Optional


class Ensemble:
    """
    Represents a collection of replicate alignments for the same set of sequences.

    Stores a list of Alignment objects and the associated Dataset. Provides access to
    the data type and ensures the dataset is consistent with the alignments.

    Attributes
    ----------
    alignments : list[Alignment]
        List of replicate alignment objects.
    dataset : Dataset
        Dataset associated with the alignments.
    data_type : DataTypeEnum
        Type of biological data (e.g., DNA, RNA, protein).
    """

    def __init__(self, alignments: List[Alignment], dataset: Dataset = None):
        """
        Initialize an Ensemble instance.

        Parameters
        ----------
        alignments : list[Alignment]
            List of replicate alignment objects.
        dataset : Dataset, optional
            Dataset associated with the alignments. If None, inferred from the first alignment.
        """
        self.alignments = alignments

        if dataset is None:
            self.dataset = alignments[0].get_dataset()
        else:
            self.dataset = dataset

        self.data_type = self.dataset.data_type

    @property
    def names(self) -> List[str]:
        """
        Labels of the alignments, in the order of `alignments`.

        Uses each alignment's name (the file name after `load`) and falls back
        to the alignment's index for alignments created without a name.
        """
        return [
            str(i) if alignment.name is None else alignment.name
            for i, alignment in enumerate(self.alignments)
        ]

    @classmethod
    def load(
        cls,
        ensemble_dir: Union[str, Path],
        in_format: str = "fasta",
        in_type: Optional[Literal["DNA", "AA"]] = None,
    ):
        """
        Load every alignment file in a directory, in file name order.

        Hidden files (such as `.DS_Store`) and subdirectories are skipped.
        Each alignment is named after its file, see `names`.
        """
        from Bio.AlignIO import read

        msa_files = sorted(
            path
            for path in Path(ensemble_dir).iterdir()
            if path.is_file() and not path.name.startswith(".")
        )
        if not msa_files:
            raise ValueError(f"No alignment files found in {ensemble_dir}")
        alignments = []
        for msa_file in msa_files:
            msa = read(msa_file, in_format)
            alignment = Alignment(msa=msa, data_type=in_type, name=msa_file.name)
            alignments.append(alignment)
        return Ensemble(alignments)
