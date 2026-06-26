from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, Any
import pandas as pd

class BaseDatasetLoader(ABC):
    """
    Abstract base class for dataset loaders (e.g., TCGA-BRCA, CPTAC Breast).
    Responsible for reading data files and converting them into a standardized format.
    """
    def __init__(self, data_dir: Path):
        self.data_dir = Path(data_dir)

    @abstractmethod
    def load_clinical(self) -> pd.DataFrame:
        """
        Loads clinical data and returns a DataFrame with standardized columns:
        - patient_id (str): Unique patient identifier
        - gender (str): 'FEMALE' or 'MALE'
        - age (float/int): Age at diagnosis in years
        - stage (str): Pathologic stage (e.g., 'Stage I', 'Stage II', etc.)
        - er_status (str): 'Positive', 'Negative', or 'Unknown'
        - pr_status (str): 'Positive', 'Negative', or 'Unknown'
        - her2_status (str): 'Positive', 'Negative', or 'Unknown'
        - is_tnbc (bool): True if ER, PR, and HER2 are all negative
        - survival_status (str): 'LIVING' or 'DECEASED'
        - survival_months (float): Overall survival in months
        - source_study (str): e.g., 'TCGA-BRCA' or 'CPTAC-Breast'
        """
        pass

    @abstractmethod
    def load_rna(self) -> pd.DataFrame:
        """
        Loads RNA expression data and returns a DataFrame where:
        - Rows are indexed by patient_id
        - Columns are gene symbols (str)
        - Values are normalized transcript counts/values
        """
        pass

    @abstractmethod
    def load_protein(self) -> pd.DataFrame:
        """
        Loads protein expression data and returns a DataFrame where:
        - Rows are indexed by patient_id
        - Columns are protein/gene symbols (str)
        - Values are normalized protein abundances
        """
        pass

    @abstractmethod
    def load_mutations(self) -> pd.DataFrame:
        """
        Loads mutations data and returns a DataFrame with standardized columns:
        - patient_id (str): Matchable patient identifier
        - gene (str): Hugo Symbol
        - variant_classification (str): e.g., Missense_Mutation, Nonsense_Mutation
        - hgvsp (str): Protein change (e.g., p.E545K)
        - hgvsc (str): Coding sequence change
        """
        pass

    @abstractmethod
    def load_wsi_metadata(self) -> pd.DataFrame:
        """
        Loads Whole Slide Image (WSI) metadata and returns a DataFrame with standardized columns:
        - patient_id (str): Matchable patient identifier
        - slide_id (str): Unique slide or file UUID/identifier
        - file_name (str): Original SVS or image filename
        - sample_type (str): e.g., 'Primary Tumor', 'Solid Tissue Normal'
        - source_study (str): e.g., 'TCGA-BRCA' or 'CPTAC-Breast'
        """
        pass

    def load_all(self) -> Dict[str, pd.DataFrame]:
        """
        Loads all data components and returns them as a dictionary.
        """
        return {
            "clinical": self.load_clinical(),
            "rna": self.load_rna(),
            "protein": self.load_protein(),
            "mutations": self.load_mutations(),
            "wsi_metadata": self.load_wsi_metadata()
        }
