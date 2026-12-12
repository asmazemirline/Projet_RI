"""Configuration centralisée : chemins et paramètres du pipeline.

Tous les chemins sont relatifs à la racine du projet, ce qui remplace les
chemins Google Drive / Colab codés en dur dans les notebooks.
"""

from dataclasses import dataclass
from pathlib import Path

# Racine du projet = dossier parent de `src/`
PROJECT_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Paths:
    """Chemins utilisés par le pipeline."""

    root: Path = PROJECT_ROOT

    @property
    def archive(self) -> Path:
        return self.root / "med.tar.gz"

    @property
    def extracted_dir(self) -> Path:
        return self.root / "extracted"

    @property
    def med_all(self) -> Path:
        return self.extracted_dir / "MED.ALL"

    @property
    def med_qry(self) -> Path:
        return self.extracted_dir / "MED.QRY"

    @property
    def med_rel(self) -> Path:
        return self.extracted_dir / "MED.REL"

    @property
    def documents_dir(self) -> Path:
        return self.root / "documents"

    @property
    def output_dir(self) -> Path:
        return self.root / "output"

    @property
    def dtm_csv(self) -> Path:
        return self.output_dir / "document_term_matrix.csv"

    @property
    def inverted_index(self) -> Path:
        return self.output_dir / "InvertedIndex_Porter.txt"

    @property
    def evaluation_dir(self) -> Path:
        return self.output_dir / "evaluation"

    def ranking_file(self, model: str) -> Path:
        return self.evaluation_dir / f"ranking_{model}.txt"

    def per_query_file(self, model: str) -> Path:
        return self.evaluation_dir / f"per_query_{model}.csv"

    @property
    def summary_file(self) -> Path:
        return self.evaluation_dir / "summary.csv"

    @property
    def gain_file(self) -> Path:
        return self.evaluation_dir / "gain.csv"

    @property
    def interpolated_curve_file(self) -> Path:
        return self.evaluation_dir / "interpolated_pr_curve.csv"


# --- Paramètres de prétraitement -------------------------------------------

# Expression régulière de tokenisation (identique à celle du notebook d'origine)
TOKEN_PATTERN = r"(?:[A-Z]\.)+|\d+(?:\.\d+)?[A-Za-z-z]*/|\w+|\.\{3}"

STOPWORDS_LANGUAGE = "english"

# Encodages
MED_ALL_ENCODING = "latin-1"  # encodage du fichier MED.ALL brut
TEXT_ENCODING = "utf-8"  # encodage des fichiers produits

# Préfixe des fichiers documents
DOC_PREFIX = "doc_"

# --- Modèle de langue Jelinek-Mercer ---------------------------------------

JM_LAMBDA = 0.2  # poids du modèle du DOCUMENT (1 - λ pour la collection), cf. cours ch. 9
EVAL_CUTOFFS = (5, 10, 20)  # coupures pour P@k, R@k, F1@k
DCG_CUTOFF = 20  # coupure pour DCG@k et nDCG@k
GAIN_QUERIES = tuple(range(1, 11))  # requêtes 1 à 10 pour le gain (%)
GAIN_METRIC = "nDCG@20"
