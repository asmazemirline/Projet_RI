"""Étape 1 : extraction de l'archive MED et découpage en documents."""

import logging
import re
import tarfile
from pathlib import Path
from typing import Dict

from .config import DOC_PREFIX, MED_ALL_ENCODING, TEXT_ENCODING

logger = logging.getLogger(__name__)

_DOC_SPLIT_PATTERN = re.compile(r"(?=\.I\s+\d+)")
_DOC_ID_PATTERN = re.compile(r"\.I\s+(\d+)")


def extract_archive(archive_path: Path, destination: Path) -> None:
    """Extrait l'archive `.tar` / `.tar.gz` dans `destination`.

    Le mode ``r:*`` détecte automatiquement la compression : l'archive
    `med.tar.gz` fournie est en réalité un tar non compressé.
    """
    destination.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, "r:*") as tar:
        if hasattr(tarfile, "data_filter"):
            # Protège contre les chemins malveillants (path traversal)
            tar.extractall(destination, filter="data")
        else:  # Python < 3.12 sans backport du filtre
            tar.extractall(destination)
    logger.info("Archive %s extraite dans %s", archive_path, destination)


def read_med_file(path: Path) -> str:
    """Lit un fichier brut de la collection MED."""
    with open(path, "r", encoding=MED_ALL_ENCODING) as f:
        return f.read()


def parse_documents(raw_text: str) -> Dict[int, str]:
    """Découpe le contenu de MED.ALL en documents, indexés par leur identifiant.

    Chaque valeur conserve le bloc brut complet (`.I <id>` + `.W` + texte).
    """
    results: Dict[int, str] = {}
    for chunk in _DOC_SPLIT_PATTERN.split(raw_text):
        match = _DOC_ID_PATTERN.match(chunk)
        if match:
            results[int(match.group(1))] = chunk
    return results


def save_documents(documents: Dict[int, str], output_dir: Path) -> None:
    """Écrit chaque document dans `output_dir/doc_<id>.txt`."""
    output_dir.mkdir(parents=True, exist_ok=True)
    for doc_id, text in documents.items():
        file_path = output_dir / f"{DOC_PREFIX}{doc_id}.txt"
        with open(file_path, "w", encoding=TEXT_ENCODING) as f:
            f.write(text)
    logger.info("%d documents écrits dans %s", len(documents), output_dir)
