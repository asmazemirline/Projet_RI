"""Chargement des documents depuis le disque."""

import logging
import os
import re
from pathlib import Path
from typing import Dict

from .config import DOC_PREFIX, TEXT_ENCODING

logger = logging.getLogger(__name__)

# Supprime tout ce qui précède le marqueur `.W` (en-tête `.I <id>` inclus)
_HEADER_PATTERN = re.compile(r"(?s)^.*?\.W\s*")


def load_documents(documents_dir: Path) -> Dict[int, str]:
    """Charge les fichiers `doc_<id>.txt` et retourne {id: texte}, trié par id.

    Le texte retourné est débarrassé de l'en-tête (tout ce qui précède `.W`).
    """
    documents: Dict[int, str] = {}
    for filename in os.listdir(documents_dir):
        if not filename.startswith(DOC_PREFIX):
            continue
        doc_id = int(os.path.splitext(filename)[0].split("_")[1])
        with open(documents_dir / filename, "r", encoding=TEXT_ENCODING) as f:
            text_input = f.read()
        documents[doc_id] = _HEADER_PATTERN.sub("", text_input, count=1)

    documents = dict(sorted(documents.items()))
    logger.info("%d documents chargés", len(documents))
    return documents
