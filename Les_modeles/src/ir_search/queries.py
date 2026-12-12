"""Lecture des requêtes (MED.QRY) et des jugements de pertinence (MED.REL)."""

import re
from pathlib import Path
from typing import Dict, Set

from .config import MED_ALL_ENCODING
from .extraction import parse_documents
from .loader import _HEADER_PATTERN


def load_queries(path: Path) -> Dict[int, str]:
    """Retourne {id_requête: texte} à partir de MED.QRY (même format que MED.ALL)."""
    with open(path, "r", encoding=MED_ALL_ENCODING) as f:
        raw_text = f.read()
    return {
        qid: _HEADER_PATTERN.sub("", chunk, count=1)
        for qid, chunk in sorted(parse_documents(raw_text).items())
    }


def load_relevance(path: Path) -> Dict[int, Set[int]]:
    """Retourne {id_requête: {docs pertinents}} à partir de MED.REL.

    Format d'une ligne : ``<qid> 0 <doc_id> 1``.
    """
    relevance: Dict[int, Set[int]] = {}
    with open(path, "r", encoding=MED_ALL_ENCODING) as f:
        for line in f:
            parts = re.split(r"\s+", line.strip())
            if len(parts) < 4:
                continue
            qid, _, doc_id, judgment = parts[:4]
            if int(judgment) > 0:
                relevance.setdefault(int(qid), set()).add(int(doc_id))
    return relevance
