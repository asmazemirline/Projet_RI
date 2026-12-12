"""Étape 2 : prétraitement du texte (tokenisation, stopwords, stemming)."""

from typing import Dict, List, Set

import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from nltk.tokenize import RegexpTokenizer

from .config import STOPWORDS_LANGUAGE, TOKEN_PATTERN

Tokens = List[str]


def ensure_nltk_resources() -> None:
    """Télécharge les ressources NLTK nécessaires (no-op si déjà présentes)."""
    nltk.download("stopwords", quiet=True)


def tokenize(documents: Dict[int, str]) -> Dict[int, Tokens]:
    """Met en minuscules puis découpe chaque document en tokens."""
    tokenizer = RegexpTokenizer(TOKEN_PATTERN)
    return {doc_id: tokenizer.tokenize(text.lower()) for doc_id, text in documents.items()}


def get_stopwords() -> Set[str]:
    """Retourne l'ensemble des stopwords de la langue configurée."""
    return set(stopwords.words(STOPWORDS_LANGUAGE))


def remove_stopwords(doc_terms: Dict[int, Tokens]) -> Dict[int, Tokens]:
    """Retire les stopwords de chaque document."""
    stop_words = get_stopwords()
    return {
        doc_id: [word for word in tokens if word not in stop_words]
        for doc_id, tokens in doc_terms.items()
    }


def stem(doc_terms: Dict[int, Tokens]) -> Dict[int, Tokens]:
    """Applique le stemmer de Porter à chaque token."""
    stemmer = PorterStemmer()
    return {
        doc_id: [stemmer.stem(word) for word in tokens]
        for doc_id, tokens in doc_terms.items()
    }


def preprocess(documents: Dict[int, str]) -> Dict[int, Tokens]:
    """Pipeline complet : tokenisation → stopwords → Porter."""
    return stem(remove_stopwords(tokenize(documents)))
