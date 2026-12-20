"""Intent classifier: TF-IDF (words + character n-grams) and logistic regression.

Trained at startup from the Rasa-format YAML files in ``data/`` (about 2,500
short sentences, ~2 s on one CPU core), so there is no model file to version or
download. Character n-grams make it tolerant of the spelling variety speech
recognition produces ("pepsy", "zingar") and of romanised Hindi/Marathi.

Measured on the held-out ``data/unseen.yml`` (443 deliberately unusual phrasings,
never used for training): see ``scripts/nlu_eval.py``.
"""

import logging
import re
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

from quickserve.services.nlu.text import normalize

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).parent / "data"
TRAINING_FILES = ("nlu.yml", "extra.yml")
TEST_FILE = "unseen.yml"

# "[Pepsi](item)" / '[pepsi]{"entity":"item","role":"to"}' -> "Pepsi"
_ENTITY_MARKUP = re.compile(r"\[([^\]]+)\](?:\([^)]*\)|\{[^}]*\})")


def load_examples(paths: Iterable[Path]) -> Tuple[List[str], List[str]]:
    """(texts, intents) from Rasa NLU YAML files; lookup tables are ignored."""
    import yaml

    texts: List[str] = []
    labels: List[str] = []
    for path in paths:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        for block in data.get("nlu") or []:
            intent = block.get("intent")
            if not intent:
                continue
            for line in str(block.get("examples") or "").splitlines():
                line = line.strip()
                if line.startswith("- "):
                    texts.append(_ENTITY_MARKUP.sub(r"\1", line[2:]))
                    labels.append(intent)
    return texts, labels


def load_lookup(path: Path, name: str) -> List[str]:
    """A Rasa lookup table (e.g. ``modifier``) as a list of phrases."""
    import yaml

    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    for block in data.get("nlu") or []:
        if block.get("lookup") == name:
            return [
                line.strip()[2:].strip()
                for line in str(block.get("examples") or "").splitlines()
                if line.strip().startswith("- ")
            ]
    return []


class IntentClassifier:
    def __init__(self) -> None:
        self._pipeline = None

    @property
    def is_trained(self) -> bool:
        return self._pipeline is not None

    @property
    def intents(self) -> List[str]:
        return list(self._pipeline.classes_) if self._pipeline is not None else []

    def fit(self, texts: Sequence[str], labels: Sequence[str]) -> "IntentClassifier":
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline, make_union

        features = make_union(
            TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
            TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True),
        )
        model = LogisticRegression(C=30, max_iter=3000, class_weight="balanced")
        pipeline = make_pipeline(features, model)
        pipeline.fit([normalize(t) for t in texts], list(labels))
        self._pipeline = pipeline
        return self

    @classmethod
    def from_files(cls, paths: Optional[Iterable[Path]] = None) -> "IntentClassifier":
        files = list(paths) if paths is not None else [DATA_DIR / f for f in TRAINING_FILES]
        texts, labels = load_examples(files)
        clf = cls().fit(texts, labels)
        logger.info("Intent classifier trained: %d examples, %d intents", len(texts), len(set(labels)))
        return clf

    def predict(self, text: str) -> Tuple[str, float]:
        """Best intent and its probability."""
        ranked = self.rank(text, top=1)
        return ranked[0] if ranked else ("", 0.0)

    def rank(self, text: str, top: int = 3) -> List[Tuple[str, float]]:
        if self._pipeline is None:
            raise RuntimeError("IntentClassifier is not trained")
        proba = self._pipeline.predict_proba([normalize(text)])[0]
        classes = self._pipeline.classes_
        order = proba.argsort()[::-1][:top]
        return [(str(classes[i]), float(proba[i])) for i in order]
