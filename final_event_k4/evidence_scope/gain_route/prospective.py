"""Use the frozen all-development fit with a list of archive.Prompt objects."""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from archive import D, MODELS, read, digest
from predict import Fields


class Gate:
    def __init__(self):
        saved = read(D / "prospective.json")
        assert saved["fit"] == digest(D / "fit.json")
        for path, checksum in read(D / "fit.json")["inputs"].items():
            if path.endswith(".py"):
                assert digest(D.parent / path) == checksum
        self.fields = Fields.__new__(Fields)
        for name in ("q", "h"):
            field = saved[name]
            vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, vocabulary=field["terms"])
            vec.idf_ = np.array(field["idf"])
            setattr(self.fields, name, vec)
        weights = [saved["models"][m] for m in MODELS]
        self.w = np.array([v["weights"] for v in weights]).T
        self.bias = np.array([v["intercept"] for v in weights])
        self.cutoff = np.array([v["cutoff80"] for v in weights])

    def score(self, prompts):
        return self.fields.transform(prompts)[1] @ self.w + self.bias

    def stream(self, prompt):
        return dict(zip(MODELS, (self.score([prompt])[0] >= self.cutoff).tolist()))
