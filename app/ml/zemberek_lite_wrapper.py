import logging

logger = logging.getLogger(__name__)

class ZemberekLiteWrapper:
    """Pure-Python, rule-based suffix stripping to simulate morphological normalization."""
    def __init__(self):
        self.use_fallback = False
        logger.info("ZemberekLite initialized (Pure Python Mode).")

    def lemmatize(self, text: str) -> str:
        words = text.split()
        lemmas = [self._simple_stem(w) for w in words]
        return " ".join(lemmas)

    def _simple_stem(self, word: str) -> str:
        suffixes = [
            "lar","ler",
            "nın","nin","nun","nün",
            "dan","den","tan","ten",
            "dır","dir","dur","dür",
            "yor","acak","ecek","mış","miş","dı","di","ti","tı","tu","tü",
            "da","de","ta","te",
            "ım","im","um","üm",
            "ın","in","un","ün",
            "sı","si","su","sü",
            "ı","i","u","ü",
            "a","e",
        ]
        for _ in range(3):
            for s in suffixes:
                if len(word) > len(s) + 2 and word.endswith(s):
                    word = word[:-len(s)]
                    break
        return word

_z = ZemberekLiteWrapper()

def get_zemberek_lite():
    return _z
