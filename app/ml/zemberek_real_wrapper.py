import logging

logger = logging.getLogger(__name__)

class ZemberekRealWrapper:
    """Attempts real Zemberek via JVM. Falls back gracefully if unavailable."""
    def __init__(self):
        self.use_fallback = True
        self._morphology = None
        # self._init()

    def _init(self):
        try:
            import jpype
            from zemberek import TurkishMorphology

            if not jpype.isJVMStarted():
                # zemberek-python bundles required classes; empty classpath is often fine
                jpype.startJVM(classpath=[])

            self._morphology = TurkishMorphology.create_with_defaults()
            self.use_fallback = False
            logger.info("Zemberek Real initialized (JVM Mode).")
        except Exception as e:
            self.use_fallback = True
            self._morphology = None
            logger.warning(f"Zemberek Real unavailable. Falling back. Reason: {e}")

    def lemmatize(self, text: str) -> str:
        if self.use_fallback or self._morphology is None:
            return text

        out = []
        for token in text.split():
            try:
                analysis = self._morphology.analyze(token)
                best = self._morphology.disambiguate(token, analysis).best_analysis()
                # best[0] like: "git:Verb+..." -> root before ':'
                root = str(best[0]).split(":")[0]
                out.append(root)
            except Exception:
                out.append(token)
        return " ".join(out)

_z = ZemberekRealWrapper()

def get_zemberek_real():
    return _z
