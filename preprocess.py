"""Text cleaning: normalise, tokenise, lemmatise, flag generic words."""
import re
from functools import lru_cache

STOPWORDS = frozenset("""a an the of for and or in on at to from by with via into over under is are be as
its it this that these those towards toward through within without per""".split())

# Words that appear in many project titles and say little about the topic.
# They are down-weighted (not deleted) in the TF-IDF scorer.
GENERIC_TERMS = frozenset("""using use based system application approach technique method platform framework
smart intelligent powered driven ai machine learning deep development design implementation analysis
management""".split())

_PHRASES = [(re.compile(p), r) for p, r in [
    (r"\bblock[\s-]chain\b", "blockchain"),
    (r"\bdeep[\s-]fake\b", "deepfake"),
    (r"\bconvolution(?:al)?\s+neural\s+networks?\b", "convolutional neural network"),
    (r"\be[\s-]voting\b", "evoting"),
    (r"\bchat[\s-]?bot\b|\bchat\s+box\b", "chatbot"),
    (r"\bwhats\s?app\b", "whatsapp"),
    (r"\bco[\s-]?reference\b", "coreference"),
    (r"\bdecentrali[sz]ed\b", "decentralized"),
    (r"\bml\b", "machine learning"),
    (r"\bdl\b", "deep learning"),
]]


def normalize_text(text: str) -> str:
    t = (text or "").lower().replace("&", " and ")
    for rx, rep in _PHRASES:
        t = rx.sub(rep, t)
    return re.sub(r"\s+", " ", t).strip()


_wn = None
_wn_tried = False


def _wordnet():
    global _wn, _wn_tried
    if not _wn_tried:
        _wn_tried = True
        try:
            from nltk.stem import WordNetLemmatizer
            lem = WordNetLemmatizer()
            lem.lemmatize("tests")          # raises LookupError if the corpus is missing
            _wn = lem
        except Exception:
            _wn = None
    return _wn


def _rule_lemma(tok: str) -> str:
    if len(tok) > 4 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if len(tok) > 4 and tok.endswith("sses"):
        return tok[:-2]
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith(("ss", "us", "is")):
        return tok[:-1]
    return tok


@lru_cache(maxsize=20000)
def lemma(tok: str) -> str:
    wn = _wordnet()
    if wn is None:
        return _rule_lemma(tok)
    out = wn.lemmatize(tok, "n")
    return out if out != tok else wn.lemmatize(tok, "v")


def tokenize(text: str) -> list:
    """Lower-case, normalise phrases, drop stop-words, lemmatise."""
    toks = re.findall(r"[a-z0-9]+", normalize_text(text))
    return [lemma(t) for t in toks if len(t) > 1 and t not in STOPWORDS]


def lexical_doc(text: str) -> str:
    return " ".join(tokenize(text))


def semantic_text(title: str, abstract: str = "") -> str:
    """Text fed to SBERT: natural wording, only light normalisation."""
    title = (title or "").strip()
    abstract = (abstract or "").strip()
    return normalize_text(f"{title}. {abstract}" if abstract else title)
