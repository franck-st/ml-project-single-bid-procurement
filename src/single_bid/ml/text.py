import re
import unicodedata

STOPWORDS = set(
    "de la le les des du et pour en un une au aux sur dans par avec ou ce ces".split()
)


def tokenize(text):
    # "Réfection" and "REFECTION" must be the same word
    text = text.lower().replace("œ", "oe")
    text = unicodedata.normalize("NFD", text)
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    words = re.findall(r"[a-z]+", text)
    return [w for w in words if len(w) > 1 and w not in STOPWORDS]
