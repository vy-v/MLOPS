"""Text cleaning, kept equivalent to Main_ML.py and Main_DL.py."""
import re


def ensure_nltk():
    """Download the NLTK resources only when they are missing."""
    import nltk

    for name, path in [("stopwords", "corpora/stopwords"), ("wordnet", "corpora/wordnet.zip"),
                       ("omw-1.4", "corpora/omw-1.4.zip")]:
        try:
            nltk.data.find(path)
        except LookupError:
            if not nltk.download(name, quiet=True):
                raise RuntimeError(f"Cannot download NLTK resource '{name}'")


def stopword_set(keep_words):
    from nltk.corpus import stopwords

    # YAML 1.1 reads an unquoted `no` as False, and `dvc exp run -S` drops the quotes
    keep = {"no" if word is False else word for word in keep_words}
    return set(stopwords.words("english")) - keep


def clean_ml(texts, cfg, keep_words):
    """Cleaning used by the TF-IDF models. `cfg` is preprocess.ml."""
    stops = stopword_set(keep_words) if cfg["remove_stopwords"] else set()
    lemmatize = lambda word: word
    if cfg["lemmatize"]:
        from nltk.stem import WordNetLemmatizer

        lemmatize = WordNetLemmatizer().lemmatize

    out = []
    for text in texts:
        if cfg["lowercase"]:
            text = text.lower()
        if cfg["remove_links"]:  # before removing punctuation, or URLs are already broken
            text = re.sub(r"http\S+", " ", text)
        if cfg["remove_non_alpha"]:
            text = re.sub(r"[^a-zA-Z']", " ", text)
        tokens = [t for t in re.findall(r"\w+", text) if t not in stops]
        tokens = [t for t in tokens if len(t) >= cfg["min_token_length"]]
        out.append(" ".join(lemmatize(t) for t in tokens))
    return out


def clean_dl(texts, cfg, keep_words):
    """Cleaning used by the LSTM. `cfg` is preprocess.dl."""
    stops = stopword_set(keep_words) if cfg["remove_stopwords"] else set()
    stem = lambda word: word
    if cfg["stem"]:
        from nltk.stem import SnowballStemmer

        stem = SnowballStemmer("english").stem
    return [
        " ".join(stem(w) for w in re.sub("[^a-zA-Z]", " ", t).lower().split() if w not in stops)
        for t in texts
    ]
