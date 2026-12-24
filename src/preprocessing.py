import re


def ensure_nltk():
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

    return set(stopwords.words("english")) - set(keep_words)


def clean_ml(texts, cfg, keep_words):
    stops = stopword_set(keep_words) if cfg["remove_stopwords"] else set()
    lemmatize = lambda word: word
    if cfg["lemmatize"]:
        from nltk.stem import WordNetLemmatizer

        lemmatize = WordNetLemmatizer().lemmatize

    out = []
    for text in texts:
        if cfg["lowercase"]:
            text = text.lower()
        if cfg["remove_links"]:  
            text = re.sub(r"http\S+", " ", text)
        if cfg["remove_non_alpha"]:
            text = re.sub(r"[^a-zA-Z']", " ", text)
        tokens = [t for t in re.findall(r"\w+", text) if t not in stops]
        tokens = [t for t in tokens if len(t) >= cfg["min_token_length"]]
        out.append(" ".join(lemmatize(t) for t in tokens))
    return out


def clean_dl(texts, cfg, keep_words):
    stops = stopword_set(keep_words) if cfg["remove_stopwords"] else set()
    stem = lambda word: word
    if cfg["stem"]:
        from nltk.stem import SnowballStemmer

        stem = SnowballStemmer("english").stem
    return [
        " ".join(stem(w) for w in re.sub("[^a-zA-Z]", " ", t).lower().split() if w not in stops)
        for t in texts
    ]
