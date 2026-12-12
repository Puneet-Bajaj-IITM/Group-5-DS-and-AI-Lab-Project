"""Shared lexical helpers: tokenizer for BM25 and content-word overlap for grounding checks."""

STOPWORDS = frozenset("""
a about above after again against all am an and any are as at be because been before being below between both but
by can could did do does doing down during each few for from further had has have having he her here hers him his
how i if in into is it its itself just me more most my no nor not now of off on once only or other our ours out over
own same she should so some such than that the their theirs them then there these they this those through to too
under until up very was we were what when where which while who whom why will with would you your yours im ive
dont didnt doesnt isnt cant got get gets also okay ok please yes one ones around along across onto upon toward
towards within without may might must shall per via etc eg ie
""".split())


def tokenize(text):
    """Lower-case content words with a light plural strip. The same rule is used for indexing and queries."""
    text = text.replace("'", "").replace("’", "")
    words = "".join(c.lower() if c.isalnum() else " " for c in text).split()
    return [
        word[:-1] if len(word) > 4 and word.endswith("s") and not word.endswith("ss") else word
        for word in words if word not in STOPWORDS
    ]


def content_words(text):
    return {w for w in tokenize(text) if len(w) > 2 and not w.isdigit()}


def overlap_ratio(claim, evidence):
    """Share of the claim's content words that also occur in the evidence (a cheap grounding signal)."""
    claim_words = content_words(claim)
    if not claim_words:
        return 1.0
    return len(claim_words & content_words(evidence)) / len(claim_words)
