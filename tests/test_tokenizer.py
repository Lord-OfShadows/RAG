from minirag.tokenizer import tokenize


def test_lowercases_and_splits_on_punctuation():
    assert tokenize("Hello, World! RAG-system") == ["hello", "world", "rag", "system"]


def test_removes_stopwords():
    assert tokenize("What is the capital of France?") == ["capital", "france"]


def test_can_keep_stopwords():
    assert tokenize("the cat", remove_stopwords=False) == ["the", "cat"]


def test_strips_simple_plurals_but_not_short_words_or_double_s():
    assert tokenize("planets moons gas class") == ["planet", "moon", "gas", "class"]


def test_preserves_unicode_words_and_splits_on_underscores():
    assert tokenize("Café naïve Zürich 東京_Москва") == ["café", "naïve", "zürich", "東京", "москва"]
