import pytest

from gpt.tokenizer import BPETokenizer

TEXT = (
    "It is a truth universally acknowledged, that a single man in possession of a good "
    "fortune, must be in want of a wife. However little known the feelings or views of "
    "such a man may be on his first entering a neighbourhood, this truth is so well fixed.\n"
) * 5


@pytest.fixture(scope="module")
def tok():
    return BPETokenizer().train(TEXT, vocab_size=300)


def test_learns_requested_number_of_merges(tok):
    assert tok.vocab_size == 300
    assert len(tok.vocab) == 300


@pytest.mark.parametrize(
    "s",
    [
        TEXT,
        "",
        "unseen words: zebra quokka 12345!!",
        "unicode: café, naïve, 日本語, emoji 🚀\ttabs\n\nnewlines   spaces",
    ],
)
def test_round_trip(tok, s):
    assert tok.decode(tok.encode(s)) == s


def test_compresses_training_text():
    t = BPETokenizer().train(TEXT, vocab_size=400)
    assert len(t.encode(TEXT)) < len(TEXT.encode("utf-8")) / 2


def test_stops_early_when_no_pairs_remain():
    t = BPETokenizer().train("abab", vocab_size=1000)
    assert t.vocab_size < 1000
    assert t.encode("abab") == [t.vocab_size - 1]


def test_first_merge_is_most_frequent_pair():
    t = BPETokenizer().train("aaab aaab aaab", vocab_size=257)
    assert list(t.merges) == [(ord("a"), ord("a"))]
    assert t.vocab[256] == b"aa"


def test_save_load(tok, tmp_path):
    path = tmp_path / "tok.json"
    tok.save(path)
    loaded = BPETokenizer.load(path)
    assert loaded.merges == tok.merges
    s = "a single man in want of a wife"
    assert loaded.encode(s) == tok.encode(s)
