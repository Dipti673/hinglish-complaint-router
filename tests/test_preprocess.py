from src.preprocess import clean_hinglish_text


def test_cleans_hinglish_slang_and_urls():
    raw = "Order nhi aaya plzzzz refund kro https://example.com"
    cleaned = clean_hinglish_text(raw)
    assert "nahi" in cleaned
    assert "please" in cleaned
    assert "https://" not in cleaned


def test_strips_mentions():
    raw = "@support acnt update nai hua"
    cleaned = clean_hinglish_text(raw)
    assert "@support" not in cleaned
    assert "account" in cleaned
    assert "nahi" in cleaned


def test_handles_empty_and_non_string():
    assert clean_hinglish_text("") == ""
    assert clean_hinglish_text(None) == ""