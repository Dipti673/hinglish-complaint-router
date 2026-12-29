"""
Lightweight text normalization for noisy Hinglish / code-mixed complaints.
Shared across training, benchmarking, and FastAPI inference to prevent train-serve skew.
"""
import re

HINGLISH_SLANG_MAP = {
    "nhi": "nahi",
    "nai": "nahi",
    "nhe": "nahi",
    "nahin": "nahi",
    "plz": "please",
    "pls": "please",
    "plzz": "please",
    "msg": "message",
    "wrk": "work",
    "wrking": "working",
    "recvd": "received",
    "rcvd": "received",
    "ordr": "order",
    "dlvry": "delivery",
    "delivry": "delivery",
    "rfnd": "refund",
    "acnt": "account",
    "acct": "account",
    "bcoz": "because",
    "bcz": "because",
    "abt": "about",
    "wht": "what",
    "tmrw": "tomorrow",
    "u": "you",
    "ur": "your",
    "r": "are",
    "thx": "thanks",
    "tx": "thanks",
}

URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")
MENTION_PATTERN = re.compile(r"@\w+")
REPEAT_CHAR_PATTERN = re.compile(r"(.)\1{2,}")
MULTISPACE_PATTERN = re.compile(r"\s+")


def clean_hinglish_text(text: str) -> str:
    if not isinstance(text, str):
        return ""

    text = URL_PATTERN.sub(" ", text)
    text = MENTION_PATTERN.sub(" ", text)
    text = text.lower().strip()
    text = REPEAT_CHAR_PATTERN.sub(r"\1\1", text)

    tokens = []
    for token in text.split():
        cleaned_token = token.strip(".,!?;:\"'()[]{}")
        mapped = HINGLISH_SLANG_MAP.get(cleaned_token, token)
        tokens.append(mapped)

    text = " ".join(tokens)
    text = MULTISPACE_PATTERN.sub(" ", text).strip()
    return text


if __name__ == "__main__":
    samples = [
        "Mera order abhi tk deliver nhi hua plzzzz refund krao!! https://t.co/xyz",
        "@support worst serviceeee bcz payment cut ho gya bt acnt update nai hua",
    ]
    for s in samples:
        print(f"RAW   : {s}")
        print(f"CLEAN : {clean_hinglish_text(s)}\n")