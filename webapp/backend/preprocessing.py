"""
Text preprocessing pipeline — mirrors the exact pipeline used during training.
Must remain identical to ensure vocabulary mapping consistency.
"""

import re
import os
import json
from collections import Counter

try:
    import emoji as emoji_lib
except ImportError:
    emoji_lib = None


def handle_emojis(text):
    if emoji_lib:
        return emoji_lib.demojize(text, delimiters=("__", "__"))
    return text


def normalize_elongation(text):
    return re.sub(r'(.)\1{2,}', r'\1\1', text)


def normalize_laughs(text):
    text = re.sub(r'\b(ha){2,}\b', '__laugh__', text, flags=re.IGNORECASE)
    text = re.sub(r'\blm(f?)ao\b', '__laugh__', text, flags=re.IGNORECASE)
    text = re.sub(r'\bro(f?)l\b', '__laugh__', text, flags=re.IGNORECASE)
    return text


def clean_instagram_comment(text):
    """Full preprocessing pipeline for Instagram/Twitter text."""
    if not isinstance(text, str) or len(text.strip()) == 0:
        return ''

    text = handle_emojis(text)
    text = re.sub(r'@\w+', ' __mention__ ', text)
    text = re.sub(r'http\S+|www\S+', ' __url__ ', text)
    text = re.sub(r'#(\w+)', r' \1 ', text)
    text = normalize_laughs(text)
    text = normalize_elongation(text)
    text = text.lower()
    text = re.sub(r"[^\w\s!?]", ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()

    return text


def build_vocab_from_dataset(vocab_size=20000, min_freq=2):
    """Build vocabulary from Davidson 2017 dataset (identical to training)."""
    from datasets import load_dataset
    import pandas as pd

    print("  Loading Davidson 2017 dataset...")
    raw = load_dataset("hate_speech_offensive", split="train")
    df = pd.DataFrame(raw)

    print(f"  Preprocessing {len(df)} texts...")
    texts = df['tweet'].apply(clean_instagram_comment)

    all_tokens = []
    for text in texts:
        if text:
            all_tokens.extend(text.split())

    token_freq = Counter(all_tokens)
    print(f"  Raw vocabulary: {len(token_freq):,} unique tokens")

    vocab = {'__pad__': 0, '__oov__': 1}
    for word, count in token_freq.most_common(vocab_size - 2):
        if count >= min_freq:
            vocab[word] = len(vocab)
        if len(vocab) >= vocab_size:
            break

    print(f"  Final vocabulary: {len(vocab):,} tokens")
    return vocab
