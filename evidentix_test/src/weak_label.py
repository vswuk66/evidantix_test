import re
import unicodedata
from typing import List, Tuple


def bio_from_text(text: str, product_names: List[str]) -> Tuple[List[str], List[str]]:
    """Create simple BIO labels from heuristic candidates.

    Tokenization is intentionally naive for PoC purposes.
    """
    # Normalize text
    norm_text = unicodedata.normalize("NFKC", text)
    tokens = re.findall(r"\w+|\S", norm_text)
    labels = ["O"] * len(tokens)
    # Normalize and casefold candidate names
    names_tokenized = [unicodedata.normalize("NFKC", n).split() for n in product_names]
    names_tokenized_lower = [[tok.casefold() for tok in parts] for parts in names_tokenized]
    tokens_lower = [tok.casefold() for tok in tokens]
    for i in range(len(tokens)):
        for parts_low in names_tokenized_lower:
            if parts_low and tokens_lower[i : i + len(parts_low)] == parts_low:
                labels[i] = "B-PRODUCT"
                for k in range(1, len(parts_low)):
                    labels[i + k] = "I-PRODUCT"
    return tokens, labels


