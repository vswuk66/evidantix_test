import re
import extruct
from bs4 import BeautifulSoup
from readability import Document
from w3lib.html import get_base_url


def html_to_chunks_and_hints(html: str, url: str, max_chars: int = 5000):
    """Extract main text chunks and JSON-LD Product hints from HTML.

    Returns (chunks, hints) where hints is a list of {name, brand}.
    """
    try:
        main_html = Document(html).summary()
    except Exception:
        main_html = html
    soup = BeautifulSoup(main_html, "lxml")
    text = re.sub(r"\s+", " ", soup.get_text(" ", strip=True))
    chunks = [text[i : i + max_chars] for i in range(0, len(text), max_chars)] or [text]

    hints = []
    try:
        data = extruct.extract(
            html,
            base_url=get_base_url(html, url),
            syntaxes=["json-ld"],
        ).get("json-ld", [])
        for block in data:
            t = block.get("@type")
            types = [t] if isinstance(t, str) else (t or [])
            if any("Product" in str(x) for x in types):
                nm = block.get("name")
                brand = block.get("brand")
                if isinstance(brand, dict):
                    brand = brand.get("name")
                if isinstance(nm, str) and len(nm) > 2:
                    hints.append({"name": nm, "brand": brand})
    except Exception:
        pass
    return chunks, hints


