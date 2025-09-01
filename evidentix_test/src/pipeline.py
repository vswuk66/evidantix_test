from typing import List, Dict, Optional

from src.crawl import crawl
from src.parse import extract_candidates
from src.preprocess import html_to_chunks_and_hints
from src.gpt_extract import extract_with_gpt


def run(url: str, mode: str = "gpt", limit: int = 20, model_dir: Optional[str] = None) -> List[Dict]:
    """Main orchestrator for product extraction.

    mode="gpt" uses OpenAI; mode="local" uses local NER model.
    Heuristic candidates are added in both modes.
    """
    pages = crawl(url, limit=limit)
    all_products, seen = [], set()

    # Lazy import for local mode to avoid heavy deps when unused
    predict_products_ner = None
    if mode == "local":
        try:
            from src.ner_infer import predict_products_ner as _predict

            predict_products_ner = _predict
        except Exception:
            predict_products_ner = None

    for u, html in pages:
        # Heuristics candidates (cheap recall)
        for c in extract_candidates(html, u):
            k = c.casefold()
            if k not in seen:
                seen.add(k)
                all_products.append({"name": c, "brand": None})

        if mode == "gpt":
            chunks, hints = html_to_chunks_and_hints(html, u)
            g = extract_with_gpt(chunks, hints)
            for p in g:
                k = p["name"].casefold()
                if k not in seen:
                    seen.add(k)
                    all_products.append(p)

        elif mode == "local":
            chunks, _ = html_to_chunks_and_hints(html, u)
            full_text = " ".join(chunks)
            ner_names: List[str] = []
            if predict_products_ner is not None:
                try:
                    ner_names = predict_products_ner(full_text, model_dir)
                except Exception:
                    ner_names = []
            for name in ner_names:
                k = name.casefold()
                if k not in seen:
                    seen.add(k)
                    all_products.append({"name": name, "brand": None})

    return all_products


