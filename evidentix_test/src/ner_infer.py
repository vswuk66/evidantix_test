from typing import List, Optional


def predict_products_ner(text: str, model_dir: Optional[str] = None) -> List[str]:
    """Predict product names using a local NER model.

    Implementation uses Hugging Face pipelines. If a custom model_dir is
    provided, it is used; otherwise a reasonable default public model is used.
    """
    try:
        from transformers import pipeline
    except Exception as exc:
        raise RuntimeError(
            "Transformers is required for local NER mode. Please install dependencies."
        ) from exc

    model_name = model_dir or "tomaarsen/span-marker-multinerd-bert-base-multilingual-cased"
    nlp = pipeline("token-classification", model=model_name, aggregation_strategy="simple")

    # Run inference
    preds = nlp(text)

    # Collect contiguous entities labeled as PRODUCT (case-insensitive contains)
    names: List[str] = []
    for ent in preds:
        label = str(ent.get("entity_group") or ent.get("entity") or "").upper()
        if "PROD" in label or label == "PRODUCT":
            value = (ent.get("word") or ent.get("text") or "").strip()
            if value and value not in names:
                names.append(value)
    return names


