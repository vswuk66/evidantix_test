import os
import json
from typing import List, Dict, Optional
from openai import OpenAI


def _get_client() -> Optional[OpenAI]:
    """Return OpenAI client if key exists, otherwise None (stub mode).

    Stub mode lets the app run without API access by falling back to hints-only extraction.
    """
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        return None
    try:
        return OpenAI(api_key=key)
    except Exception:
        return None


SYSTEM = "Ты извлекаешь названия товаров (карточки) мебели из текста страницы. Возвращай СТРОГО JSON."
PROMPT = (
    """Извлеки товары (не категории) из текста e-commerce.
Используй JSON-LD подсказки, если есть.
Верни СТРОГО JSON: {\"products\":[{\"name\":\"...\",\"brand\":null}]}

JSON-LD hints: {hints}
TEXT:
{chunk}
"""
)


def extract_with_gpt(chunks: List[str], hints: List[Dict]):
    """Call GPT model for each text chunk and return unique product dicts.

    If no OPENAI_API_KEY is present, fall back to a stub that returns unique products
    derived from JSON-LD hints only. This enables running in "gpt" mode without network/API.
    """
    client = _get_client()
    # Fallback stub: no API key -> return hints as products (deduped)
    if client is None:
        uniq, seen = [], set()
        for h in hints or []:
            nm = (h.get("name") or "").strip()
            if nm and nm.casefold() not in seen:
                seen.add(nm.casefold())
                uniq.append({"name": nm, "brand": h.get("brand")})
        return uniq

    out = []
    for ch in chunks:
        msg = PROMPT.format(hints=json.dumps(hints, ensure_ascii=False), chunk=ch)
        r = client.chat.completions.create(
            model="gpt-5-thinking-nano",
            temperature=0,
            messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": msg}],
            response_format={"type": "json_object"},
        )
        js = json.loads(r.choices[0].message.content)
        out += js.get("products", [])

    # Deduplicate by name
    uniq, seen = [], set()
    for p in out:
        nm = (p.get("name") or "").strip()
        if nm and nm.casefold() not in seen:
            seen.add(nm.casefold())
            uniq.append({"name": nm, "brand": p.get("brand")})
    return uniq


