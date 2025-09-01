import re
import extruct
import unicodedata
from bs4 import BeautifulSoup
from w3lib.html import get_base_url


def _clean(s: str) -> str:
    # Normalize unicode and compact whitespace
    s = unicodedata.normalize("NFKC", s)
    s = re.sub(r"\s+", " ", s).strip()
    for sep in ["|", "—", "-", "•"]:
        parts = [p.strip() for p in s.split(sep)]
        if len(parts) > 1 and len(parts[0]) >= 3:
            s = parts[0]
            break
    # Drop trailing counters like "(425)" or " 8" at the end
    s = re.sub(r"\s*\(?\d+[\)\s]*$", "", s).strip()
    return s


def _looks_like_junk(text: str) -> bool:
    """Heuristic filter for non-product strings (prices, badges, nav, etc.).

    This is intentionally conservative to avoid dropping valid product names.
    """
    t = text.strip()
    low = t.casefold()

    # Common marketing/nav words that are not product names
    bad_keywords = [
        "price",
        "regular price",
        "family price",
        "best seller",
        "welcome",
        "lists",
        "shop",
        "storage & organization",
        "limited edition",
        "new ",
        " last chance",
    ]
    if any(k in low for k in bad_keywords):
        return True

    # Too digit/symbol heavy
    letters = sum(ch.isalpha() for ch in t)
    nonletters = sum(not ch.isalpha() for ch in t)
    if len(t) >= 4 and nonletters > letters * 2:
        return True

    # Strings with many single-letter tokens like "P r i c e"
    tokens = t.split()
    if len(tokens) >= 4 and sum(1 for tok in tokens if len(tok) == 1) / len(tokens) >= 0.6:
        return True

    # Pure price/currency formats
    if re.fullmatch(r"[\$€£]?\d+[\d\s.,]*(?:\s*(?:usd|eur|rub))?", low):
        return True

    # Category-like generic headings (short, only letters/&/spaces, contain category words)
    category_words = [
        "sofa",
        "sofas",
        "armchairs",
        "chairs",
        "tables",
        "furniture",
        "outdoor",
        "clearance",
        "new",
        "sale",
        "catalog",
        "home",
    ]
    if re.fullmatch(r"[a-zA-Z\s&]+", low or "") and any(w in low for w in category_words):
        if len(t.split()) <= 4:
            return True

    return False


def _page_type(soup: BeautifulSoup) -> str:
    """Rudimentary page type detection: product | category | other.

    product: JSON-LD Product present OR 'add to cart' + price and few product links
    category: many product links and multiple prices
    other: fallback
    """
    txt = soup.get_text(" ", strip=True).casefold()
    has_add_to_cart = any(k in txt for k in ["add to cart", "add to bag", "buy now"])
    price_like = bool(re.search(r"[\$€£]\s?\d|\b\d{2,}[\.,]\d{2}\b", txt))
    has_jsonld = bool(soup.find("script", type=re.compile("json\-ld", re.I)))

    plinks = 0
    for a in soup.find_all("a", href=True):
        if _is_product_href(a["href"]):
            plinks += 1

    if has_jsonld or (has_add_to_cart and price_like and plinks <= 10):
        return "product"
    if plinks >= 10 and price_like:
        return "category"
    return "other"


def _is_product_href(href: str) -> bool:
    if not isinstance(href, str):
        return False
    href_low = href.lower()
    patterns = [
        "/product/",
        "/products/",
        "/p/",
        "/prod/",
        "/item/",
        "/sku/",
    ]
    return any(p in href_low for p in patterns)


def _has_price_near(node) -> bool:
    """Check for a price-like pattern near the node (parent and siblings)."""
    try:
        region = " ".join([
            node.get_text(" ", strip=True),
            node.parent.get_text(" ", strip=True) if node and node.parent else "",
        ])
    except Exception:
        region = node.get_text(" ", strip=True) if node else ""
    region_low = region.casefold()
    # Common price patterns: $999, 999.99, 999,00, €199, £49
    return bool(re.search(r"[\$€£]\s?\d|\b\d{2,}[\.,]\d{2}\b", region_low))


def extract_candidates(html: str, url: str):
    """Heuristic candidate extraction from HTML.

    Combines JSON-LD Product, meta tags, headers and common selectors.
    """
    names = set()
    soup = BeautifulSoup(html, "lxml")
    scored = []  # list of (name, score)

    # JSON-LD Product names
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
                if isinstance(nm, str) and len(nm) > 2:
                    nm_clean = _clean(nm)
                    names.add(nm_clean)
                    scored.append((nm_clean, 3))  # strong signal
    except Exception:
        pass

    # meta / h1
    m = soup.find("meta", property="og:title") or soup.find(
        "meta", attrs={"name": "twitter:title"}
    )
    if m and m.get("content"):
        nm_clean = _clean(m["content"])
        names.add(nm_clean)
        scored.append((nm_clean, 1))
    if soup.h1:
        nm_clean = _clean(soup.h1.get_text(" ", strip=True))
        names.add(nm_clean)
        scored.append((nm_clean, 1))

    # common selectors
    selectors = [
        '[itemscope][itemtype*="Product"] [itemprop="name"]',
        '[itemtype*="Product"] [itemprop="name"]',
        '.product-title, .product__title, .card-title',
        'a[href*="/product/"], a[href*="/products/"], a[href*="/p/"], a[href*="/prod/"]',
    ]
    for sel in selectors:
        for node in soup.select(sel):
            txt = node.get_text(" ", strip=True)
            if txt and len(txt) > 2:
                nm_clean = _clean(txt)
                names.add(nm_clean)
                score = 1
                # Anchor/product link proximity adds weight
                a = node if node.name == "a" else node.find_parent("a")
                if a and _is_product_href(a.get("href", "")):
                    score += 2
                if _has_price_near(node):
                    score += 1
                scored.append((nm_clean, score))

    # Anchor attributes: aria-label / title on product links
    for a in soup.select('a[href*="/product/"], a[href*="/products/"], a[href*="/p/"]'):
        for attr in ("aria-label", "title"):
            val = a.get(attr)
            if isinstance(val, str) and len(val.strip()) > 2:
                nm_clean = _clean(val)
                names.add(nm_clean)
                score = 2
                if _is_product_href(a.get("href", "")):
                    score += 1
                scored.append((nm_clean, score))

    # Common data-* attributes carrying product names
    for attr in [
        "data-product-name",
        "data-item-name",
        "data-name",
        "data-product",
        "data-product-title",
    ]:
        for el in soup.select(f"[*|{attr}] , [{attr}]"):
            val = el.get(attr)
            if isinstance(val, str) and len(val.strip()) > 2:
                nm_clean = _clean(val)
                names.add(nm_clean)
                scored.append((nm_clean, 1))

    # finalize unique list
    # Aggregate best score per unique name
    best = {}
    for n, s in scored:
        k = n.casefold()
        if k not in best or s > best[k][1]:
            best[k] = (n, s)

    # Final filtering and ranking with page-type aware threshold
    ptype = _page_type(soup)
    min_score = 3 if ptype == "category" else 2
    out = []
    for k, (n, s) in best.items():
        if 2 < len(n) < 160 and not _looks_like_junk(n):
            num_words = len(n.split())
            if 1 < num_words <= 12 and s >= min_score:
                out.append((n, s))

    out.sort(key=lambda x: (-x[1], x[0]))
    return [n for n, _ in out]


