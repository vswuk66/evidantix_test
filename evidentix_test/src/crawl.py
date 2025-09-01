import requests
from bs4 import BeautifulSoup
from urllib.parse import urljoin

# Simple breadth-first crawler for a single host.
# Ignores robots.txt deliberately for PoC purposes.

UA = {"User-Agent": "Mozilla/5.0"}


def crawl(start_url: str, limit: int = 30):
    """Crawl pages from start_url up to limit and return list of (url, html).

    PoC crawler: single-host, HTML pages only, shallow queue.
    """
    seen, out, q = set(), [], [start_url]
    parts = start_url.split("/")
    host = parts[2]
    # If starting from a deep URL (e.g., product page), restrict to same path prefix
    # to avoid crawling whole site during product-page runs.
    base_path = "/".join(parts[:4]) if len(parts) > 3 else start_url
    while q and len(out) < limit:
        url = q.pop(0)
        if url in seen:
            continue
        seen.add(url)
        try:
            r = requests.get(url, headers=UA, timeout=12)
            if "text/html" not in r.headers.get("Content-Type", ""):
                continue
            out.append((url, r.text))
            soup = BeautifulSoup(r.text, "lxml")
            for a in soup.find_all("a", href=True):
                nxt = urljoin(url, a["href"])
                if host in nxt and nxt.startswith(base_path):
                    if "#" in nxt:
                        nxt = nxt.split("#", 1)[0]
                    if nxt not in seen:
                        q.append(nxt)
        except Exception:
            # Swallow network/parse errors for robustness in PoC
            pass
    return out


