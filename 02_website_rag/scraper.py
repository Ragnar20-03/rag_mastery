"""
scraper.py — Web Scraping + HTML Cleaning + Crawling

Responsibilities:
  - Fetch raw HTML from a URL (requests)
  - Strip all noise (nav, footer, scripts) and return clean text (BeautifulSoup)
  - Optionally crawl a whole website (follow links, same domain only)

This is the "document loader" for websites.
In Project 1 this role was played by PyMuPDF — same idea, different source format.
"""

import time
import requests
from urllib.parse import urljoin, urlparse
from bs4 import BeautifulSoup


# ── Config ────────────────────────────────────────────────────────────────────

# Identify ourselves to servers — polite crawling practice.
# Some servers block requests with no User-Agent or with bot-like ones.
HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; WebRAG/1.0; +educational)"
}

# Wait between requests when crawling.
# Without this, you hammer the server with dozens of requests per second.
# 0.5s is a safe default; increase for rate-limited or slow sites.
CRAWL_DELAY = 0.5  # seconds

# ─────────────────────────────────────────────────────────────────────────────


def fetch_html(url: str) -> str | None:
    """
    Download raw HTML from a URL. Returns None on any error.

    Why return None instead of raising?
      When crawling 20+ pages, one bad URL shouldn't crash everything.
      We log the error and skip it gracefully.

    timeout=10: don't wait forever for slow servers.
    raise_for_status(): turns 404/500 HTTP errors into exceptions we can catch.
    """
    try:
        response = requests.get(url, headers=HEADERS, timeout=10)
        response.raise_for_status()
        return response.text
    except requests.RequestException as e:
        print(f"  [skip] {url} — {e}")
        return None


def extract_text(html: str, url: str) -> dict | None:
    """
    Parse raw HTML → clean {url, title, text} dict.

    The core challenge: websites are mostly noise.
    A typical page is ~30% content, 70% navigation/ads/scripts/footers.
    We surgically remove the noise, then extract the signal.

    Returns None if the page has too little content to be useful.
    """
    soup = BeautifulSoup(html, "html.parser")

    # ── Step 1: Nuke noise tags entirely ──────────────────────────────────────
    # decompose() removes the tag AND all its children from the parse tree.
    # These tags NEVER contain readable article content.
    for tag in soup(["script", "style", "nav", "footer", "header",
                     "aside", "form", "noscript", "iframe", "svg"]):
        tag.decompose()

    # ── Step 2: Get the page title ────────────────────────────────────────────
    # We store this as metadata so answers can cite "Python Docs: Functions"
    # instead of just a raw URL.
    title = ""
    if soup.title and soup.title.string:
        title = soup.title.string.strip()

    # ── Step 3: Find the main content container ───────────────────────────────
    # Good HTML uses semantic tags: <article>, <main>.
    # Older/simpler sites use <body>. We prefer semantic → fall back to body.
    # This is the "content heuristic" — not perfect, but good for 90% of sites.
    main_content = (
        soup.find("article")
        or soup.find("main")
        or soup.find(id="content")
        or soup.find(id="main")
        or soup.find(class_="content")
        or soup.body
    )

    if not main_content:
        return None

    # ── Step 4: Extract and clean text ────────────────────────────────────────
    # get_text(separator="\n") puts a newline between each block-level element.
    # Without it, text from adjacent <div>s runs together: "Introductionsome text".
    text = main_content.get_text(separator="\n")

    # Strip whitespace from each line, then drop blank lines.
    # Raw HTML text is full of accidental indentation from the HTML structure.
    lines = [line.strip() for line in text.splitlines()]
    clean_lines = [line for line in lines if line]
    clean_text = "\n".join(clean_lines)

    # Skip near-empty pages (login walls, redirects that didn't fully load, etc.)
    if len(clean_text) < 100:
        return None

    return {"url": url, "title": title, "text": clean_text}


def scrape(url: str) -> dict | None:
    """
    Scrape a single URL.
    Returns {url, title, text} or None if the page couldn't be scraped.

    This is the simple mode: one URL → one page dict.
    """
    html = fetch_html(url)
    if html is None:
        return None
    return extract_text(html, url)


def crawl(start_url: str, max_pages: int = 20) -> list[dict]:
    """
    Crawl a website starting from start_url.

    Strategy: BFS (Breadth-First Search) over links.
      - queue: URLs we want to visit next
      - visited: URLs we've already processed (avoid loops and duplicate work)
      - Only follow links on the same domain (don't wander to external sites)
      - Stop at max_pages so we don't index an entire internet

    Why BFS?
      BFS explores a site level by level — top pages first.
      The homepage links to key sections; those link to details.
      BFS captures the most important content before hitting max_pages.
      DFS would dive deep into one branch and miss the rest of the site.
    """
    domain = urlparse(start_url).netloc
    visited: set[str] = set()
    queue: list[str] = [start_url]
    pages: list[dict] = []

    print(f"\nCrawling: {start_url}  (domain={domain}, max={max_pages} pages)")

    while queue and len(pages) < max_pages:
        url = queue.pop(0)  # pop from front = BFS

        if url in visited:
            continue
        visited.add(url)

        print(f"  [{len(pages) + 1}/{max_pages}] {url}")

        html = fetch_html(url)
        if html is None:
            continue

        page = extract_text(html, url)
        if page:
            pages.append(page)

        # ── Find all links on this page ───────────────────────────────────────
        # We re-parse the raw html (not the cleaned soup) so we still have <a> tags.
        soup = BeautifulSoup(html, "html.parser")
        for a_tag in soup.find_all("a", href=True):
            href = a_tag["href"]

            # urljoin resolves relative paths:
            # urljoin("https://example.com/docs/", "../faq") → "https://example.com/faq"
            full_url = urljoin(url, href)
            parsed = urlparse(full_url)

            # Filters:
            # 1. Only http/https (skip mailto:, javascript:, tel:, etc.)
            # 2. Same domain only (don't crawl Twitter or GitHub when indexing a docs site)
            # 3. Not already visited
            if (parsed.scheme in ("http", "https")
                    and parsed.netloc == domain
                    and full_url not in visited):
                # Strip URL fragment: "page.html#section" and "page.html" are the same page.
                # Without this we'd queue the same page multiple times.
                clean_url = parsed._replace(fragment="").geturl()
                queue.append(clean_url)

        time.sleep(CRAWL_DELAY)  # be polite to the server

    print(f"  Crawled {len(pages)} pages successfully\n")
    return pages
