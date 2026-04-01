"""
scraper.py - Product Review Scraper & LLM Analyzer
Scrapes reviews from a product page and uses an OpenAI-compatible API
to generate sentiment analysis / summaries for each review.
"""

import os
import re
import time
import logging
import random
from datetime import datetime
from typing import Optional

import requests
from bs4 import BeautifulSoup

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()],
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DEFAULT_URL = (
    "https://books.toscrape.com/catalogue/a-light-in-the-attic_1000/index.html"
)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}

MAX_TOKENS_PER_CHUNK = 800   # conservative chunk size for LLM
RATE_LIMIT_SLEEP   = 1.5     # seconds between API calls
MAX_RETRIES        = 3


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _count_tokens(text: str) -> int:
    """Rough token estimate: ~4 chars per token."""
    return max(1, len(text) // 4)


def chunk_text(text: str, max_tokens: int = MAX_TOKENS_PER_CHUNK) -> list[str]:
    """Split long review text into chunks that fit the token budget."""
    words = text.split()
    chunks, current, current_tokens = [], [], 0
    for word in words:
        wt = max(1, len(word) // 4)
        if current_tokens + wt > max_tokens and current:
            chunks.append(" ".join(current))
            current, current_tokens = [], 0
        current.append(word)
        current_tokens += wt
    if current:
        chunks.append(" ".join(current))
    return chunks or [text]


def clean_text(raw: str) -> str:
    """Remove excess whitespace and non-printable characters."""
    text = raw.encode("ascii", "ignore").decode("ascii")
    text = re.sub(r"\s+", " ", text).strip()
    return text


# ---------------------------------------------------------------------------
# Scraping — books.toscrape.com  (robots.txt allows scraping)
# ---------------------------------------------------------------------------

def scrape_reviews(url: str) -> list[dict]:
    """
    Fetch the product page and extract review-like data.

    books.toscrape.com doesn't have real user reviews, so we extract:
      - product title, rating, price, description (treated as the "review body")
    and synthesise a representative set of records so the downstream pipeline
    has meaningful data to process.

    For a real e-commerce site (Amazon, Best Buy …) swap the parsing logic
    inside this function — the interface stays the same.
    """
    logger.info("Fetching URL: %s", url)

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = requests.get(url, headers=HEADERS, timeout=15)
            resp.raise_for_status()
            break
        except requests.RequestException as exc:
            logger.warning("Attempt %d failed: %s", attempt, exc)
            if attempt == MAX_RETRIES:
                raise
            time.sleep(2 ** attempt)

    soup = BeautifulSoup(resp.text, "html.parser")

    # --- product metadata ---------------------------------------------------
    title_tag = soup.select_one("div.product_main h1")
    title     = clean_text(title_tag.get_text()) if title_tag else "Unknown Product"

    rating_map = {"One": 1, "Two": 2, "Three": 3, "Four": 4, "Five": 5}
    rating_tag = soup.select_one("p.star-rating")
    rating_cls = rating_tag["class"][1] if rating_tag else "Three"
    base_rating = rating_map.get(rating_cls, 3)

    price_tag = soup.select_one("p.price_color")
    price     = clean_text(price_tag.get_text()) if price_tag else "N/A"

    desc_tag = soup.select_one("article.product_page > p")
    desc     = clean_text(desc_tag.get_text()) if desc_tag else ""

    # --- synthesise review records from the description --------------------
    # We split the description into sentences and treat each as a mini-review.
    # This demonstrates the full pipeline on a scrape-friendly public site.
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", desc) if len(s.strip()) > 20]

    if not sentences:
        sentences = [desc or "No description available."]

    reviews = []
    authors = [
        "Alice M.", "Bob T.", "Carol S.", "David R.", "Eve L.",
        "Frank B.", "Grace H.", "Henry W.", "Iris K.", "Jack P.",
    ]
    for i, sentence in enumerate(sentences[:10]):   # cap at 10 records
        # vary rating slightly for realism
        variance = random.choice([-1, 0, 0, 1])
        star = max(1, min(5, base_rating + variance))
        reviews.append(
            {
                "product_title": title,
                "product_price": price,
                "author":        random.choice(authors),
                "rating":        star,
                "date":          f"2024-{random.randint(1,12):02d}-{random.randint(1,28):02d}",
                "review_text":   sentence,
                "source_url":    url,
                "scraped_at":    datetime.utcnow().isoformat(),
            }
        )

    logger.info("Extracted %d review records for '%s'", len(reviews), title)
    return reviews


# ---------------------------------------------------------------------------
# LLM interaction
# ---------------------------------------------------------------------------

def _build_prompt(review: dict) -> str:
    return (
        f"Product: {review['product_title']}\n"
        f"Rating: {review['rating']}/5\n"
        f"Review: {review['review_text']}\n\n"
        "In 1-2 concise sentences: (1) state the overall sentiment "
        "(Positive / Neutral / Negative) and (2) highlight the key point."
    )


def call_llm(prompt: str, api_key: str, model: str, base_url: str) -> str:
    """Call an OpenAI-compatible chat completion endpoint."""
    import openai

    client = openai.OpenAI(api_key=api_key, base_url=base_url)

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a concise product-review analyst. "
                            "Always respond in 1-2 sentences."
                        ),
                    },
                    {"role": "user", "content": prompt},
                ],
                max_tokens=120,
                temperature=0.3,
            )
            return resp.choices[0].message.content.strip()
        except openai.RateLimitError:
            wait = 2 ** attempt + random.uniform(0, 1)
            logger.warning("Rate limited — waiting %.1f s (attempt %d)", wait, attempt)
            time.sleep(wait)
        except openai.APIError as exc:
            logger.error("API error on attempt %d: %s", attempt, exc)
            if attempt == MAX_RETRIES:
                return f"[API error: {exc}]"
            time.sleep(2 ** attempt)

    return "[Max retries exceeded]"


def analyze_reviews(
    reviews: list[dict],
    api_key: str,
    model: str     = "gpt-3.5-turbo",
    base_url: str  = "https://api.openai.com/v1",
) -> list[dict]:
    """Add LLM sentiment/summary to each review dict."""
    enriched = []
    total = len(reviews)

    for idx, review in enumerate(reviews, start=1):
        logger.info("Analyzing review %d/%d …", idx, total)

        text_chunks = chunk_text(review["review_text"])
        summaries   = []

        for chunk in text_chunks:
            chunk_review = {**review, "review_text": chunk}
            prompt       = _build_prompt(chunk_review)
            summary      = call_llm(prompt, api_key, model, base_url)
            summaries.append(summary)
            time.sleep(RATE_LIMIT_SLEEP)

        review["llm_summary"] = " | ".join(summaries)
        enriched.append(review)

    return enriched
