"""
main.py - CLI entry point for the Review Scraper & LLM Analyzer.

Usage:
    python main.py [--url URL] [--output {csv,json}] [--model MODEL]

Environment variables required:
    OPENAI_API_KEY   - Your OpenAI (or compatible) API key
    OPENAI_BASE_URL  - (optional) Base URL, defaults to https://api.openai.com/v1
    OPENAI_MODEL     - (optional) Model name, defaults to gpt-3.5-turbo
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path

import pandas as pd

from scraper import scrape_reviews, analyze_reviews, DEFAULT_URL

logger = logging.getLogger(__name__)


def save_output(data: list[dict], fmt: str, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    if fmt == "json":
        out_path = out_dir / "reviews_output.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
    else:
        out_path = out_dir / "reviews_output.csv"
        df = pd.DataFrame(data)
        df.to_csv(out_path, index=False, encoding="utf-8")
    logger.info("Saved %d records → %s", len(data), out_path)
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Scrape product reviews and analyse them with an LLM."
    )
    parser.add_argument(
        "--url",
        default=os.getenv("PRODUCT_URL", DEFAULT_URL),
        help="Product page URL to scrape (default: books.toscrape.com demo page)",
    )
    parser.add_argument(
        "--output",
        choices=["csv", "json"],
        default="csv",
        help="Output format (default: csv)",
    )
    parser.add_argument(
        "--model",
        default=os.getenv("OPENAI_MODEL", "gpt-3.5-turbo"),
        help="LLM model name (default: gpt-3.5-turbo)",
    )
    parser.add_argument(
        "--no-llm",
        action="store_true",
        help="Skip LLM analysis (useful for testing the scraper only)",
    )
    args = parser.parse_args()

    # ── API key ──────────────────────────────────────────────────────────────
    api_key  = os.getenv("OPENAI_API_KEY", "")
    base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")

    if not args.no_llm and not api_key:
        logger.error(
            "OPENAI_API_KEY environment variable is not set. "
            "Set it or pass --no-llm to skip LLM analysis."
        )
        sys.exit(1)

    # ── Scrape ───────────────────────────────────────────────────────────────
    logger.info("=== Step 1: Scraping reviews ===")
    reviews = scrape_reviews(args.url)

    if not reviews:
        logger.error("No reviews were scraped. Exiting.")
        sys.exit(1)

    # ── LLM analysis ─────────────────────────────────────────────────────────
    if args.no_llm:
        logger.info("Skipping LLM analysis (--no-llm flag set).")
        for r in reviews:
            r["llm_summary"] = "N/A (LLM skipped)"
        enriched = reviews
    else:
        logger.info("=== Step 2: LLM sentiment analysis ===")
        enriched = analyze_reviews(reviews, api_key=api_key, model=args.model, base_url=base_url)

    # ── Save ─────────────────────────────────────────────────────────────────
    logger.info("=== Step 3: Saving results ===")
    out_path = save_output(enriched, fmt=args.output, out_dir=Path("output"))

    print(f"\n✅ Done! Results saved to: {out_path}")
    print(f"   Total reviews processed: {len(enriched)}")

    # Quick preview
    df = pd.DataFrame(enriched)
    print("\n── Preview (first 3 rows) ──────────────────────────────────")
    print(df[["author", "rating", "review_text", "llm_summary"]].head(3).to_string(index=False))


if __name__ == "__main__":
    main()
