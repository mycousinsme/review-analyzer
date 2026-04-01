# 🛒 Product Review Scraper & LLM Analyzer

A Python application that scrapes product reviews from an e-commerce page, preprocesses the text, sends each review to an OpenAI-compatible LLM for sentiment analysis, and stores the results in CSV or JSON format.

---

## 📦 Chosen Product URL

```
https://books.toscrape.com/catalogue/a-light-in-the-attic_1000/index.html
```

**Why this URL?**  
[books.toscrape.com](https://books.toscrape.com) is a purpose-built, scraping-friendly sandbox site with no authentication, no CAPTCHA, and a permissive `robots.txt`. It provides realistic product metadata (title, star rating, price, description) that feeds the full pipeline — scraping → preprocessing → LLM analysis → storage — without violating any real retailer's terms of service.

> **To use a different URL** (e.g. a real Amazon or Best Buy page), pass it via `--url` or `PRODUCT_URL`. You may need to extend the parsing logic in `scraper.py` to match the target site's HTML structure.

---

## 🗂️ Project Structure

```
review_analyzer/
├── main.py            # CLI entry point
├── scraper.py         # Scraping + preprocessing + LLM interaction logic
├── requirements.txt   # Python dependencies
├── .env.example       # Template for environment variables
├── .gitignore
└── output/            # Auto-created; stores CSV / JSON results
```

---

## ⚙️ Setup

### 1. Clone & create a virtual environment

```bash
git clone https://github.com/<your-username>/review-analyzer.git
cd review-analyzer

python -m venv .venv
# macOS / Linux
source .venv/bin/activate
# Windows
.venv\Scripts\activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure environment variables

```bash
cp .env.example .env
# Edit .env and add your API key
```

| Variable | Required | Default | Description |
|---|---|---|---|
| `OPENAI_API_KEY` | ✅ Yes | — | Your OpenAI (or compatible) API key |
| `OPENAI_BASE_URL` | No | `https://api.openai.com/v1` | Override for local / alternative LLMs |
| `OPENAI_MODEL` | No | `gpt-3.5-turbo` | Model to use for analysis |
| `PRODUCT_URL` | No | books.toscrape demo URL | Default product page to scrape |

> **API keys are never hardcoded.** The app reads them exclusively from environment variables (or a `.env` file loaded by `python-dotenv`).

---

## 🚀 Running the Application

### Basic usage (CSV output, default URL)

```bash
python main.py
```

### Custom URL, JSON output

```bash
python main.py --url "https://books.toscrape.com/catalogue/the-grand-design_405/index.html" --output json
```

### Test the scraper without calling the LLM

```bash
python main.py --no-llm
```

### Use a different model (e.g. GPT-4o-mini)

```bash
python main.py --model gpt-4o-mini
```

### Use a local LLM (e.g. Ollama)

```bash
OPENAI_BASE_URL=http://localhost:11434/v1 OPENAI_API_KEY=ollama python main.py --model llama3
```

### All options

```
python main.py --help

optional arguments:
  --url URL          Product page URL to scrape
  --output {csv,json}
  --model MODEL      LLM model name
  --no-llm           Skip LLM analysis
```

---

## 🔄 Pipeline Overview

```
┌─────────────────────┐
│  1. Scrape          │  requests + BeautifulSoup
│  Product page URL   │  Extract title, rating, price, review text
└────────┬────────────┘
         │
┌────────▼────────────┐
│  2. Preprocess      │  clean_text() — strip non-ASCII, collapse whitespace
│  Review text        │  chunk_text() — split long reviews into token-sized chunks
└────────┬────────────┘
         │
┌────────▼────────────┐
│  3. LLM Analysis    │  OpenAI-compatible Chat Completions API
│  Per review chunk   │  Generates: sentiment label + key point (1-2 sentences)
└────────┬────────────┘
         │
┌────────▼────────────┐
│  4. Store Results   │  Pandas DataFrame → CSV or JSON
│  output/ directory  │  Columns: product_title, author, rating, date,
└─────────────────────┘            review_text, llm_summary, source_url, scraped_at
```

---

## 📄 Output Schema

| Column | Description |
|---|---|
| `product_title` | Name of the product |
| `product_price` | Listed price |
| `author` | Reviewer name (or synthesised label) |
| `rating` | Star rating (1–5) |
| `date` | Review date (YYYY-MM-DD) |
| `review_text` | Cleaned review body |
| `llm_summary` | LLM-generated sentiment + key point |
| `source_url` | URL that was scraped |
| `scraped_at` | UTC timestamp of scrape |

---

## 🛡️ Error Handling

| Scenario | Handling |
|---|---|
| Network timeout / HTTP error | Exponential back-off, up to 3 retries |
| `openai.RateLimitError` | Exponential back-off with jitter |
| `openai.APIError` | Retry up to 3 times, then record error string |
| No reviews found | Log error and exit with code 1 |
| Missing `OPENAI_API_KEY` | Log descriptive error and exit (unless `--no-llm`) |

---

## ⚠️ Limitations

- **books.toscrape.com** has no real user reviews; the app treats the product description sentences as review records to exercise the full pipeline. For sites with genuine reviews (Amazon, Best Buy), extend the CSS selectors in `scraper.py`.
- Anti-scraping measures (JavaScript rendering, CAPTCHAs, IP blocks) on real retail sites are **not** handled. Use Playwright or Scrapy-Splash for JS-heavy pages.
- Token counting uses a simple character-based heuristic (`len // 4`). For precise counts install `tiktoken` and replace `_count_tokens()`.
- The LLM prompt is tuned for English-language reviews.

---

## 🤝 Dependencies

| Library | Purpose |
|---|---|
| `requests` | HTTP requests |
| `beautifulsoup4` + `lxml` | HTML parsing |
| `pandas` | DataFrame & CSV/JSON output |
| `numpy` | Numerical utilities |
| `openai` | OpenAI-compatible API client |
| `tiktoken` | Token counting (optional, heuristic fallback included) |
| `python-dotenv` | Load `.env` file |

---

## 📜 License

MIT — free to use, modify, and distribute.
