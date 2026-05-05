# Reddit AITA Web Scraper (JSON Mode)

This project collects recent, high-engagement posts from [r/AmItheAsshole](https://www.reddit.com/r/AmItheAsshole/) using Reddit's public `.json` endpoints.

## What it collects

Each saved post includes:

- `post_id`
- `title`
- `body`
- `author` (always anonymized to `OP`)
- `score`
- `num_comments`
- `created_utc`
- `verdict`
- `top_comment`
- `top_comment_score`
- `op_comment_count`
- `op_comments` (OP-authored responses only, anonymized)
- `url`
- `topic_category`

The scraper only keeps posts that:

- have a verdict flair in `YTA`, `NTA`, `ESH`, `NAH`, or `INFO`
- were created on or after the configured cutoff date
- have a body length at or above the minimum word threshold
- have a score of at least `100`
- have at least `50` comments
- are not deleted or removed

## Project layout

```text
scraper/
  scrape_aita.py
  categorize.py
requirements.txt
README.md
data/
  aita_posts.json
  aita_posts_summary.csv
```

## Setup

1. Optional but recommended: create a virtual environment.

```powershell
python -m venv .venv
.venv\Scripts\activate
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Set a User-Agent via `.env` or command line.

Copy `.env.example` to `.env` and set:

```env
REDDIT_USER_AGENT=aita-json-scraper/1.0 by u/your_reddit_username
```

No Reddit API client ID/secret is required in JSON mode.

## Usage

```bash
python scraper/scrape_aita.py \
  --limit 500 \
  --output ./data/aita_posts.json \
  --min-words 200 \
  --after 2025-01-01 \
  --verdicts NTA YTA ESH NAH INFO
```

Optional flags:

- `--summary-output ./data/aita_posts_summary.csv`
- `--subreddit AmItheAsshole`
- `--user-agent "aita-json-scraper/1.0 by u/your_reddit_username"`
- `--request-delay 0.25`
- `--report-every 25`
- `--listing-page-size 100`
- `--include-op-comments` / `--no-include-op-comments`
- `--max-op-comments 50`

## Resume behavior

If `aita_posts.json` already exists, the scraper loads existing post IDs and skips them. The JSON file is rewritten after every accepted post so the run can resume after interruption.

## Outputs

- `data/aita_posts.json`: full post records for AI simulation input
- `data/aita_posts_summary.csv`: analysis-friendly summary with one row per post

When the scraper finishes, it prints:

- total posts collected
- verdict distribution
- topic distribution
- date range
- average post length
- average comment count

## Notes

- Only the highest-scoring top-level comment is saved.
- OP follow-up comments can also be captured in `op_comments` when `--include-op-comments` is enabled (default).
- Commenter usernames are never collected.
- The scraper stops once it reaches posts older than the requested cutoff date while iterating the `new` listing.
- Add a short request delay and a clear User-Agent to reduce rate-limit risk.