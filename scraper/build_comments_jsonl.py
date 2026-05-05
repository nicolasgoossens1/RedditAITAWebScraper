from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List

from scrape_aita import RedditJsonClient, extract_all_comments, fetch_comments_listing, load_local_env


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a JSONL of all non-deleted comments for posts listed in a JSON file."
    )
    parser.add_argument("--input", required=True, help="Path to input posts JSON.")
    parser.add_argument("--output", required=True, help="Path to output comments JSONL.")
    parser.add_argument("--subreddit", default="AmItheAsshole", help="Subreddit for comment fetches.")
    parser.add_argument(
        "--user-agent",
        default="aita-json-scraper/1.0 by u/CapstoneAITAUser",
        help="User-Agent header for Reddit JSON requests.",
    )
    parser.add_argument("--request-delay", type=float, default=0.2, help="Delay between requests.")
    parser.add_argument("--request-timeout", type=float, default=30.0, help="Request timeout in seconds.")
    parser.add_argument("--depth", type=int, default=10, help="Comment tree depth.")
    parser.add_argument("--report-every", type=int, default=10, help="Progress print frequency.")
    return parser.parse_args()


def load_posts(input_path: Path) -> List[Dict[str, object]]:
    with input_path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, list):
        raise RuntimeError("Input JSON must be a list of post objects.")
    return [item for item in data if isinstance(item, dict)]


def main() -> int:
    args = parse_args()
    load_local_env()

    input_path = Path(args.input)
    output_path = Path(args.output)
    posts = load_posts(input_path)

    client = RedditJsonClient(
        user_agent=args.user_agent,
        request_delay=args.request_delay,
        timeout=args.request_timeout,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    total_comments = 0
    post_count = len(posts)

    with output_path.open("w", encoding="utf-8") as out:
        for idx, post in enumerate(posts, 1):
            post_id = str(post.get("post_id") or "").strip()
            if not post_id:
                continue
            verdict = str(post.get("verdict") or "").strip().upper()

            try:
                listing = fetch_comments_listing(client, args.subreddit, post_id, depth=max(args.depth, 0))
                comments = extract_all_comments(listing, post_id, verdict)
            except Exception as exc:
                print(f"[{idx}/{post_count}] {post_id}: error: {exc}", file=sys.stderr)
                comments = []

            for comment in comments:
                out.write(json.dumps(comment, ensure_ascii=False) + "\n")

            total_comments += len(comments)
            if idx % max(args.report_every, 1) == 0 or idx == post_count:
                print(f"Processed {idx}/{post_count} posts | comments so far: {total_comments}", flush=True)

    print(f"Wrote {total_comments} comments to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
