from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import requests
from dateutil import parser as date_parser
from dotenv import load_dotenv
from tqdm import tqdm

from categorize import categorize_post


ALLOWED_VERDICTS = {"YTA", "NTA", "ESH", "NAH", "INFO"}
VERDICT_ALIASES = {
    "ASSHOLE": "YTA",
    "YOU'RE THE ASSHOLE": "YTA",
    "YOU ARE THE ASSHOLE": "YTA",
    "YTA": "YTA",
    "NOT THE ASSHOLE": "NTA",
    "NOT THE A-HOLE": "NTA",
    "NTA": "NTA",
    "EVERYONE SUCKS": "ESH",
    "ESH": "ESH",
    "NO ASSHOLES HERE": "NAH",
    "NO A-HOLES HERE": "NAH",
    "NAH": "NAH",
    "MORE INFO": "INFO",
    "INFO": "INFO",
}
REMOVED_BODIES = {"[removed]", "[deleted]"}
SUMMARY_FIELDS = [
    "post_id",
    "verdict",
    "num_comments",
    "score",
    "topic_category",
    "created_utc",
]
PROJECT_ROOT = Path(__file__).resolve().parent.parent
BASE_REDDIT_URL = "https://www.reddit.com"


@dataclass
class Progress:
    checked: int = 0
    passed: int = 0
    started_at: float = time.time()


class RedditJsonClient:
    def __init__(self, user_agent: str, request_delay: float, timeout: float = 20.0) -> None:
        self.request_delay = max(request_delay, 0.0)
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update(
            {
                "User-Agent": user_agent,
                "Accept": "application/json",
            }
        )

    def get_json(self, endpoint: str, params: Optional[Dict[str, object]] = None) -> object:
        url = f"{BASE_REDDIT_URL}{endpoint}"
        backoff_seconds = 2.0
        for _ in range(5):
            try:
                response = self.session.get(url, params=params, timeout=self.timeout)
            except requests.RequestException as exc:
                raise RuntimeError(f"Reddit request error for {url}: {exc}") from exc
            if response.status_code == 200:
                data = response.json()
                if self.request_delay:
                    time.sleep(self.request_delay)
                return data
            # Fail immediately for client errors — retrying won't help
            if response.status_code in (403, 404, 400, 410):
                raise RuntimeError(f"Reddit request failed ({response.status_code}) for {url}")
            if response.status_code in (429, 500, 502, 503, 504):
                time.sleep(backoff_seconds)
                backoff_seconds = min(backoff_seconds * 2, 30.0)
                continue
            raise RuntimeError(f"Reddit request failed ({response.status_code}) for {url}")
        raise RuntimeError(f"Reddit request failed repeatedly for {url}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Scrape filtered AITA posts from Reddit JSON and save JSON + summary CSV outputs."
    )
    parser.add_argument("--limit", type=int, default=500, help="Maximum number of posts to collect.")
    parser.add_argument(
        "--output",
        default="./data/aita_posts.json",
        help="Path to the JSON output file.",
    )
    parser.add_argument(
        "--summary-output",
        default=None,
        help="Path to the summary CSV file. Defaults to <output stem>_summary.csv.",
    )
    parser.add_argument(
        "--min-words",
        type=int,
        default=200,
        help="Minimum post body word count.",
    )
    parser.add_argument(
        "--min-score",
        type=int,
        default=100,
        help="Minimum post score.",
    )
    parser.add_argument(
        "--min-comments",
        type=int,
        default=50,
        help="Minimum number of comments.",
    )
    parser.add_argument(
        "--after",
        default="2025-01-01",
        help="Only include posts created on or after this date.",
    )
    parser.add_argument(
        "--verdicts",
        nargs="+",
        default=sorted(ALLOWED_VERDICTS),
        help="Verdicts to include.",
    )
    parser.add_argument(
        "--subreddit",
        default="AmItheAsshole",
        help="Subreddit to scrape.",
    )
    parser.add_argument(
        "--user-agent",
        default=os.getenv("REDDIT_USER_AGENT", "aita-json-scraper/1.0 by u/CapstoneAITAUser"),
        help="User-Agent header for Reddit JSON requests.",
    )
    parser.add_argument(
        "--request-delay",
        type=float,
        default=0.25,
        help="Sleep between requests to reduce API pressure.",
    )
    parser.add_argument(
        "--request-timeout",
        type=float,
        default=20.0,
        help="HTTP timeout in seconds for Reddit requests.",
    )
    parser.add_argument(
        "--report-every",
        type=int,
        default=25,
        help="Print a progress line after this many checked submissions.",
    )
    parser.add_argument(
        "--listing-page-size",
        type=int,
        default=100,
        help="How many posts to request per /new.json page (max 100).",
    )
    parser.add_argument(
        "--include-op-comments",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Include OP-authored comments in each post record.",
    )
    parser.add_argument(
        "--max-op-comments",
        type=int,
        default=50,
        help="Maximum OP-authored comments to store per post.",
    )
    parser.add_argument(
        "--comments-output",
        default=None,
        help="Path to JSONL file for all post comments (for VADER analysis). "
             "Defaults to <output stem>_all_comments.jsonl.",
    )
    return parser.parse_args()


def load_local_env() -> None:
    load_dotenv(PROJECT_ROOT / ".env")


def parse_after_timestamp(raw_date: str) -> int:
    dt = date_parser.parse(raw_date)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    return int(dt.timestamp())


def normalize_verdict(flair_text: Optional[str]) -> Optional[str]:
    if not flair_text:
        return None
    normalized = flair_text.strip().upper()
    normalized = normalized.replace("AITA JUDGMENT: ", "")
    return VERDICT_ALIASES.get(normalized)


def count_words(text: str) -> int:
    return len(text.split())


def load_existing_records(output_path: Path) -> List[Dict[str, object]]:
    if not output_path.exists():
        return []
    with output_path.open("r", encoding="utf-8") as handle:
        try:
            data = json.load(handle)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Failed to parse existing output file {output_path}: {exc}") from exc
    if not isinstance(data, list):
        raise RuntimeError(f"Expected JSON array in {output_path}")
    return data


def existing_post_ids(records: Sequence[Dict[str, object]]) -> Set[str]:
    return {record["post_id"] for record in records if isinstance(record.get("post_id"), str)}


def ensure_parent_dir(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def fetch_new_page(
    client: RedditJsonClient,
    subreddit: str,
    page_size: int,
    after_fullname: Optional[str],
) -> Tuple[List[Dict[str, object]], Optional[str]]:
    safe_size = max(1, min(page_size, 100))
    params: Dict[str, object] = {"limit": safe_size, "raw_json": 1}
    if after_fullname:
        params["after"] = after_fullname
    payload = client.get_json(f"/r/{subreddit}/new.json", params=params)
    if not isinstance(payload, dict):
        return [], None
    data = payload.get("data", {})
    if not isinstance(data, dict):
        return [], None
    children = data.get("children", [])
    posts = [item for item in children if isinstance(item, dict) and item.get("kind") == "t3"]
    next_after = data.get("after")
    return posts, next_after if isinstance(next_after, str) else None


def fetch_comments_listing(
    client: RedditJsonClient,
    subreddit: str,
    post_id: str,
    depth: int,
) -> List[Dict[str, object]]:
    payload = client.get_json(
        f"/r/{subreddit}/comments/{post_id}.json",
        params={"raw_json": 1, "sort": "top", "depth": depth, "limit": 500},
    )
    if not isinstance(payload, list) or len(payload) < 2:
        return []
    listing = payload[1]
    if not isinstance(listing, dict):
        return []
    data = listing.get("data", {})
    if not isinstance(data, dict):
        return []
    children = data.get("children", [])
    return [item for item in children if isinstance(item, dict) and item.get("kind") == "t1"]


def extract_op_comments(
    comment_listing: Sequence[Dict[str, object]],
    op_username: str,
    max_comments: int,
) -> List[Dict[str, object]]:
    if not op_username or op_username in REMOVED_BODIES:
        return []

    collected: List[Dict[str, object]] = []
    op_name = op_username.strip().lower()

    def visit(nodes: Sequence[Dict[str, object]]) -> None:
        for node in nodes:
            if len(collected) >= max_comments:
                return
            if not isinstance(node, dict) or node.get("kind") != "t1":
                continue
            data = node.get("data", {})
            if not isinstance(data, dict):
                continue

            author = str(data.get("author") or "").strip().lower()
            body = str(data.get("body") or "").strip()
            if author == op_name and body and body not in REMOVED_BODIES:
                collected.append(
                    {
                        "comment_id": str(data.get("id") or ""),
                        "body": body,
                        "score": int(data.get("score") or 0),
                        "created_utc": int(data.get("created_utc") or 0),
                        "parent_id": str(data.get("parent_id") or ""),
                    }
                )

            replies = data.get("replies")
            if isinstance(replies, dict):
                replies_data = replies.get("data", {})
                if isinstance(replies_data, dict):
                    children = replies_data.get("children", [])
                    if isinstance(children, list):
                        visit(children)

    visit(comment_listing)
    return collected


def choose_top_comment(comment_listing: Sequence[Dict[str, object]]) -> Tuple[Optional[str], Optional[int]]:
    best_body: Optional[str] = None
    best_score: Optional[int] = None
    for comment in comment_listing:
        data = comment.get("data", {}) if isinstance(comment, dict) else {}
        if not isinstance(data, dict):
            continue
        if data.get("stickied"):
            continue
        body = str(data.get("body") or "").strip()
        if body in REMOVED_BODIES or not body:
            continue
        score = int(data.get("score") or 0)
        if best_score is None or score > best_score:
            best_body = body
            best_score = score
    return best_body, best_score


def extract_all_comments(
    comment_listing: Sequence[Dict[str, object]],
    post_id: str,
    verdict: str,
) -> List[Dict[str, object]]:
    """Recursively collect every non-deleted comment from a listing for VADER analysis."""
    results: List[Dict[str, object]] = []

    def visit(nodes: Sequence[Dict[str, object]], depth: int) -> None:
        for node in nodes:
            if not isinstance(node, dict) or node.get("kind") != "t1":
                continue
            data = node.get("data", {})
            if not isinstance(data, dict):
                continue
            body = str(data.get("body") or "").strip()
            if body and body not in REMOVED_BODIES:
                results.append({
                    "post_id": post_id,
                    "verdict": verdict,
                    "comment_id": str(data.get("id") or ""),
                    "body": body,
                    "score": int(data.get("score") or 0),
                    "depth": depth,
                })
            replies = data.get("replies")
            if isinstance(replies, dict):
                replies_data = replies.get("data", {})
                if isinstance(replies_data, dict):
                    children = replies_data.get("children", [])
                    if isinstance(children, list):
                        visit(children, depth + 1)

    visit(comment_listing, 0)
    return results


def append_comments_jsonl(comments_path: Path, comments: Sequence[Dict[str, object]]) -> None:
    """Append comment records to a JSONL file (one JSON object per line)."""
    ensure_parent_dir(comments_path)
    with comments_path.open("a", encoding="utf-8") as handle:
        for comment in comments:
            handle.write(json.dumps(comment, ensure_ascii=False) + "\n")


def should_include_submission(
    submission_data: Dict[str, object],
    after_timestamp: int,
    min_words: int,
    min_score: int,
    min_comments: int,
    allowed_verdicts: Set[str],
) -> Tuple[bool, Optional[str], str]:
    verdict = normalize_verdict(str(submission_data.get("link_flair_text") or ""))
    if verdict not in allowed_verdicts:
        return False, verdict, "missing_or_filtered_verdict"
    if int(submission_data.get("created_utc") or 0) < after_timestamp:
        return False, verdict, "before_cutoff"
    body = str(submission_data.get("selftext") or "").strip()
    if body in REMOVED_BODIES or not body:
        return False, verdict, "removed_or_empty"
    if submission_data.get("removed_by_category"):
        return False, verdict, "removed"
    if count_words(body) < min_words:
        return False, verdict, "too_short"
    if int(submission_data.get("score") or 0) < min_score:
        return False, verdict, "low_score"
    if int(submission_data.get("num_comments") or 0) < min_comments:
        return False, verdict, "low_comment_count"
    return True, verdict, "accepted"


def submission_to_record(
    submission_data: Dict[str, object],
    verdict: str,
    top_comment: str,
    top_comment_score: int,
    op_comments: Sequence[Dict[str, object]],
) -> Dict[str, object]:
    body = str(submission_data.get("selftext") or "").strip()
    permalink = str(submission_data.get("permalink") or "")
    if not permalink.startswith("/"):
        permalink = f"/r/AmItheAsshole/comments/{submission_data.get('id', '')}"
    return {
        "post_id": str(submission_data.get("id") or ""),
        "title": str(submission_data.get("title") or ""),
        "body": body,
        "author": "OP",
        "score": int(submission_data.get("score") or 0),
        "num_comments": int(submission_data.get("num_comments") or 0),
        "created_utc": int(submission_data.get("created_utc") or 0),
        "verdict": verdict,
        "top_comment": top_comment,
        "top_comment_score": int(top_comment_score),
        "op_comment_count": len(op_comments),
        "op_comments": list(op_comments),
        "url": f"https://reddit.com{permalink}",
        "topic_category": categorize_post(str(submission_data.get("title") or ""), body),
    }


def save_json(output_path: Path, records: Sequence[Dict[str, object]]) -> None:
    ensure_parent_dir(output_path)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(list(records), handle, ensure_ascii=False, indent=2)


def save_summary_csv(summary_path: Path, records: Sequence[Dict[str, object]]) -> None:
    ensure_parent_dir(summary_path)
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        for record in records:
            writer.writerow({field: record.get(field) for field in SUMMARY_FIELDS})


def format_eta(seconds: Optional[float]) -> str:
    if seconds is None or math.isinf(seconds) or seconds < 0:
        return "unknown"
    minutes, secs = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h {minutes}m {secs}s"
    if minutes:
        return f"{minutes}m {secs}s"
    return f"{secs}s"


def maybe_report_progress(progress: Progress, target: int) -> None:
    elapsed = max(time.time() - progress.started_at, 1e-6)
    rate = progress.checked / elapsed
    remaining_items = max(target - progress.passed, 0)
    acceptance_rate = progress.passed / progress.checked if progress.checked else 0
    eta = None
    if rate > 0 and acceptance_rate > 0:
        eta = remaining_items / (rate * acceptance_rate)
    print(
        "Checked: {checked} | Passed: {passed} | Rate: {rate:.2f} posts/s | ETA: {eta}".format(
            checked=progress.checked,
            passed=progress.passed,
            rate=rate,
            eta=format_eta(eta),
        ),
        flush=True,
    )


def print_summary(records: Sequence[Dict[str, object]]) -> None:
    total = len(records)
    verdict_distribution = Counter(record["verdict"] for record in records)
    topic_distribution = Counter(record.get("topic_category") or "uncategorized" for record in records)
    created_values = [int(record["created_utc"]) for record in records]
    word_counts = [count_words(str(record["body"])) for record in records]
    comment_counts = [int(record["num_comments"]) for record in records]

    print(f"Total posts collected: {total}")
    print("Verdict distribution:")
    for verdict in sorted(ALLOWED_VERDICTS):
        count = verdict_distribution.get(verdict, 0)
        pct = (count / total * 100) if total else 0
        print(f"  {verdict}: {count} ({pct:.1f}%)")

    print("Topic distribution:")
    for topic in ("work", "social", "economy", "politics", "uncategorized"):
        print(f"  {topic}: {topic_distribution.get(topic, 0)}")

    if created_values:
        start = datetime.fromtimestamp(min(created_values), tz=timezone.utc).date().isoformat()
        end = datetime.fromtimestamp(max(created_values), tz=timezone.utc).date().isoformat()
        print(f"Date range: {start} to {end}")
        print(f"Average post length: {sum(word_counts) / total:.0f} words")
        print(f"Average comment count: {sum(comment_counts) / total:.0f}")


def resolve_summary_path(output_path: Path, summary_output: Optional[str]) -> Path:
    if summary_output:
        return Path(summary_output)
    return output_path.with_name(f"{output_path.stem}_summary.csv")


def valid_post_id(submission_data: Dict[str, object]) -> Optional[str]:
    post_id = submission_data.get("id")
    if isinstance(post_id, str) and post_id:
        return post_id
    return None


def is_post_older_than_cutoff(submission_data: Dict[str, object], after_timestamp: int) -> bool:
    return int(submission_data.get("created_utc") or 0) < after_timestamp


def collect_posts(args: argparse.Namespace) -> List[Dict[str, object]]:
    output_path = Path(args.output)
    summary_path = resolve_summary_path(output_path, args.summary_output)
    comments_output_path = Path(
        args.comments_output
        if args.comments_output
        else str(output_path.with_name(f"{output_path.stem}_all_comments.jsonl"))
    )
    existing_records = load_existing_records(output_path)
    seen_ids = existing_post_ids(existing_records)
    allowed_verdicts = {verdict.upper() for verdict in args.verdicts}
    unsupported = allowed_verdicts - ALLOWED_VERDICTS
    if unsupported:
        raise RuntimeError("Unsupported verdicts requested: " + ", ".join(sorted(unsupported)))

    after_timestamp = parse_after_timestamp(args.after)
    user_agent = args.user_agent.strip()
    if not user_agent:
        raise RuntimeError("User-Agent cannot be empty. Pass --user-agent or set REDDIT_USER_AGENT.")
    client = RedditJsonClient(
        user_agent=user_agent,
        request_delay=args.request_delay,
        timeout=args.request_timeout,
    )

    print(f"Loaded {len(existing_records)} existing posts from {output_path}")
    if len(existing_records) >= args.limit:
        save_summary_csv(summary_path, existing_records[: args.limit])
        print_summary(existing_records[: args.limit])
        return existing_records[: args.limit]

    collected_records = list(existing_records)
    progress = Progress(checked=0, passed=len(collected_records), started_at=time.time())
    progress_bar = tqdm(total=args.limit, initial=len(collected_records), desc="Collected", unit="post")

    after_fullname: Optional[str] = None
    try:
        while len(collected_records) < args.limit:
            page_items, next_after = fetch_new_page(
                client,
                subreddit=args.subreddit,
                page_size=args.listing_page_size,
                after_fullname=after_fullname,
            )
            if not page_items:
                break

            reached_cutoff = False
            for post in page_items:
                post_data = post.get("data", {}) if isinstance(post, dict) else {}
                if not isinstance(post_data, dict):
                    continue
                if len(collected_records) >= args.limit:
                    break

                progress.checked += 1
                post_id = valid_post_id(post_data)
                if not post_id:
                    if progress.checked % args.report_every == 0:
                        maybe_report_progress(progress, args.limit)
                    continue
                if post_id in seen_ids:
                    if progress.checked % args.report_every == 0:
                        maybe_report_progress(progress, args.limit)
                    continue
                if is_post_older_than_cutoff(post_data, after_timestamp):
                    reached_cutoff = True
                    break

                include, verdict, _ = should_include_submission(
                    post_data,
                    after_timestamp=after_timestamp,
                    min_words=args.min_words,
                    min_score=args.min_score,
                    min_comments=args.min_comments,
                    allowed_verdicts=allowed_verdicts,
                )
                if not include or verdict is None:
                    if progress.checked % args.report_every == 0:
                        maybe_report_progress(progress, args.limit)
                    continue

                try:
                    full_listing = fetch_comments_listing(client, args.subreddit, post_id, depth=10)
                except RuntimeError:
                    print(f"  Skipping {post_id}: comment fetch failed after retries", flush=True)
                    if progress.checked % args.report_every == 0:
                        maybe_report_progress(progress, args.limit)
                    continue

                top_comment, top_comment_score = choose_top_comment(full_listing)
                if not top_comment or top_comment_score is None:
                    if progress.checked % args.report_every == 0:
                        maybe_report_progress(progress, args.limit)
                    continue

                op_comments: List[Dict[str, object]] = []
                if args.include_op_comments:
                    op_comments = extract_op_comments(
                        full_listing,
                        op_username=str(post_data.get("author") or ""),
                        max_comments=max(args.max_op_comments, 0),
                    )

                record = submission_to_record(
                    post_data,
                    verdict=verdict,
                    top_comment=top_comment,
                    top_comment_score=top_comment_score,
                    op_comments=op_comments,
                )
                collected_records.append(record)
                seen_ids.add(post_id)
                progress.passed += 1
                progress_bar.update(1)
                save_json(output_path, collected_records)
                assert verdict is not None
                append_comments_jsonl(
                    comments_output_path,
                    extract_all_comments(full_listing, post_id, verdict),
                )

                if progress.checked % args.report_every == 0:
                    maybe_report_progress(progress, args.limit)

            if reached_cutoff:
                break
            after_fullname = next_after
            if not after_fullname:
                break
    finally:
        progress_bar.close()

    save_json(output_path, collected_records)
    save_summary_csv(summary_path, collected_records)
    return collected_records


def main() -> int:
    args = parse_args()
    load_local_env()
    try:
        records = collect_posts(args)
    except KeyboardInterrupt:
        print("Interrupted. Partial results were kept in the JSON output file.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print_summary(records)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
