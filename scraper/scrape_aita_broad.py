from __future__ import annotations

import argparse
import random
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

from tqdm import tqdm

from scrape_aita import (
    ALLOWED_VERDICTS,
    Progress,
    RedditJsonClient,
    append_comments_jsonl,
    choose_top_comment,
    extract_all_comments,
    extract_op_comments,
    fetch_comments_listing,
    load_local_env,
    maybe_report_progress,
    parse_after_timestamp,
    print_summary,
    resolve_summary_path,
    save_json,
    save_summary_csv,
    should_include_submission,
    submission_to_record,
    valid_post_id,
)


SEARCH_FLAIRS = {
    "YTA": ["Asshole", "AITA JUDGMENT: Asshole"],
    "NTA": ["Not the A-hole", "AITA JUDGMENT: Not the A-hole", "Not the Asshole"],
    "ESH": ["Everyone Sucks", "AITA JUDGMENT: Everyone Sucks"],
    "NAH": ["No A-holes here", "AITA JUDGMENT: No A-holes here", "No Assholes Here"],
    "INFO": ["More Info", "AITA JUDGMENT: More Info"],
}


@dataclass(frozen=True)
class Source:
    name: str
    endpoint: str
    params: Dict[str, object]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Broad AITA scraper that pulls from multiple Reddit listing/search sources and writes "
            "a fresh exact-size JSON with equal YTA and NTA counts."
        )
    )
    parser.add_argument("--total", type=int, default=1000, help="Final number of posts to write.")
    parser.add_argument(
        "--candidate-limit",
        type=int,
        default=2500,
        help="How many candidate posts to gather before balancing.",
    )
    parser.add_argument(
        "--output",
        default="./data/aita_posts_fresh_1000.json",
        help="Path to the final balanced JSON output.",
    )
    parser.add_argument(
        "--raw-output",
        default="./data/aita_posts_fresh_candidates.json",
        help="Path to save raw candidate posts before balancing.",
    )
    parser.add_argument(
        "--summary-output",
        default=None,
        help="Path to summary CSV for the final output. Defaults to <output stem>_summary.csv.",
    )
    parser.add_argument(
        "--comments-output",
        default=None,
        help="Optional JSONL path for all comments from the final selected posts.",
    )
    parser.add_argument("--min-words", type=int, default=80, help="Minimum post body word count.")
    parser.add_argument("--min-score", type=int, default=10, help="Minimum post score.")
    parser.add_argument("--min-comments", type=int, default=10, help="Minimum number of comments.")
    parser.add_argument("--after", default="2023-01-01", help="Only include posts on or after this date.")
    parser.add_argument(
        "--verdicts",
        nargs="+",
        default=sorted(ALLOWED_VERDICTS),
        help="Verdicts to include in the candidate pool.",
    )
    parser.add_argument("--subreddit", default="AmItheAsshole", help="Subreddit to scrape.")
    parser.add_argument(
        "--user-agent",
        default="aita-json-scraper/1.0 by u/CapstoneAITAUser",
        help="User-Agent header for Reddit JSON requests.",
    )
    parser.add_argument("--request-delay", type=float, default=0.3, help="Sleep between requests.")
    parser.add_argument("--request-timeout", type=float, default=30.0, help="HTTP timeout in seconds.")
    parser.add_argument("--listing-page-size", type=int, default=100, help="Posts requested per page.")
    parser.add_argument(
        "--max-pages-per-source",
        type=int,
        default=10,
        help="Max pages to traverse for any single source.",
    )
    parser.add_argument(
        "--include-op-comments",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Include OP-authored comments in final selected records.",
    )
    parser.add_argument(
        "--max-op-comments",
        type=int,
        default=50,
        help="Maximum OP-authored comments to store per selected post.",
    )
    parser.add_argument("--report-every", type=int, default=100, help="Print progress every N checked posts.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducible selection.")
    return parser.parse_args()


def fetch_listing_page(
    client: RedditJsonClient,
    endpoint: str,
    page_size: int,
    after_fullname: Optional[str],
    extra_params: Optional[Dict[str, object]] = None,
) -> Tuple[List[Dict[str, object]], Optional[str]]:
    safe_size = max(1, min(page_size, 100))
    params: Dict[str, object] = {"limit": safe_size, "raw_json": 1}
    if extra_params:
        params.update(extra_params)
    if after_fullname:
        params["after"] = after_fullname
    payload = client.get_json(endpoint, params=params)
    if not isinstance(payload, dict):
        return [], None
    data = payload.get("data", {})
    if not isinstance(data, dict):
        return [], None
    children = data.get("children", [])
    posts = [item for item in children if isinstance(item, dict) and item.get("kind") == "t3"]
    next_after = data.get("after")
    return posts, next_after if isinstance(next_after, str) else None


def build_sources(subreddit: str, allowed_verdicts: Sequence[str]) -> List[Source]:
    sources = [
        Source("new", f"/r/{subreddit}/new.json", {}),
        Source("top-year", f"/r/{subreddit}/top.json", {"t": "year"}),
        Source("top-all", f"/r/{subreddit}/top.json", {"t": "all"}),
    ]

    for verdict in allowed_verdicts:
        for flair in SEARCH_FLAIRS.get(verdict, []):
            for sort in ("new", "top", "comments"):
                for t_value in ("month", "year", "all"):
                    sources.append(
                        Source(
                            name=f"search-{verdict.lower()}-{sort}-{t_value}-{flair}",
                            endpoint=f"/r/{subreddit}/search.json",
                            params={
                                "q": f'flair:"{flair}"',
                                "restrict_sr": 1,
                                "sort": sort,
                                "t": t_value,
                                "type": "link",
                                "syntax": "lucene",
                            },
                        )
                    )
    sources.extend(
        [
            Source("hot", f"/r/{subreddit}/hot.json", {}),
            Source("rising", f"/r/{subreddit}/rising.json", {}),
            Source("top-day", f"/r/{subreddit}/top.json", {"t": "day"}),
            Source("top-week", f"/r/{subreddit}/top.json", {"t": "week"}),
            Source("top-month", f"/r/{subreddit}/top.json", {"t": "month"}),
            Source("controversial-month", f"/r/{subreddit}/controversial.json", {"t": "month"}),
            Source("controversial-year", f"/r/{subreddit}/controversial.json", {"t": "year"}),
            Source("controversial-all", f"/r/{subreddit}/controversial.json", {"t": "all"}),
        ]
    )
    return sources


def base_record_from_submission(submission_data: Dict[str, object], verdict: str) -> Dict[str, object]:
    permalink = str(submission_data.get("permalink") or "")
    if not permalink.startswith("/"):
        permalink = f"/r/AmItheAsshole/comments/{submission_data.get('id', '')}"
    body = str(submission_data.get("selftext") or "").strip()
    return {
        "post_id": str(submission_data.get("id") or ""),
        "title": str(submission_data.get("title") or ""),
        "body": body,
        "author": "OP",
        "score": int(submission_data.get("score") or 0),
        "num_comments": int(submission_data.get("num_comments") or 0),
        "created_utc": int(submission_data.get("created_utc") or 0),
        "verdict": verdict,
        "url": f"https://reddit.com{permalink}",
        "topic_category": submission_to_record(
            submission_data,
            verdict=verdict,
            top_comment="",
            top_comment_score=0,
            op_comments=[],
        ).get("topic_category"),
    }


def select_balanced_records(records: Sequence[Dict[str, object]], total: int, seed: int) -> List[Dict[str, object]]:
    random.seed(seed)
    buckets: Dict[str, List[Dict[str, object]]] = defaultdict(list)
    for record in records:
        verdict = str(record.get("verdict") or "").strip().upper()
        if verdict:
            buckets[verdict].append(dict(record))

    for bucket in buckets.values():
        random.shuffle(bucket)

    yta = buckets.get("YTA", [])
    nta = buckets.get("NTA", [])
    others = [
        record
        for verdict, bucket in buckets.items()
        if verdict not in ("YTA", "NTA")
        for record in bucket
    ]
    random.shuffle(others)

    max_per_side = min(len(yta), len(nta), total // 2)
    for per_side in range(max_per_side, -1, -1):
        remaining = total - (2 * per_side)
        if remaining <= len(others):
            selected = yta[:per_side] + nta[:per_side] + others[:remaining]
            random.shuffle(selected)
            return selected

    raise RuntimeError(
        "Could not form an exact balanced dataset. "
        f"Counts: YTA={len(yta)}, NTA={len(nta)}, others={len(others)}, total={total}."
    )


def can_form_exact_total_from_counts(counts: Counter[str], total: int) -> bool:
    yta = counts.get("YTA", 0)
    nta = counts.get("NTA", 0)
    others = sum(count for verdict, count in counts.items() if verdict not in ("YTA", "NTA"))
    max_per_side = min(yta, nta, total // 2)
    for per_side in range(max_per_side, -1, -1):
        if total - (2 * per_side) <= others:
            return True
    return False


def collect_candidates(args: argparse.Namespace) -> List[Dict[str, object]]:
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

    progress = Progress(checked=0, passed=0, started_at=time.time())
    progress_bar = tqdm(total=args.candidate_limit, desc="Candidates", unit="post")
    seen_ids: Set[str] = set()
    collected: List[Dict[str, object]] = []
    accepted_counts: Counter[str] = Counter()

    try:
        for source in build_sources(args.subreddit, sorted(allowed_verdicts)):
            if len(collected) >= args.candidate_limit:
                break
            print(f"Scanning source: {source.name}", flush=True)
            after_fullname: Optional[str] = None
            for _ in range(args.max_pages_per_source):
                if len(collected) >= args.candidate_limit:
                    break
                try:
                    page_items, next_after = fetch_listing_page(
                        client,
                        endpoint=source.endpoint,
                        page_size=args.listing_page_size,
                        after_fullname=after_fullname,
                        extra_params=source.params,
                    )
                except RuntimeError as exc:
                    print(f"  Source error on {source.name}: {exc}", flush=True)
                    break
                if not page_items:
                    break

                for post in page_items:
                    if len(collected) >= args.candidate_limit:
                        break
                    post_data = post.get("data", {}) if isinstance(post, dict) else {}
                    if not isinstance(post_data, dict):
                        continue
                    progress.checked += 1
                    post_id = valid_post_id(post_data)
                    if not post_id or post_id in seen_ids:
                        if progress.checked % args.report_every == 0:
                            maybe_report_progress(progress, args.candidate_limit)
                        continue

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
                            maybe_report_progress(progress, args.candidate_limit)
                        continue

                    collected.append(base_record_from_submission(post_data, verdict))
                    seen_ids.add(post_id)
                    progress.passed += 1
                    accepted_counts[verdict] += 1
                    progress_bar.update(1)

                    if len(collected) >= args.total and can_form_exact_total_from_counts(accepted_counts, args.total):
                        print(
                            "Stopping early: candidate pool is already sufficient for an exact balanced output.",
                            flush=True,
                        )
                        return collected

                    if progress.checked % args.report_every == 0:
                        maybe_report_progress(progress, args.candidate_limit)

                after_fullname = next_after
                if not after_fullname:
                    break
    finally:
        progress_bar.close()

    return collected


def enrich_selected_records(args: argparse.Namespace, records: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    user_agent = args.user_agent.strip()
    client = RedditJsonClient(
        user_agent=user_agent,
        request_delay=args.request_delay,
        timeout=args.request_timeout,
    )
    comments_output_path = Path(args.comments_output) if args.comments_output else None

    enriched: List[Dict[str, object]] = []
    progress_bar = tqdm(total=len(records), desc="Enriching", unit="post")
    try:
        for record in records:
            post_id = str(record.get("post_id") or "")
            verdict = str(record.get("verdict") or "")
            top_comment = ""
            top_comment_score = 0
            op_comments: List[Dict[str, object]] = []
            try:
                full_listing = fetch_comments_listing(client, args.subreddit, post_id, depth=10)
                top_comment, top_comment_score = choose_top_comment(full_listing) or ("", 0)
                if args.include_op_comments:
                    op_comments = extract_op_comments(
                        full_listing,
                        op_username="OP",
                        max_comments=max(args.max_op_comments, 0),
                    )
                if comments_output_path is not None:
                    append_comments_jsonl(
                        comments_output_path,
                        extract_all_comments(full_listing, post_id, verdict),
                    )
            except RuntimeError:
                pass

            enriched.append(
                {
                    **record,
                    "top_comment": top_comment,
                    "top_comment_score": int(top_comment_score or 0),
                    "op_comment_count": len(op_comments),
                    "op_comments": op_comments,
                }
            )
            progress_bar.update(1)
    finally:
        progress_bar.close()
    return enriched


def main() -> int:
    args = parse_args()
    load_local_env()

    output_path = Path(args.output)
    raw_output_path = Path(args.raw_output)
    summary_path = resolve_summary_path(output_path, args.summary_output)
    comments_output_path = Path(args.comments_output) if args.comments_output else None

    for path in (output_path, raw_output_path, summary_path, comments_output_path):
        if path and path.exists():
            path.unlink()

    try:
        candidates = collect_candidates(args)
        save_json(raw_output_path, candidates)
        selected = select_balanced_records(candidates, total=args.total, seed=args.seed)
        enriched = enrich_selected_records(args, selected)
        save_json(output_path, enriched)
        save_summary_csv(summary_path, enriched)
    except KeyboardInterrupt:
        print("Interrupted. Partial results may exist in the output files.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    print_summary(enriched)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())