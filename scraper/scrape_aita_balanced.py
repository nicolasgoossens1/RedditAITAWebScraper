from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

from tqdm import tqdm

from scrape_aita import (
    Progress,
    RedditJsonClient,
    append_comments_jsonl,
    choose_top_comment,
    existing_post_ids,
    extract_all_comments,
    extract_op_comments,
    fetch_comments_listing,
    load_existing_records,
    load_local_env,
    maybe_report_progress,
    parse_after_timestamp,
    resolve_summary_path,
    save_json,
    save_summary_csv,
    should_include_submission,
    submission_to_record,
    valid_post_id,
)


TARGET_VERDICTS = ("YTA", "NTA")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Scrape a balanced AITA dataset with exact YTA/NTA quotas."
    )
    parser.add_argument("--target-yta", type=int, default=500, help="Number of YTA posts to collect.")
    parser.add_argument("--target-nta", type=int, default=500, help="Number of NTA posts to collect.")
    parser.add_argument(
        "--output",
        default="./data/aita_posts_balanced_500_500.json",
        help="Path to the JSON output file.",
    )
    parser.add_argument(
        "--summary-output",
        default=None,
        help="Path to the summary CSV file. Defaults to <output stem>_summary.csv.",
    )
    parser.add_argument(
        "--comments-output",
        default=None,
        help="Optional JSONL path for all comments from accepted posts.",
    )
    parser.add_argument("--subreddit", default="AmItheAsshole", help="Subreddit to scrape.")
    parser.add_argument("--after", default="2013-01-01", help="Only include posts created on or after this date.")
    parser.add_argument("--min-words", type=int, default=80, help="Minimum post body word count.")
    parser.add_argument("--min-score", type=int, default=10, help="Minimum post score.")
    parser.add_argument("--min-comments", type=int, default=10, help="Minimum number of comments.")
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
        default=200,
        help="Max pages to traverse per source per verdict.",
    )
    parser.add_argument(
        "--include-op-comments",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Include OP-authored comments in each post record.",
    )
    parser.add_argument("--max-op-comments", type=int, default=50, help="Maximum OP-authored comments to store.")
    parser.add_argument(
        "--skip-comment-fetch",
        action="store_true",
        help="Skip fetching comments and leave comment-derived fields empty.",
    )
    parser.add_argument("--report-every", type=int, default=100, help="Print progress every N checked posts.")
    return parser.parse_args()


def build_search_sources(subreddit: str, verdict: str) -> List[Tuple[str, str, Dict[str, object]]]:
    flair_name = "Asshole" if verdict == "YTA" else "Not the A-hole"
    query = f'flair_name:"{flair_name}"'
    endpoint = f"/r/{subreddit}/search.json"
    return [
        (f"search-{verdict.lower()}-new", endpoint, {"q": query, "restrict_sr": 1, "sort": "new", "t": "all"}),
        (f"search-{verdict.lower()}-top", endpoint, {"q": query, "restrict_sr": 1, "sort": "top", "t": "all"}),
        (
            f"search-{verdict.lower()}-comments",
            endpoint,
            {"q": query, "restrict_sr": 1, "sort": "comments", "t": "all"},
        ),
    ]


def fetch_page(
    client: RedditJsonClient,
    endpoint: str,
    page_size: int,
    after_fullname: Optional[str],
    extra_params: Dict[str, object],
) -> Tuple[List[Dict[str, object]], Optional[str]]:
    safe_size = max(1, min(page_size, 100))
    params: Dict[str, object] = {"limit": safe_size, "raw_json": 1}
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


def current_counts(records: Sequence[Dict[str, object]]) -> Dict[str, int]:
    counts = {"YTA": 0, "NTA": 0}
    for record in records:
        verdict = str(record.get("verdict") or "").strip().upper()
        if verdict in counts:
            counts[verdict] += 1
    return counts


def trim_to_targets(records: Sequence[Dict[str, object]], target_yta: int, target_nta: int) -> List[Dict[str, object]]:
    yta: List[Dict[str, object]] = []
    nta: List[Dict[str, object]] = []
    for record in records:
        verdict = str(record.get("verdict") or "").strip().upper()
        if verdict == "YTA" and len(yta) < target_yta:
            yta.append(record)
        elif verdict == "NTA" and len(nta) < target_nta:
            nta.append(record)
    return yta + nta


def collect_posts(args: argparse.Namespace) -> List[Dict[str, object]]:
    output_path = Path(args.output)
    summary_path = resolve_summary_path(output_path, args.summary_output)
    comments_output_path = Path(args.comments_output) if args.comments_output else None

    existing = load_existing_records(output_path)
    records = [
        r for r in existing if str(r.get("verdict") or "").strip().upper() in TARGET_VERDICTS
    ]
    seen_ids: Set[str] = existing_post_ids(records)

    target_counts = {"YTA": max(args.target_yta, 0), "NTA": max(args.target_nta, 0)}
    total_target = target_counts["YTA"] + target_counts["NTA"]
    counts = current_counts(records)

    after_timestamp = parse_after_timestamp(args.after)
    user_agent = args.user_agent.strip()
    if not user_agent:
        raise RuntimeError("User-Agent cannot be empty.")
    client = RedditJsonClient(
        user_agent=user_agent,
        request_delay=args.request_delay,
        timeout=args.request_timeout,
    )

    print(f"Loaded {len(records)} existing YTA/NTA posts from {output_path}")
    print(f"Current counts: YTA={counts['YTA']}, NTA={counts['NTA']}")

    progress = Progress(checked=0, passed=len(records), started_at=time.time())
    progress_bar = tqdm(total=total_target, initial=min(len(records), total_target), desc="Collected", unit="post")

    try:
        for verdict in TARGET_VERDICTS:
            if counts[verdict] >= target_counts[verdict]:
                continue

            print(f"Filling {verdict}: need {target_counts[verdict] - counts[verdict]} more", flush=True)
            sources = build_search_sources(args.subreddit, verdict)
            for source_name, endpoint, extra_params in sources:
                if counts[verdict] >= target_counts[verdict]:
                    break
                print(f"  Scanning source: {source_name}", flush=True)
                after_fullname: Optional[str] = None

                for _ in range(args.max_pages_per_source):
                    if counts[verdict] >= target_counts[verdict]:
                        break
                    page_items, next_after = fetch_page(
                        client=client,
                        endpoint=endpoint,
                        page_size=args.listing_page_size,
                        after_fullname=after_fullname,
                        extra_params=extra_params,
                    )
                    if not page_items:
                        break

                    for post in page_items:
                        if counts[verdict] >= target_counts[verdict]:
                            break
                        post_data = post.get("data", {}) if isinstance(post, dict) else {}
                        if not isinstance(post_data, dict):
                            continue

                        progress.checked += 1
                        post_id = valid_post_id(post_data)
                        if not post_id or post_id in seen_ids:
                            if progress.checked % args.report_every == 0:
                                maybe_report_progress(progress, total_target)
                            continue

                        include, actual_verdict, _ = should_include_submission(
                            post_data,
                            after_timestamp=after_timestamp,
                            min_words=args.min_words,
                            min_score=args.min_score,
                            min_comments=args.min_comments,
                            allowed_verdicts={"YTA", "NTA"},
                        )
                        if not include or actual_verdict != verdict:
                            if progress.checked % args.report_every == 0:
                                maybe_report_progress(progress, total_target)
                            continue

                        full_listing: List[Dict[str, object]] = []
                        top_comment = ""
                        top_comment_score = 0
                        op_comments: List[Dict[str, object]] = []

                        if not args.skip_comment_fetch:
                            try:
                                full_listing = fetch_comments_listing(client, args.subreddit, post_id, depth=10)
                            except RuntimeError:
                                if progress.checked % args.report_every == 0:
                                    maybe_report_progress(progress, total_target)
                                continue

                            top_comment, top_comment_score = choose_top_comment(full_listing)
                            if not top_comment or top_comment_score is None:
                                if progress.checked % args.report_every == 0:
                                    maybe_report_progress(progress, total_target)
                                continue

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
                        records.append(record)
                        seen_ids.add(post_id)
                        counts[verdict] += 1
                        progress.passed += 1
                        progress_bar.update(1)

                        save_json(output_path, records)
                        if comments_output_path is not None and not args.skip_comment_fetch:
                            append_comments_jsonl(
                                comments_output_path,
                                extract_all_comments(full_listing, post_id, verdict),
                            )

                        if progress.checked % args.report_every == 0:
                            maybe_report_progress(progress, total_target)

                    after_fullname = next_after
                    if not after_fullname:
                        break

            if counts[verdict] < target_counts[verdict]:
                print(
                    f"Warning: could not fully satisfy {verdict} target. "
                    f"Have {counts[verdict]} / {target_counts[verdict]}",
                    flush=True,
                )

        trimmed = trim_to_targets(records, target_counts["YTA"], target_counts["NTA"])
    finally:
        progress_bar.close()

    save_json(output_path, trimmed)
    save_summary_csv(summary_path, trimmed)
    return trimmed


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

    yta = sum(1 for r in records if str(r.get("verdict") or "").upper() == "YTA")
    nta = sum(1 for r in records if str(r.get("verdict") or "").upper() == "NTA")
    print(f"Final counts: YTA={yta}, NTA={nta}, total={len(records)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
