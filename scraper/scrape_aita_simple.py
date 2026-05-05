from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

from tqdm import tqdm

from scrape_aita import (
    ALLOWED_VERDICTS,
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
    print_summary,
    resolve_summary_path,
    save_json,
    save_summary_csv,
    should_include_submission,
    submission_to_record,
    valid_post_id,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Simple AITA scraper that collects 1000 posts from a few Reddit feeds and stops."
    )
    parser.add_argument("--limit", type=int, default=1000, help="Number of posts to collect.")
    parser.add_argument(
        "--output",
        default="./data/aita_posts_simple_1000.json",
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
    parser.add_argument("--min-words", type=int, default=80, help="Minimum post body word count.")
    parser.add_argument("--min-score", type=int, default=10, help="Minimum post score.")
    parser.add_argument("--min-comments", type=int, default=10, help="Minimum number of comments.")
    parser.add_argument("--after", default="2023-01-01", help="Only include posts created on or after this date.")
    parser.add_argument(
        "--verdicts",
        nargs="+",
        default=sorted(ALLOWED_VERDICTS),
        help="Verdicts to include.",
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
    parser.add_argument("--max-pages-per-source", type=int, default=20, help="Max pages to traverse per source.")
    parser.add_argument(
        "--newest-only",
        action="store_true",
        help="Use only the /new listing and scan backward in time.",
    )
    parser.add_argument(
        "--candidate-limit",
        type=int,
        default=None,
        help="Number of candidate posts to gather before selecting final output.",
    )
    parser.add_argument("--target-nta-min", type=int, default=None, help="Minimum NTA count target.")
    parser.add_argument("--target-nta-max", type=int, default=None, help="Maximum NTA count target.")
    parser.add_argument("--target-yta-min", type=int, default=None, help="Minimum YTA count target.")
    parser.add_argument("--target-yta-max", type=int, default=None, help="Maximum YTA count target.")
    parser.add_argument("--seed", type=int, default=None, help="Optional random seed for reproducible sampling.")
    parser.add_argument(
        "--include-op-comments",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Include OP-authored comments in each post record.",
    )
    parser.add_argument(
        "--skip-comment-fetch",
        action="store_true",
        help="Skip fetching comments entirely and leave comment-derived fields empty.",
    )
    parser.add_argument("--max-op-comments", type=int, default=50, help="Maximum OP-authored comments to store.")
    parser.add_argument("--report-every", type=int, default=100, help="Print progress every N checked posts.")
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


def source_list(subreddit: str) -> List[Tuple[str, str, Dict[str, object]]]:
    return [
        ("new", f"/r/{subreddit}/new.json", {}),
        ("top-year", f"/r/{subreddit}/top.json", {"t": "year"}),
        ("top-all", f"/r/{subreddit}/top.json", {"t": "all"}),
        ("controversial-year", f"/r/{subreddit}/controversial.json", {"t": "year"}),
        ("top-month", f"/r/{subreddit}/top.json", {"t": "month"}),
        ("hot", f"/r/{subreddit}/hot.json", {}),
        ("rising", f"/r/{subreddit}/rising.json", {}),
    ]


def should_use_target_mix(args: argparse.Namespace) -> bool:
    values = (args.target_nta_min, args.target_nta_max, args.target_yta_min, args.target_yta_max)
    if all(value is None for value in values):
        return False
    if any(value is None for value in values):
        raise RuntimeError(
            "When using target mix, provide all four flags: "
            "--target-nta-min --target-nta-max --target-yta-min --target-yta-max."
        )
    if args.target_nta_min < 0 or args.target_yta_min < 0:
        raise RuntimeError("Target minimum values cannot be negative.")
    if args.target_nta_max < args.target_nta_min or args.target_yta_max < args.target_yta_min:
        raise RuntimeError("Target max values must be >= min values.")
    return True


def choose_targets(limit: int, args: argparse.Namespace, rng: random.Random) -> Tuple[int, int, int]:
    nta_min = max(0, int(args.target_nta_min))
    nta_max = max(nta_min, int(args.target_nta_max))
    yta_min = max(0, int(args.target_yta_min))
    yta_max = max(yta_min, int(args.target_yta_max))

    nta_hi = min(nta_max, limit)
    nta_lo = min(nta_min, nta_hi)
    nta_target = rng.randint(nta_lo, nta_hi)

    remaining = max(0, limit - nta_target)
    yta_hi = min(yta_max, remaining)
    yta_lo = min(yta_min, yta_hi)
    yta_target = rng.randint(yta_lo, yta_hi)

    other_target = max(0, limit - nta_target - yta_target)
    return nta_target, yta_target, other_target


def select_records_with_target_mix(
    candidates: Sequence[Dict[str, object]],
    limit: int,
    nta_target: int,
    yta_target: int,
    rng: random.Random,
) -> List[Dict[str, object]]:
    buckets: Dict[str, List[Dict[str, object]]] = {}
    for record in candidates:
        verdict = str(record.get("verdict") or "").upper()
        buckets.setdefault(verdict, []).append(dict(record))

    nta_pool = buckets.get("NTA", [])
    yta_pool = buckets.get("YTA", [])
    other_pool = [
        record
        for verdict, records in buckets.items()
        if verdict not in ("NTA", "YTA")
        for record in records
    ]

    rng.shuffle(nta_pool)
    rng.shuffle(yta_pool)
    rng.shuffle(other_pool)

    selected: List[Dict[str, object]] = []
    selected.extend(nta_pool[: min(nta_target, len(nta_pool))])
    selected.extend(yta_pool[: min(yta_target, len(yta_pool))])

    remaining = max(0, limit - len(selected))
    selected.extend(other_pool[: min(remaining, len(other_pool))])

    if len(selected) < limit:
        used_ids = {str(record.get("post_id") or "") for record in selected}
        leftovers = nta_pool[min(nta_target, len(nta_pool)) :] + yta_pool[min(yta_target, len(yta_pool)) :] + other_pool[min(remaining, len(other_pool)) :]
        rng.shuffle(leftovers)
        for record in leftovers:
            post_id = str(record.get("post_id") or "")
            if post_id in used_ids:
                continue
            selected.append(record)
            used_ids.add(post_id)
            if len(selected) >= limit:
                break

    rng.shuffle(selected)
    return selected[:limit]


def build_base_record(post_data: Dict[str, object], verdict: str) -> Dict[str, object]:
    return submission_to_record(
        post_data,
        verdict=verdict,
        top_comment="",
        top_comment_score=0,
        op_comments=[],
    )


def enrich_records_with_comments(
    records: Sequence[Dict[str, object]],
    client: RedditJsonClient,
    subreddit: str,
    include_op_comments: bool,
    max_op_comments: int,
    comments_output_path: Optional[Path],
) -> List[Dict[str, object]]:
    enriched: List[Dict[str, object]] = []
    progress_bar = tqdm(total=len(records), desc="Enriching", unit="post")
    try:
        for record in records:
            post_id = str(record.get("post_id") or "")
            verdict = str(record.get("verdict") or "")
            top_comment = ""
            top_comment_score = 0
            op_comments: List[Dict[str, object]] = []
            full_listing: List[Dict[str, object]] = []

            try:
                full_listing = fetch_comments_listing(client, subreddit, post_id, depth=10)
                chosen = choose_top_comment(full_listing)
                if chosen:
                    top_comment, top_comment_score = chosen
                if include_op_comments:
                    op_comments = extract_op_comments(
                        full_listing,
                        op_username="OP",
                        max_comments=max(max_op_comments, 0),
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


def collect_posts(args: argparse.Namespace) -> List[Dict[str, object]]:
    output_path = Path(args.output)
    summary_path = resolve_summary_path(output_path, args.summary_output)
    comments_output_path = Path(args.comments_output) if args.comments_output else None
    existing_records = load_existing_records(output_path)

    allowed_verdicts = {verdict.upper() for verdict in args.verdicts}
    unsupported = allowed_verdicts - ALLOWED_VERDICTS
    if unsupported:
        raise RuntimeError("Unsupported verdicts requested: " + ", ".join(sorted(unsupported)))

    after_timestamp = parse_after_timestamp(args.after)
    user_agent = args.user_agent.strip()
    if not user_agent:
        raise RuntimeError("User-Agent cannot be empty.")
    client = RedditJsonClient(
        user_agent=user_agent,
        request_delay=args.request_delay,
        timeout=args.request_timeout,
    )

    target_mix = should_use_target_mix(args)
    rng = random.Random(args.seed)

    candidate_goal = args.candidate_limit
    if candidate_goal is None:
        candidate_goal = args.limit * (4 if target_mix else 1)
    candidate_goal = max(args.limit, candidate_goal)

    nta_target = yta_target = other_target = 0
    if target_mix:
        nta_target, yta_target, other_target = choose_targets(args.limit, args, rng)
        print(
            f"Target mix selected: NTA={nta_target}, YTA={yta_target}, OTHER={other_target}",
            flush=True,
        )

    candidates: List[Dict[str, object]] = list(existing_records)
    seen_ids: Set[str] = existing_post_ids(existing_records)
    progress = Progress(checked=0, passed=len(candidates), started_at=time.time())
    progress_bar = tqdm(total=candidate_goal, initial=min(len(candidates), candidate_goal), desc="Candidates", unit="post")

    print(f"Loaded {len(existing_records)} existing posts from {output_path}")
    if len(existing_records) >= args.limit and not target_mix:
        save_summary_csv(summary_path, existing_records[: args.limit])
        return existing_records[: args.limit]

    try:
        sources = [source_list(args.subreddit)[0]] if args.newest_only else source_list(args.subreddit)
        for source_name, endpoint, extra_params in sources:
            if len(candidates) >= candidate_goal:
                break
            print(f"Scanning source: {source_name}", flush=True)
            after_fullname: Optional[str] = None
            for _ in range(args.max_pages_per_source):
                if len(candidates) >= candidate_goal:
                    break
                try:
                    page_items, next_after = fetch_listing_page(
                        client,
                        endpoint=endpoint,
                        page_size=args.listing_page_size,
                        after_fullname=after_fullname,
                        extra_params=extra_params,
                    )
                except RuntimeError as exc:
                    print(f"  Source error on {source_name}: {exc}", flush=True)
                    break
                if not page_items:
                    break

                for post in page_items:
                    if len(candidates) >= candidate_goal:
                        break
                    post_data = post.get("data", {}) if isinstance(post, dict) else {}
                    if not isinstance(post_data, dict):
                        continue
                    progress.checked += 1
                    post_id = valid_post_id(post_data)
                    if not post_id or post_id in seen_ids:
                        if progress.checked % args.report_every == 0:
                            maybe_report_progress(progress, candidate_goal)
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
                            maybe_report_progress(progress, candidate_goal)
                        continue

                    record = build_base_record(post_data, verdict)
                    candidates.append(record)
                    seen_ids.add(post_id)
                    progress.passed += 1
                    progress_bar.update(1)

                    if progress.checked % args.report_every == 0:
                        maybe_report_progress(progress, candidate_goal)

                after_fullname = next_after
                if not after_fullname:
                    break
    finally:
        progress_bar.close()

    if target_mix:
        selected = select_records_with_target_mix(
            candidates=candidates,
            limit=args.limit,
            nta_target=nta_target,
            yta_target=yta_target,
            rng=rng,
        )
    else:
        selected = list(candidates)
        rng.shuffle(selected)
        selected = selected[: args.limit]

    if args.skip_comment_fetch:
        final_records = selected
    else:
        final_records = enrich_records_with_comments(
            records=selected,
            client=client,
            subreddit=args.subreddit,
            include_op_comments=args.include_op_comments,
            max_op_comments=args.max_op_comments,
            comments_output_path=comments_output_path,
        )

    save_json(output_path, final_records)
    save_summary_csv(summary_path, final_records)
    return final_records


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