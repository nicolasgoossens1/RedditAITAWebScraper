"""
scrape_aita_nuanced.py

Scrapes a four-class AITA dataset with per-verdict quotas and score filters:
  - NTA: target_nta posts, post score 100-500
  - YTA: target_yta posts, post score 100-500
  - ESH: target_esh posts, any score (rare verdict)
  - NAH: target_nah posts, any score (rare verdict)

Also applies a "contested" filter: keeps only posts where the top two
non-stickied comments have scores within `--contest-ratio` of each other
(default 2.0), meaning the community was genuinely divided.
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

from scrape_aita import (
    ALLOWED_VERDICTS,
    Progress,
    RedditJsonClient,
    fetch_comments_listing,
    load_local_env,
    save_json,
    should_include_submission,
    submission_to_record,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Scrape a nuanced four-class AITA dataset.")
    p.add_argument("--output", default="./data/aita_posts_nuanced_100.json")
    p.add_argument("--target-nta", type=int, default=40)
    p.add_argument("--target-yta", type=int, default=30)
    p.add_argument("--target-esh", type=int, default=15)
    p.add_argument("--target-nah", type=int, default=15)
    p.add_argument("--min-score-nta-yta", type=int, default=100,
                   help="Minimum post score for NTA/YTA (contested range).")
    p.add_argument("--max-score-nta-yta", type=int, default=500,
                   help="Maximum post score for NTA/YTA (not viral).")
    p.add_argument("--min-words", type=int, default=80)
    p.add_argument("--min-comments", type=int, default=10)
    p.add_argument("--contest-ratio", type=float, default=2.5,
                   help="Max ratio of top-comment-score / second-comment-score. "
                        "Lower = stricter divide. Default 2.5 means top comment "
                        "is at most 2.5x the second comment score.")
    p.add_argument("--subreddit", default="AmItheAsshole")
    p.add_argument("--user-agent", default="aita-json-scraper/1.0 by u/CapstoneAITAUser")
    p.add_argument("--request-delay", type=float, default=1.0)
    p.add_argument("--request-timeout", type=float, default=30.0)
    p.add_argument("--listing-retries", type=int, default=3,
                   help="Retries per listing page when Reddit temporarily fails.")
    p.add_argument("--comment-retries", type=int, default=3,
                   help="Retries when fetching a post's comment listing fails.")
    p.add_argument("--max-pages-per-source", type=int, default=30)
    p.add_argument("--listing-page-size", type=int, default=100)
    p.add_argument("--report-every", type=int, default=100,
                   help="Print heartbeat every N checked candidates.")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def fetch_listing_page(
    client: RedditJsonClient,
    endpoint: str,
    page_size: int,
    after_fullname: Optional[str],
    extra_params: Optional[Dict[str, object]] = None,
) -> Tuple[List[Dict[str, object]], Optional[str]]:
    params: Dict[str, object] = {"limit": max(1, min(page_size, 100)), "raw_json": 1}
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
    posts = [c for c in children if isinstance(c, dict) and c.get("kind") == "t3"]
    next_after = data.get("after")
    return posts, next_after if isinstance(next_after, str) else None


def get_top2_comment_scores(
    client: RedditJsonClient,
    subreddit: str,
    post_id: str,
) -> Tuple[Optional[int], Optional[int]]:
    """Return (top_score, second_score) from non-stickied comments, sorted=top."""
    listing = fetch_comments_listing(client, subreddit, post_id, depth=1)
    scores: List[int] = []
    for comment in listing:
        if not isinstance(comment, dict):
            continue
        data = comment.get("data", {})
        if not isinstance(data, dict):
            continue
        if data.get("stickied"):
            continue
        body = str(data.get("body") or "").strip()
        if body in ("[removed]", "[deleted]") or not body:
            continue
        scores.append(int(data.get("score") or 0))
    scores.sort(reverse=True)
    top = scores[0] if len(scores) >= 1 else None
    second = scores[1] if len(scores) >= 2 else None
    return top, second


def is_contested(
    top_score: Optional[int],
    second_score: Optional[int],
    ratio: float,
) -> bool:
    """True when the top comment isn't overwhelming vs the second."""
    if top_score is None or second_score is None:
        return False
    if second_score <= 0:
        return False
    return (top_score / second_score) <= ratio


def verdict_search_sources(subreddit: str, verdict: str) -> List[Tuple[str, Dict[str, object]]]:
    """Return (endpoint, extra_params) pairs that target a specific verdict flair."""
    flair_map = {
        "NTA": ["Not the A-hole", "Not The A-hole", "NTA"],
        "YTA": ["Asshole", "YTA"],
        "ESH": ["Everyone Sucks", "ESH"],
        "NAH": ["No A-holes here", "NAH"],
    }
    flairs = flair_map.get(verdict, [verdict])
    sources = []
    for flair in flairs:
        q = f'flair:"{flair}"'
        for sort, t in [("top", "all"), ("top", "year"), ("new", None), ("relevance", "all")]:
            params: Dict[str, object] = {"q": q, "sort": sort, "restrict_sr": 1, "raw_json": 1}
            if t:
                params["t"] = t
            sources.append((f"/r/{subreddit}/search.json", params))
    return sources


# ---------------------------------------------------------------------------
# Per-verdict collection
# ---------------------------------------------------------------------------

def collect_verdict(
    verdict: str,
    target: int,
    client: RedditJsonClient,
    args: argparse.Namespace,
    seen_ids: Set[str],
    output_path: Optional[Path] = None,
    output_records: Optional[List[Dict[str, object]]] = None,
) -> List[Dict[str, object]]:
    """Collect up to `target` posts for a single verdict, applying all filters."""
    score_bounded = verdict in ("NTA", "YTA")
    collected: List[Dict[str, object]] = []
    sources = verdict_search_sources(args.subreddit, verdict)
    checked = 0

    for endpoint, base_params in sources:
        if len(collected) >= target:
            break
        after: Optional[str] = None
        for page in range(args.max_pages_per_source):
            if len(collected) >= target:
                break
            posts: List[Dict[str, object]] = []
            listing_exc: Optional[RuntimeError] = None
            for attempt in range(args.listing_retries):
                try:
                    posts, after = fetch_listing_page(
                        client, endpoint, args.listing_page_size, after,
                        extra_params={k: v for k, v in base_params.items() if k != "limit"},
                    )
                    listing_exc = None
                    break
                except RuntimeError as exc:
                    listing_exc = exc
                    if attempt < args.listing_retries - 1:
                        wait_s = float(min(8, 2 ** attempt))
                        print(
                            f"  [{verdict}] listing error page={page} attempt={attempt + 1}/{args.listing_retries}; "
                            f"retrying in {wait_s:.0f}s"
                        )
                        time.sleep(wait_s)

            if listing_exc is not None:
                print(f"  [{verdict}] Network error on page {page}: {listing_exc} - skipping source")
                break

            if not posts:
                break
            for raw in posts:
                if len(collected) >= target:
                    break
                sub = raw.get("data", {})
                if not isinstance(sub, dict):
                    continue
                pid = str(sub.get("id") or "")
                if not pid or pid in seen_ids:
                    continue

                # Score range filter for NTA/YTA
                post_score = int(sub.get("score") or 0)
                if score_bounded:
                    if post_score < args.min_score_nta_yta or post_score > args.max_score_nta_yta:
                        checked += 1
                        continue

                # Standard filters (word count, comment count, verdict in flair)
                ok, detected_verdict, reason = should_include_submission(
                    sub,
                    after_timestamp=0,
                    min_words=args.min_words,
                    min_score=1,
                    min_comments=args.min_comments,
                    allowed_verdicts={verdict},
                )
                if not ok:
                    checked += 1
                    if args.report_every > 0 and checked % args.report_every == 0:
                        print(f"  [{verdict}] progress: {len(collected)}/{target} accepted (checked {checked})")
                    continue

                # Fetch comments and apply contested filter
                top_score: Optional[int] = None
                second_score: Optional[int] = None
                comment_ok = False
                for attempt in range(args.comment_retries):
                    try:
                        top_score, second_score = get_top2_comment_scores(
                            client, args.subreddit, pid
                        )
                        comment_ok = True
                        break
                    except RuntimeError:
                        if attempt < args.comment_retries - 1:
                            wait_s = float(min(8, 2 ** attempt))
                            time.sleep(wait_s)
                if not comment_ok:
                    checked += 1
                    if args.report_every > 0 and checked % args.report_every == 0:
                        print(f"  [{verdict}] progress: {len(collected)}/{target} accepted (checked {checked})")
                    continue

                if not is_contested(top_score, second_score, args.contest_ratio):
                    checked += 1
                    if args.report_every > 0 and checked % args.report_every == 0:
                        print(f"  [{verdict}] progress: {len(collected)}/{target} accepted (checked {checked})")
                    continue

                # Build record (no deep comment fetch here — user can call build_comments_jsonl separately)
                record = submission_to_record(
                    sub,
                    verdict=detected_verdict,
                    top_comment="",
                    top_comment_score=top_score or 0,
                    op_comments=[],
                )
                seen_ids.add(pid)
                collected.append(record)
                if output_path is not None and output_records is not None:
                    output_records.append(record)
                    save_json(output_path, output_records)
                checked += 1
                print(
                    f"  [{verdict}] {len(collected)}/{target} accepted "
                    f"(checked {checked}) — score={post_score}, "
                    f"top/2nd={top_score}/{second_score} — {pid}"
                )

                if args.report_every > 0 and checked % args.report_every == 0:
                    print(f"  [{verdict}] progress: {len(collected)}/{target} accepted (checked {checked})")

            if after is None:
                break

    print(f"  [{verdict}] Done: {len(collected)}/{target} collected after checking {checked} posts.")
    return collected


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    load_local_env()
    args = parse_args()
    random.seed(args.seed)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    client = RedditJsonClient(
        user_agent=args.user_agent,
        request_delay=args.request_delay,
        timeout=args.request_timeout,
    )

    targets = {
        "NTA": args.target_nta,
        "YTA": args.target_yta,
        "ESH": args.target_esh,
        "NAH": args.target_nah,
    }

    seen_ids: Set[str] = set()
    all_records: List[Dict[str, object]] = []

    # Resume support: continue from an existing output file if present.
    if out_path.exists():
        try:
            with out_path.open("r", encoding="utf-8") as handle:
                loaded = json.load(handle)
            if isinstance(loaded, list):
                for rec in loaded:
                    if isinstance(rec, dict) and rec.get("post_id"):
                        all_records.append(rec)
                        seen_ids.add(str(rec.get("post_id")))
                print(f"Resuming from {len(all_records)} existing records in {out_path}")
        except Exception as exc:
            print(f"Warning: could not load existing output for resume ({exc}); starting fresh")

    for verdict, target in targets.items():
        existing_for_verdict = sum(1 for r in all_records if str(r.get("verdict") or "") == verdict)
        remaining = max(target - existing_for_verdict, 0)

        if remaining == 0:
            print(f"\n=== Collecting {target} {verdict} posts ===")
            print(f"  [{verdict}] already satisfied from existing output: {existing_for_verdict}/{target}")
            continue

        print(f"\n=== Collecting {target} {verdict} posts ===")
        print(f"  [{verdict}] need {remaining} more (existing {existing_for_verdict}/{target})")
        collect_verdict(
            verdict,
            remaining,
            client,
            args,
            seen_ids,
            output_path=out_path,
            output_records=all_records,
        )
        # Save incrementally after each verdict so crashes don't lose everything
        save_json(out_path, all_records)
        print(f"  Saved {len(all_records)} total posts so far → {out_path}")

    random.shuffle(all_records)
    save_json(out_path, all_records)

    # Summary
    from collections import Counter
    counts = Counter(r["verdict"] for r in all_records)
    print(f"\nDone. Total: {len(all_records)} posts → {out_path}")
    for v, n in sorted(counts.items()):
        print(f"  {v}: {n}")


if __name__ == "__main__":
    main()
