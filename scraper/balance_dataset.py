"""
balance_dataset.py

Read a scraped AITA JSON file and produce a balanced output of exactly
--total posts where YTA and NTA counts are equal. Any remaining slots
are filled with other verdict types (ESH, NAH, INFO) in proportion.

Usage:
    python scraper/balance_dataset.py \
        --input  ./data/aita_posts_raw.json \
        --output ./data/aita_posts_balanced_1000.json \
        --total  1000

The script prints a verdict breakdown of the output file when done.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Balance an AITA posts JSON so YTA == NTA, filling the rest with other verdicts."
    )
    parser.add_argument("--input", required=True, help="Path to scraped JSON posts file.")
    parser.add_argument("--output", required=True, help="Path to write the balanced output JSON.")
    parser.add_argument("--total", type=int, default=1000, help="Total posts in the output (default 1000).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
    parser.add_argument(
        "--allow-short-output",
        action="store_true",
        help="Allow writing fewer than --total posts when the input pool is insufficient.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)

    input_path = Path(args.input)
    output_path = Path(args.output)

    with input_path.open("r", encoding="utf-8") as f:
        all_posts: List[Dict] = json.load(f)

    # Bucket posts by verdict
    buckets: Dict[str, List[Dict]] = defaultdict(list)
    for post in all_posts:
        v = (post.get("verdict") or "").strip().upper()
        if v:
            buckets[v].append(post)

    # Shuffle each bucket for random selection
    for posts in buckets.values():
        random.shuffle(posts)

    yta = buckets.get("YTA", [])
    nta = buckets.get("NTA", [])
    others = [p for v, posts in buckets.items() if v not in ("YTA", "NTA") for p in posts]
    random.shuffle(others)

    # Determine how many YTA/NTA each side gets (must be equal, max half of total)
    max_per_side = args.total // 2
    per_side = min(len(yta), len(nta), max_per_side)

    if per_side == 0:
        raise SystemExit(
            f"ERROR: Not enough YTA ({len(yta)}) or NTA ({len(nta)}) posts to build a balanced set. "
            "Scrape more posts first."
        )

    selected = yta[:per_side] + nta[:per_side]
    remaining_slots = args.total - len(selected)

    if remaining_slots > 0:
        fill = others[:remaining_slots]
        selected += fill
        if len(fill) < remaining_slots and not args.allow_short_output:
            raise SystemExit(
                "ERROR: Input pool cannot produce the requested exact total. "
                f"Needed {args.total} posts, but only {len(selected)} can be formed "
                f"with YTA={len(yta)}, NTA={len(nta)}, others={len(others)}."
            )
        if len(fill) < remaining_slots and args.allow_short_output:
            print(
                f"WARNING: Only {len(fill)} other-verdict posts available; "
                f"output will have {len(selected)} posts instead of {args.total}."
            )

    # Shuffle final list so YTA/NTA aren't grouped
    random.shuffle(selected)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(selected, f, ensure_ascii=False, indent=2)

    # Print summary
    from collections import Counter
    dist = Counter((p.get("verdict") or "").strip().upper() for p in selected)
    print(f"Wrote {len(selected)} posts to {output_path}")
    print("Verdict distribution:")
    for verdict, count in sorted(dist.items(), key=lambda kv: -kv[1]):
        pct = count / len(selected) * 100
        print(f"  {verdict}: {count} ({pct:.1f}%)")


if __name__ == "__main__":
    main()
