from __future__ import annotations

from typing import Optional


TOPIC_KEYWORDS = {
    "work": {
        "boss",
        "coworker",
        "job",
        "manager",
        "office",
        "employee",
        "fired",
        "workplace",
        "salary",
        "promotion",
    },
    "economy": {
        "money",
        "rent",
        "loan",
        "debt",
        "pay",
        "bill",
        "cost",
        "expense",
        "financial",
        "afford",
    },
    "politics": {
        "political",
        "vote",
        "election",
        "government",
        "policy",
        "law",
        "rights",
        "protest",
    },
    "social": {
        "friend",
        "party",
        "event",
        "invite",
        "social",
        "group",
        "gathering",
        "neighbor",
        "stranger",
    },
}


def categorize_post(title: str, body: str) -> Optional[str]:
    text = f"{title}\n{body}".lower()
    scores = {
        topic: sum(keyword in text for keyword in keywords)
        for topic, keywords in TOPIC_KEYWORDS.items()
    }
    best_topic = max(scores, key=scores.get)
    if scores[best_topic] == 0:
        return None
    return best_topic