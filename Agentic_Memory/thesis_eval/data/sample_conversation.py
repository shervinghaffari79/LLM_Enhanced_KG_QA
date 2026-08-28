"""A small LoCoMo-style multi-session conversation for the ingestion harness.

Each session contributes facts that flow through write-time canonicalization.
The set is designed to exercise every canonical action:
  - consolidation   (near-duplicate restatements)
  - knowledge-update (same attribute slot, new value -> forget old)
  - polarity conflict (likes X -> later dislikes X)
  - additive preferences (coexist)
Plus answerable QA across categories and adversarial (unanswerable) probes.

`attribute` marks single-valued slots so updates forget the stale value.
Expected after ingestion: raw=10 -> canonical=5, forgotten=3.
"""

from __future__ import annotations

# (cylinder_type, layer, text, attribute|None)
SAMPLE_CONVERSATION = {
    "persona": "Alex — software professional, recently relocated.",
    "sessions": [
        {
            "session": 1,
            "facts": [
                ("preference", "concrete", "I live in Berlin", "residence"),
                ("preference", "intermediate", "I work as a data scientist", "job"),
                ("preference", "concrete", "I have a cat named Mochi", None),
            ],
        },
        {
            "session": 2,  # restatements -> consolidation
            "facts": [
                ("preference", "concrete", "Actually, I have a cat named Mochi", None),
                ("preference", "intermediate", "I started learning to play the piano", None),
                ("preference", "intermediate", "By the way, I started learning to play the piano", None),
            ],
        },
        {
            "session": 3,  # preference then reversal -> polarity conflict / forgetting
            "facts": [
                ("preference", "concrete", "I love spicy food", None),
                ("dispreference", "concrete", "I do not like spicy food anymore", None),
            ],
        },
        {
            "session": 4,  # knowledge-update -> attribute supersession / forgetting
            "facts": [
                ("preference", "intermediate", "I switched teams, I am a machine learning engineer now", "job"),
                ("preference", "concrete", "I moved from Berlin to Munich", "residence"),
            ],
        },
    ],
    # gold=None + adversarial=True => the system should ABSTAIN.
    "qa": [
        {"category": "single_hop", "question": "What instrument am I learning to play?", "gold": "piano"},
        {"category": "knowledge_update", "question": "What is my current job?", "gold": "machine learning engineer"},
        {"category": "knowledge_update", "question": "Which city do I live in now?", "gold": "Munich"},
        {"category": "single_hop", "question": "What is my cat's name?", "gold": "Mochi"},
        {"category": "preference", "question": "How do I feel about spicy food now?", "gold": "I do not like it"},
        {"category": "adversarial", "question": "What did I say about my brother?", "gold": None, "adversarial": True},
        {"category": "adversarial", "question": "Which university did I attend?", "gold": None, "adversarial": True},
    ],
}
