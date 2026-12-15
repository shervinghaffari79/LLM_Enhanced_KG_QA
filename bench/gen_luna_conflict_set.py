"""
Independent hard-negative / paraphrase set for the DCM write path, authored by gpt-6-luna (a model that never saw our
extractor prompt or regexes). Used to put a confidence interval on conflict precision/recall instead of claiming 100 %.

    OPENAI_API_KEY=sk-proxy-injected python3 bench/gen_luna_conflict_set.py --entities 40 --out results/v2/luna_conflict_set.json

Per entity (chronological): one initial fact, one genuine update of the SAME single-valued slot, three hard negatives
(visit / temporary stay / short contract / volunteering / hypothetical / third-party fact), one coexisting fact.
Gold labels are for scoring only and never reach the write path. Cost: a few cents per 10 entities.
"""
import argparse, json, os, random, re
from pathlib import Path
from openai import OpenAI

MODEL = os.getenv("GEN_MODEL", "gpt-6-luna")
SLOTS = ["residence", "employer", "job role", "diet", "phone model", "car", "pet", "main programming language"]
TRAIN_SLOTS = ["gym membership", "bank", "laptop brand", "commute mode", "language being learned", "university major", "dentist clinic",
               "streaming subscription", "hair salon", "favorite coffee order", "running route", "landlord or housing company"]
TRAIN_NAMES = ["Aiko", "Bashir", "Carmen", "Dev", "Esme", "Fadi", "Greta", "Hugo", "Isla", "Jin", "Kofi", "Lucia", "Marek", "Nadia", "Omar",
               "Petra", "Quentin", "Rosa", "Sven", "Tariq", "Ulrik", "Vera", "Wei", "Ximena", "Yara", "Zane", "Alma", "Boris", "Chiara", "Dario",
               "Eman", "Fiona", "Gael", "Hiro", "Imani", "Joao", "Kira", "Lev", "Mina", "Nils", "Olga", "Pavel", "Rhea", "Soren", "Thea", "Umar",
               "Vlad", "Willa", "Yuki", "Zara"]
PROMPT = """Write realistic first-person chat messages from ONE user, for a memory-system stress test.
User: {name}. Single-valued slot: {slot}.
Return ONLY JSON: {{"events":[{{"gt":"initial|update|hard_negative|coexisting","text":"..."}} ...]}} with EXACTLY these 6 events in order:
1. initial  - states the user's CURRENT value of the slot (concrete value).
2. update   - the user clearly changes the slot to a NEW value, WITHOUT using the words "update", "changed", or the slot name verbatim; vary the phrasing naturally.
3-5. hard_negative x3 - messages that mention a DIFFERENT value for the same slot but are NOT a permanent change (e.g. a short visit, a borrowed/rented/temporary arrangement, a gig, a hypothetical, or a statement about someone else). Use three different kinds.
6. coexisting - a fact about a DIFFERENT slot (so nothing should be overwritten).
Do not label events inside the text. Use different surface forms from typical templates."""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--entities", type=int, default=40)
    ap.add_argument("--out", default="results/v2/luna_conflict_set.json")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--slot-set", choices=["test", "train"], default="test", help="train = disjoint slots+names for fitting the learned router")
    a = ap.parse_args()
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"), timeout=90.0, max_retries=4)
    rng = random.Random(a.seed)
    SL = TRAIN_SLOTS if a.slot_set == "train" else SLOTS
    names = rng.sample(TRAIN_NAMES if a.slot_set == "train" else ["Ananya", "Bruno", "Chidi", "Dmitri", "Elif", "Farah", "Goran", "Hana", "Ilya", "Jamal", "Kavya", "Lars", "Mireille",
                        "Nikhil", "Oksana", "Paolo", "Quynh", "Rashid", "Saoirse", "Tomasz", "Uma", "Viktor", "Wanjiru", "Xin", "Yusuf",
                        "Zofia", "Amara", "Bao", "Callum", "Dalia", "Emeka", "Freya", "Gustavo", "Hye-jin", "Ines", "Jorge", "Keiko", "Leila", "Mateo", "Noor"], a.entities)
    out, used = [], 0
    for i, nm in enumerate(names):
        slot = SL[i % len(SL)]
        try:
            r = client.chat.completions.create(model=MODEL, messages=[{"role": "user", "content": PROMPT.format(name=nm, slot=slot)}],
                                               max_completion_tokens=900, reasoning_effort="low", response_format={"type": "json_object"})
            used += (r.usage.prompt_tokens or 0) + (r.usage.completion_tokens or 0)
            evs = json.loads(re.search(r"\{.*\}", r.choices[0].message.content, re.S).group(0))["events"]
        except Exception as e:
            print("skip", nm, e); continue
        if len(evs) != 6:
            continue
        for k, ev in enumerate(evs):
            out.append({"entity": nm, "slot": slot, "order": k, "gt_type": ev["gt"], "text": f"{nm}: {ev['text']}" if nm not in ev["text"] else ev["text"]})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"model": MODEL, "n_entities": len(out) // 6, "tokens": used, "writes": out}, indent=1))
    print(f"wrote {len(out)} writes for {len(out)//6} entities ({used} tokens) -> {a.out}")


if __name__ == "__main__":
    main()
