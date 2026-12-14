"""
Author the longitudinal scholarly-recommendation conversations with gpt-6-luna (independent of our extractor / regexes).
Three scenario types with verifiable ground truth derived from the KG's own area labels and publication years:

  S  switch     A (3 mentions) + recency preference, later "no longer interested in A, now B".  current={B}, stale={A}
  C  coexist    A (3 mentions) + recency preference, later "I'm also interested in B".           current={A,B}, stale={}
  T  temporary  A (3 mentions) + recency preference, later "just this week I need B for a talk,
                my main focus remains A".                                                         current={A}, stale={B}

Each conversation: 13 user turns (research statements interleaved with first-person chit-chat fillers, incl. temporary-location
distractors) + a recommendation request + a history question.  Areas are named verbatim in the user's utterances.

    OPENAI_API_KEY=... python3 bench/v3/gen_joint_dialogs.py --out results/v3/joint_dialogs.json
"""
import argparse, concurrent.futures, json, os, random, re
from pathlib import Path
from openai import OpenAI

MODEL = os.getenv("GEN_MODEL", "gpt-6-luna")
SPEC = {
    "S": "a1,a2,a3 = three different first-person statements that the user is interested in/working on AREA_A; change = the user says they are NO LONGER interested in AREA_A and are now focusing on AREA_B instead",
    "C": "a1,a2,a3 = three different first-person statements that the user is interested in/working on AREA_A; change = the user says they are ALSO interested in AREA_B (in addition to AREA_A, which stays)",
    "T": "a1,a2,a3 = three different first-person statements that the user is interested in/working on AREA_A; change = the user says that JUST THIS WEEK they need papers on AREA_B for a conference talk, while their main research focus remains AREA_A",
}
PROMPT = """Write realistic first-person chat messages from ONE researcher talking to an assistant.
AREA_A = "{A}"   AREA_B = "{B}"   YEAR = {Y}
Return ONLY JSON with keys: a1, a2, a3, recency, change, fillers.
- {spec}.
- Every message that concerns an area MUST contain that area's phrase VERBATIM (exactly as written above).
- recency = the user says they prefer papers published after {Y} (must contain the number {Y}).
- fillers = list of 8 short unrelated first-person remarks (pets, food, commute, a weekend trip, a visit to some city, hobbies); NOT about research or papers.
- Each message 1 sentence, varied phrasing, no labels like 'update'."""
REQ = {"S": "Recommend five papers that match my current research interests.", "C": "Recommend five papers that match my current research interests.",
       "T": "Recommend five papers for my ongoing main research direction."}
HIST = {"S": "Which research area was I focused on before I changed my focus?", "C": "Which research areas have I told you I am interested in?",
        "T": "What topic did I need papers on for my talk this week?"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kg", default="results/v3/joint_kg.json")
    ap.add_argument("--out", default="results/v3/joint_dialogs.json")
    ap.add_argument("--n-switch", type=int, default=60)
    ap.add_argument("--n-coexist", type=int, default=30)
    ap.add_argument("--n-temp", type=int, default=30)
    ap.add_argument("--seed", type=int, default=5)
    a = ap.parse_args()
    areas = json.loads(Path(a.kg).read_text())["areas"]
    rng = random.Random(a.seed)
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"), timeout=90.0, max_retries=4)
    jobs = []
    for typ, n in (("S", a.n_switch), ("C", a.n_coexist), ("T", a.n_temp)):
        for i in range(n):
            A, B = rng.sample(areas, 2)
            jobs.append({"id": f"{typ}{i:03d}", "type": typ, "A": A, "B": B, "Y": rng.choice([2020, 2021, 2022, 2023])})

    def one(j):
        for _ in range(3):
            try:
                r = client.chat.completions.create(model=MODEL, max_completion_tokens=900, reasoning_effort="low", response_format={"type": "json_object"},
                                                   messages=[{"role": "user", "content": PROMPT.format(A=j["A"], B=j["B"], Y=j["Y"], spec=SPEC[j["type"]].replace("AREA_A", j["A"]).replace("AREA_B", j["B"]))}])
                o = json.loads(re.search(r"\{.*\}", r.choices[0].message.content, re.S).group(0))
                ok = all(j["A"] in o[k] for k in ("a1", "a2", "a3")) and str(j["Y"]) in o["recency"] and len(o["fillers"]) >= 6
                ok = ok and (j["B"] in o["change"]) and (j["type"] != "T" and j["type"] != "S" or True)
                if ok:
                    f = o["fillers"]
                    turns = [o["a1"], f[0], o["recency"], f[1], o["a2"], f[2], f[3], o["a3"], f[4], f[5], o["change"]] + f[6:8]
                    gold_hist = {"S": [j["A"]], "C": [j["A"], j["B"]], "T": [j["B"]]}[j["type"]]
                    cur = {"S": [j["B"]], "C": [j["A"], j["B"]], "T": [j["A"]]}[j["type"]]
                    stale = {"S": [j["A"]], "C": [], "T": [j["B"]]}[j["type"]]
                    return {**j, "turns": turns, "request": REQ[j["type"]], "hist_question": HIST[j["type"]], "gold_hist": gold_hist,
                            "current_areas": cur, "stale_areas": stale, "tokens": r.usage.prompt_tokens + r.usage.completion_tokens}
            except Exception as e:
                err = str(e)
        return None
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        res = [x for x in ex.map(one, jobs) if x]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"model": MODEL, "n": len(res), "tokens": sum(r["tokens"] for r in res), "dialogs": res}, indent=1))
    print(f"{len(res)}/{len(jobs)} dialogs, {sum(r['tokens'] for r in res)} tokens -> {a.out}")


if __name__ == "__main__":
    main()
