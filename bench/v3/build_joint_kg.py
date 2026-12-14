"""
Build a small REAL scholarly KG for the joint HDQA-DCM benchmark from the public OpenAlex API (no credentials).

12 research areas x (25 papers 2016-2021 + 25 papers 2022-2025). Paper entity label = "<title> (<year>)" so the year is part
of every triple that mentions the paper (the recency preference is then checkable from the retrieved context alone).
Triples: (paper, has research area, area), (paper, written by, author) for the first three authors.
Ground truth for scoring = the area each paper was retrieved under and its publication year; no LLM is involved.

    python3 bench/v3/build_joint_kg.py --out results/v3/joint_kg.json
"""
import argparse, json, re, time
from pathlib import Path
import requests

AREAS = {
    "graph neural networks for drug discovery": "graph neural network drug discovery molecules",
    "protein structure prediction and folding": "protein structure prediction folding deep learning",
    "retrieval-augmented generation for question answering": "retrieval-augmented generation question answering",
    "reinforcement learning for robotics": "reinforcement learning robot manipulation",
    "federated learning with differential privacy": "federated learning differential privacy",
    "diffusion models for image generation": "diffusion models image generation",
    "contrastive learning for sentence embeddings": "contrastive learning sentence embeddings",
    "quantum error correction": "quantum error correction codes",
    "machine learning for climate model downscaling": "machine learning climate downscaling",
    "explainable AI for medical imaging": "explainable artificial intelligence medical imaging",
    "large language model alignment and safety": "large language model alignment safety",
    "perception for autonomous driving": "autonomous driving perception lidar camera",
}
UA = {"User-Agent": "research-benchmark-builder/1.0"}


def fetch(query, y0, y1, n):
    out, page = [], 1
    while len(out) < n and page <= 4:
        r = requests.get("https://api.openalex.org/works", params={
            "search": query, "filter": f"from_publication_date:{y0}-01-01,to_publication_date:{y1}-12-31,type:article",
            "per-page": 50, "page": page, "select": "id,title,publication_year,authorships"}, headers=UA, timeout=60)
        r.raise_for_status()
        for w in r.json().get("results", []):
            t = (w.get("title") or "").strip()
            if 20 <= len(t) <= 140 and not re.search(r"[^\x00-\x7F]", t):
                out.append({"id": w["id"], "title": t, "year": w["publication_year"],
                            "authors": [a["author"]["display_name"] for a in w.get("authorships", [])[:3] if a.get("author", {}).get("display_name")]})
        page += 1
        time.sleep(0.3)
    return out[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/v3/joint_kg.json")
    ap.add_argument("--per", type=int, default=25)
    a = ap.parse_args()
    papers, seen = [], set()
    for area, q in AREAS.items():
        for (y0, y1) in ((2016, 2021), (2022, 2025)):
            for w in fetch(q, y0, y1, a.per * 2):
                label = f"{w['title']} ({w['year']})"
                if w["id"] in seen or label in {p["label"] for p in papers}:
                    continue
                if sum(1 for p in papers if p["area"] == area and p["year"] == w["year"] // 1 and (w["year"] >= 2022) == (p["year"] >= 2022)) >= a.per:
                    continue
                seen.add(w["id"])
                papers.append({"label": label, "title": w["title"], "year": w["year"], "area": area, "authors": w["authors"]})
        print(area, sum(1 for p in papers if p["area"] == area), flush=True)
    triples = []
    for p in papers:
        triples.append([p["label"], "has_research_area", p["area"]])
        for au in p["authors"]:
            triples.append([p["label"], "written_by", au])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"source": "OpenAlex API (public)", "areas": list(AREAS), "papers": papers, "triples": triples}, indent=1))
    print(f"{len(papers)} papers, {len(triples)} triples -> {a.out}")


if __name__ == "__main__":
    main()
