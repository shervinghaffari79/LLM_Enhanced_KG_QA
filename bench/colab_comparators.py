"""
Comprehensive comparator evaluation (V3_PREREGISTRATION amendment 17; R5-11).  Runs on the Colab VM next to the Qwen server.

Stages (`--only`):
  sgr  SubgraphRAG's released triple scores (its trained retriever) feed our Qwen reader with HDQA's strict / complementary
       prompts, at HDQA's token budget and at top-100 triples (WebQSP, CWQ held-out items 200-299).
  tog  ToG (IDEA-FinAI/ToG@7ccbb92): width 3, depth 3, LLM pruning, ToG's own prompts and parsing, Freebase SPARQL replaced by
       look-ups in the supplied subgraph, our Qwen as the LLM (WebQSP, CWQ, MetaQA 3-hop, KGQAGen).
  rog  RoG (RManLuo/reasoning-on-graphs@ccf8ec8, checkpoint rmanluo/RoG): planning prompt, beam 3, exact relation-path BFS from
       the anchors, RoG's reasoning prompt and model (MetaQA 3-hop, KGQAGen = out of distribution); plus our labelled adaptation
       that maps each generated relation to the most similar relation in the subgraph.

ToG prompts are imported at run time from the cloned repository (`--tog-repo`, file ToG/prompt_list.py); RoG's prompt strings are
reproduced from its MIT-licensed repository.  Items, graphs and anchors are built exactly as in the stored HDQA runs (Exp 9, Exp 6b,
Exp 4 predicted-anchor run), so every system sees the same subgraph and the same anchors.
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures
import importlib.util
import json
import math
import os
import random
import re
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "bench"))

import numpy as np  # noqa: E402

import colab_qwen_kgqa as K  # noqa: E402
from bench import data, metric_defs  # noqa: E402
from bench.freebase_graph import build_graph, link_entities, readable_relation  # noqa: E402

SETS_ALL = ("webqsp", "cwq", "metaqa3", "kgqagen")


# ------------------------------------------------------------------------------------------------ items
def build_items(name: str, n: int = 100, offset: int = 0) -> list[dict]:
    """Same questions, graphs and anchors as the stored HDQA runs.  offset > 0 selects items after the test items (smoke tests only)."""
    items = []
    if name in ("webqsp", "cwq"):
        for row in data.sample(name, 200 + offset + n, seed=13)[200 + offset:200 + offset + n]:
            g = build_graph(row["graph"])
            items.append({"id": row["id"], "question": row["question"], "gold": row["answer"], "triples": [list(t) for t in row["graph"]],
                          "anchors": link_entities(g, row.get("q_entity", [])), "metric": "containment_answer"})
    elif name == "metaqa3":
        excl = {r["question"] for r in data.sample_metaqa(3, 100, seed=13)} | {r["question"] for r in data.sample_metaqa(3, 100, seed=29)}
        rows = [r for r in data.sample_metaqa(3, 100 + 80 + offset, seed=31) if r["question"] not in excl][offset:offset + n]
        for row in rows:
            g = build_graph(row["graph"])
            items.append({"id": row["id"], "question": row["question"], "gold": row["answer"], "triples": [list(t) for t in row["graph"]],
                          "anchors": link_entities(g, row.get("q_entity", [])), "metric": "containment_answer"})
    elif name == "kgqagen":
        raw_sp = data.load_split("kgqagen")
        rng_s = random.Random(13)
        idxs = list(range(len(raw_sp)))
        rng_s.shuffle(idxs)
        sel = [raw_sp[i] for i in idxs[:200 + offset]]
        corpus = [list(t) for r in raw_sp for t in r["graph"]]
        for idx, row in list(enumerate(sel))[offset:offset + n]:
            proof = [list(t) for t in row["graph"]]
            proof_set = {tuple(t) for t in proof}
            rng = random.Random(7000 + idx)
            rand_pool = rng.sample(corpus, min(4000, len(corpus)))
            rand_dist = [t for t in rand_pool if tuple(t) not in proof_set]
            triples = proof + rand_dist
            g = build_graph(triples)
            anc = K._predict_anchors_open(g, row["question"], K._bi_encoder, top_k=3)
            items.append({"id": row["id"], "question": row["question"], "gold": row["answer"], "triples": triples,
                          "anchors": anc, "metric": "em_set_strict"})
    else:
        raise ValueError(name)
    return items


def score(metric: str, pred: list[str], gold: list[str]) -> int:
    return int(getattr(metric_defs, metric)(pred, gold))


def gold_in_text(gold: list[str], text: str) -> int:
    return int(K._gold_in_strs(gold, [text]))


# ------------------------------------------------------------------------------------------------ LLM with temperature (ToG)
_stats_lock = threading.Lock()


def llm(prompt: str, temperature: float, max_tokens: int, system: str, meter: dict) -> str:
    for attempt in range(3):
        t0 = time.time()
        try:
            resp = K._vllm_client.chat.completions.create(
                model=K._vllm_model, messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                temperature=temperature, max_tokens=max_tokens, frequency_penalty=0, presence_penalty=0,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}})
            text = re.sub(r"<think>.*?</think>", "", resp.choices[0].message.content or "", flags=re.S).strip()
            u = resp.usage
            meter["calls"] += 1
            meter["in_tok"] += getattr(u, "prompt_tokens", 0) or 0
            meter["out_tok"] += getattr(u, "completion_tokens", 0) or 0
            meter["latency_s"] += time.time() - t0
            return text
        except Exception as e:  # ToG retries on API errors
            meter["errors"] += 1
            time.sleep(2)
    return ""


# ------------------------------------------------------------------------------------------------ ToG port
_UNNAMED = re.compile(r"^[mg]\.[0-9a-z_]+$")


class ToG:
    """ToG main loop (main_freebase.py) with the SPARQL calls replaced by subgraph look-ups."""

    def __init__(self, P, width=3, depth=3, num_retain_entity=5, t_explore=0.4, t_reason=0.0, max_length=256, seed=0):
        self.P, self.width, self.depth, self.nre = P, width, depth, num_retain_entity
        self.te, self.tr, self.max_len = t_explore, t_reason, max_length
        self.seed = seed
        self.system = "You are an AI assistant that helps people find information."

    # --- ToG utils (verbatim logic)
    @staticmethod
    def name(e):
        return "UnName_Entity" if _UNNAMED.match(str(e)) else str(e)

    @staticmethod
    def abandon_rels(r):
        return r == "type.object.type" or r == "type.object.name" or r.startswith("common.") or r.startswith("freebase.") or "sameAs" in r

    @staticmethod
    def clean_relations(string, entity_id, head_relations):
        pattern = r"{\s*(?P<relation>[^()]+)\s+\(Score:\s+(?P<score>[0-9.]+)\)}"
        rels = []
        for m in re.finditer(pattern, string):
            relation = m.group("relation").strip()
            if ";" in relation:
                continue
            sc = m.group("score")
            if not relation or not sc:
                return False, "output uncompleted.."
            try:
                sc = float(sc)
            except ValueError:
                return False, "Invalid score"
            rels.append({"entity": entity_id, "relation": relation, "score": sc, "head": relation in head_relations})
        if not rels:
            return False, "No relations found"
        return True, rels

    @staticmethod
    def clean_scores(string, cands):
        scores = [float(x) for x in re.findall(r"\d+\.\d+", string)]
        return scores if len(scores) == len(cands) else [1 / len(cands)] * len(cands)

    @staticmethod
    def extract_answer(text):
        s, e = text.find("{"), text.find("}")
        return text[s + 1:e].strip() if s != -1 and e != -1 else ""

    @staticmethod
    def if_true(p):
        return p.lower().strip().replace(" ", "") == "yes"

    # --- graph access
    def index(self, triples):
        out, inn = collections.defaultdict(list), collections.defaultdict(list)
        for h, r, t in triples:
            out[h].append((r, t))
            inn[t].append((r, h))
        self.out, self.inn = out, inn

    def relation_search_prune(self, eid, ename, pre_relations, pre_head, q, meter):
        head_relations = [r for r, _ in self.out.get(eid, [])]
        tail_relations = [r for r, _ in self.inn.get(eid, [])]
        head_relations = [r for r in head_relations if not self.abandon_rels(r)]
        tail_relations = [r for r in tail_relations if not self.abandon_rels(r)]
        if pre_head:
            tail_relations = list(set(tail_relations) - set(pre_relations))
        else:
            head_relations = list(set(head_relations) - set(pre_relations))
        head_relations, tail_relations = list(set(head_relations)), list(set(tail_relations))
        total = sorted(head_relations + tail_relations)
        prompt = self.P.extract_relation_prompt % (self.width, self.width) + q + "\nTopic Entity: " + ename + "\nRelations: " + "; ".join(total) + "\nA: "
        res = llm(prompt, self.te, self.max_len, self.system, meter)
        ok, rels = self.clean_relations(res, eid, head_relations)
        return rels if ok else []

    def entity_search(self, entity, relation, head=True):
        if head:
            return [t for r, t in self.out.get(entity, []) if r == relation]
        return [h for r, h in self.inn.get(entity, []) if r == relation]

    def entity_score(self, q, cand_ids, sc, relation, meter):
        # ToG entity_score; deviation: names stay paired with their ids when unnamed nodes are dropped (the original
        # filters names but not ids, which can misalign the two lists)
        pairs = [(self.name(c), c) for c in cand_ids]
        if all(nm == "UnName_Entity" for nm, _ in pairs):
            return [1 / len(pairs) * sc] * len(pairs), [nm for nm, _ in pairs], [c for _, c in pairs]
        if not (len(pairs) == 1 and pairs[0][0] == "UnName_Entity"):
            pairs = [p for p in pairs if p[0] != "UnName_Entity"]
        if len(pairs) == 1:
            return [sc], [pairs[0][0]], [pairs[0][1]]
        pairs = sorted(pairs)
        cands, cand_ids = [p[0] for p in pairs], [p[1] for p in pairs]
        prompt = self.P.score_entity_candidates_prompt.format(q, relation) + "; ".join(cands) + "\nScore: "
        res = llm(prompt, self.te, self.max_len, self.system, meter)
        return [float(x) * sc for x in self.clean_scores(res, cands)], cands, cand_ids

    @staticmethod
    def chain_prompt(cluster):
        return "\n".join([", ".join([str(x) for x in chain]) for sublist in cluster for chain in sublist])

    def generate_answer(self, q, cluster, meter):
        prompt = self.P.answer_prompt + q + "\n" + "\nKnowledge Triplets: " + self.chain_prompt(cluster) + "A: "
        return llm(prompt, self.tr, self.max_len, self.system, meter)

    def reasoning(self, q, cluster, meter):
        prompt = self.P.prompt_evaluate + q + "\nKnowledge Triplets: " + self.chain_prompt(cluster) + "A: "
        resp = llm(prompt, self.tr, self.max_len, self.system, meter)
        return self.if_true(self.extract_answer(resp)), resp

    def without_paths(self, q, meter):
        return llm(self.P.cot_prompt + "\n\nQ: " + q + "\nA:", self.tr, self.max_len, self.system, meter)

    def run(self, q, triples, anchors, item_seed):
        """main_freebase.py loop.  Deviation: every half_stop ends the search (the original keeps looping after two of
        its half_stop calls and may append a second answer; we keep the first)."""
        rnd = random.Random(self.seed * 100003 + item_seed)
        meter = {"calls": 0, "in_tok": 0, "out_tok": 0, "latency_s": 0.0, "errors": 0}
        self.index(triples)
        topic = {e: self.name(e) for e in anchors if e in self.out or e in self.inn}
        cluster = []
        if not topic:
            return self.without_paths(q, meter), cluster, "no_topic_entity", meter
        pre_relations, pre_heads = [], [-1] * len(topic)
        for depth in range(1, self.depth + 1):
            cur = []
            for i, (eid, ename) in enumerate(topic.items()):
                if eid != "[FINISH_ID]":
                    cur.extend(self.relation_search_prune(eid, ename, pre_relations, pre_heads[i], q, meter))
            T_c, T_s, T_r, T_id, T_top, T_h = [], [], [], [], [], []
            for ent in cur:
                cids = self.entity_search(ent["entity"], ent["relation"], ent["head"])
                if len(cids) >= 20:
                    cids = rnd.sample(cids, self.nre)
                if len(cids) == 0:
                    continue
                scores, cands, cids = self.entity_score(q, cids, ent["score"], ent["relation"], meter)
                if len(cands) == 0:
                    cands, cids = ["[FINISH]"], ["[FINISH_ID]"]
                T_c += cands; T_s += scores; T_r += [ent["relation"]] * len(cands); T_id += cids
                T_top += [ent["entity"]] * len(cands); T_h += [ent["head"]] * len(cands)
            if not T_c:
                return self.generate_answer(q, cluster, meter), cluster, f"half_stop_no_candidates_d{depth}", meter
            z = sorted(zip(T_id, T_r, T_c, T_top, T_h, T_s), key=lambda x: x[5], reverse=True)[:self.width]
            z = [x for x in z if x[5] != 0]
            if not z:
                cluster.append([])
                return self.generate_answer(q, cluster, meter), cluster, f"half_stop_zero_scores_d{depth}", meter
            ent_ids, rels, cands, tops, heads, _ = map(list, zip(*z))
            cluster.append([[(self.name(tops[i]), rels[i], cands[i]) for i in range(len(cands))]])
            stop, resp = self.reasoning(q, cluster, meter)
            if stop:
                return resp, cluster, f"stop_d{depth}", meter
            rest = [e for e in ent_ids if e != "[FINISH_ID]"]
            if not rest:
                return self.generate_answer(q, cluster, meter), cluster, f"half_stop_finish_d{depth}", meter
            topic = {e: self.name(e) for e in rest}
            pre_relations, pre_heads = rels, heads
        return self.without_paths(q, meter), cluster, "depth_exhausted_cot", meter


class ToGWiki(ToG):
    """ToG's Wikidata mode (main_wiki.py / wiki_func.py), used for KGQAGen, whose graph is Wikidata-labelled ("occupation (P106)",
    "James Anderson (Q654375)").  As in ToG's wiki client, the LLM sees plain labels: relations are listed by label in ToG's numbered
    wiki prompt and mapped back with transform_relation; entities are shown by label (QIDs stripped).  Wiki prompts throughout."""

    @staticmethod
    def name(e):
        return re.sub(r"\s*\(Q\d+\)$", "", str(e))

    @staticmethod
    def rel_label(r):
        return re.sub(r"\s*\(P\d+\)$", "", str(r))

    @staticmethod
    def transform_relation(r):
        return r.replace("wiki.relation.", "").replace("_", " ")

    def relation_search_prune(self, eid, ename, pre_relations, pre_head, q, meter):
        lab2raw = collections.defaultdict(set)
        for r, _ in self.out.get(eid, []) + self.inn.get(eid, []):
            lab2raw[self.rel_label(r)].add(r)
        head_relations = sorted({self.rel_label(r) for r, _ in self.out.get(eid, [])})
        tail_relations = sorted({self.rel_label(r) for r, _ in self.inn.get(eid, [])})
        if pre_head:
            tail_relations = list(set(tail_relations) - set(pre_relations))
        else:
            head_relations = list(set(head_relations) - set(pre_relations))
        total = sorted(set(head_relations)) + sorted(set(tail_relations))
        total.sort()
        prompt = (self.P.extract_relation_prompt_wiki % (self.width, self.width) + q + "\nTopic Entity: " + ename + "\nRelations:\n"
                  + "\n".join(f"{i}. {item}" for i, item in enumerate(total, start=1)) + "A:")
        res = llm(prompt, self.te, self.max_len, self.system, meter)
        rels = []
        for m in re.finditer(r"{\s*(?P<relation>[^()]+)\s+\(Score:\s+(?P<score>[0-9.]+)\)}", res):
            lab = self.transform_relation(m.group("relation").strip())
            if ";" in lab:
                continue
            try:
                sc = float(m.group("score"))
            except ValueError:
                return []
            hit = next((l for l in lab2raw if l.lower() == lab.lower()), None)
            if hit is None:
                continue
            rels.append({"entity": eid, "relation": hit, "score": sc, "head": hit in head_relations})
        return rels

    def entity_search(self, entity, relation, head=True):
        if head:
            return [t for r, t in self.out.get(entity, []) if self.rel_label(r) == relation]
        return [h for r, h in self.inn.get(entity, []) if self.rel_label(r) == relation]

    def entity_score(self, q, cand_ids, sc, relation, meter):
        cands = [self.name(c) for c in cand_ids]
        if len(cands) == 1:
            return [sc], cands, cand_ids
        pairs = sorted(zip(cands, cand_ids))
        cands, cand_ids = [p[0] for p in pairs], [p[1] for p in pairs]
        prompt = self.P.score_entity_candidates_prompt_wiki.format(q, relation) + "; ".join(cands) + "\nScore: "
        res = llm(prompt, self.te, self.max_len, self.system, meter)
        scores = self.clean_scores(res, cands)
        if all(x == 0 for x in scores):
            return [1 / len(cands) * sc] * len(cands), cands, cand_ids
        return [float(x) * sc for x in scores], cands, cand_ids

    def generate_answer(self, q, cluster, meter):
        prompt = self.P.answer_prompt_wiki + q + "\n" + "\nKnowledge Triplets: " + self.chain_prompt(cluster) + "A: "
        return llm(prompt, self.tr, self.max_len, self.system, meter)

    def reasoning(self, q, cluster, meter):
        prompt = self.P.prompt_evaluate_wiki + q + "\nKnowledge Triplets: " + self.chain_prompt(cluster) + "A: "
        resp = llm(prompt, self.tr, self.max_len, self.system, meter)
        return self.if_true(self.extract_answer(resp)), resp


def tog_preds(text: str) -> tuple[list[str], list[str]]:
    """ToG writes answers in braces; returns (preds used for scoring, brace-only preds)."""
    braces = re.findall(r"\{([^{}]+)\}", text or "")
    braces = [b for b in braces if b.strip().lower() not in ("yes", "no")]
    parts = [p.strip() for b in braces for p in re.split(r"[;,]", b) if p.strip()]
    return (parts if parts else ([text.strip()] if (text or "").strip() else [])), parts


def run_tog(sets, outdir: Path, tog_repo: Path, workers: int, n: int, offset: int = 0, tag: str = ""):
    spec = importlib.util.spec_from_file_location("tog_prompt_list", tog_repo / "ToG" / "prompt_list.py")
    P = importlib.util.module_from_spec(spec); spec.loader.exec_module(P)
    for name in sets:
        t0 = time.time()
        items = build_items(name, n, offset)
        print(f"  [tog {name}] {len(items)} items", flush=True)

        def one(ix_it):
            ix, it = ix_it
            cls = ToGWiki if name == "kgqagen" else ToG   # KGQAGen is Wikidata-labelled: ToG's wiki mode (amendment 17c)
            ans, chains, mode, meter = cls(P).run(it["question"], it["triples"], it["anchors"], ix)   # one instance per item: run() holds the item's graph
            preds, braces = tog_preds(ans)
            ev = ToG.chain_prompt(chains)
            return {"id": it["id"], "question": it["question"], "gold": it["gold"], "n_anchors": len(it["anchors"]),
                    "hit": score(it["metric"], preds, it["gold"]), "hit_braces_only": score(it["metric"], braces, it["gold"]) if braces else 0,
                    "pred": preds, "answer_text": ans, "stop_mode": mode, "gold_in_evidence": gold_in_text(it["gold"], ev),
                    "evidence_chars": len(ev), **meter}

        recs = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            for i, r in enumerate(ex.map(one, list(enumerate(items))), 1):
                recs.append(r)
                if i % 10 == 0:   # checkpoint (see run_rog)
                    (outdir / f"cmp_tog_{name}{tag}.partial.json").write_text(json.dumps({"partial": True, "n": len(recs), "items": recs}))
                if i % 10 == 0 or i == len(items):
                    print(f"  [tog {name}] {i}/{len(items)} acc so far {100 * sum(x['hit'] for x in recs) / len(recs):.1f} ({time.time() - t0:.0f}s)", flush=True)
        out = {"system": "ToG (port, Qwen3.8-27B)" + (", Wikidata mode" if name == "kgqagen" else ""), "commit": "IDEA-FinAI/ToG@7ccbb92", "set": name, "n": len(recs),
               "acc": round(100 * sum(r["hit"] for r in recs) / max(len(recs), 1), 1),
               "mean_calls": round(sum(r["calls"] for r in recs) / max(len(recs), 1), 2),
               "mean_in_tok": round(sum(r["in_tok"] for r in recs) / max(len(recs), 1), 1),
               "stop_modes": dict(collections.Counter(r["stop_mode"] for r in recs)), "elapsed_s": round(time.time() - t0, 1), "items": recs}
        (outdir / f"cmp_tog_{name}{tag}.json").write_text(json.dumps(out, indent=1))
        print(f"  [tog {name}] DONE acc={out['acc']} calls/q={out['mean_calls']} modes={out['stop_modes']}", flush=True)


# ------------------------------------------------------------------------------------------------ SubgraphRAG retrieval + our reader
def run_sgr(outdir: Path, sgr_dir: Path, plans_path: Path, workers: int, n: int, offset: int = 0, tag: str = ""):
    import torch
    plans = json.loads(plans_path.read_text())
    for name in ("webqsp", "cwq"):
        t0 = time.time()
        f = {"webqsp": "webqsp_240912_unidir_test.pth", "cwq": "cwq_240907_unidir_test.pth"}[name]
        if not (sgr_dir / f).exists():
            from huggingface_hub import hf_hub_download
            sgr_dir.mkdir(parents=True, exist_ok=True)
            hf_hub_download("siqim311/SubgraphRAG", f"scored_triples/{f}", local_dir=str(sgr_dir.parent / "sgr_hf"))
            os.symlink(sgr_dir.parent / "sgr_hf" / "scored_triples" / f, sgr_dir / f)
        try:
            scored = torch.load(sgr_dir / f, weights_only=True)   # safe loader only; no arbitrary unpickling
        except Exception as e:
            print(f"  [sgr {name}] weights_only load failed ({e!r}); stage not run for safety", flush=True)
            continue
        items = build_items(name, n, offset)

        def one(it):
            entry = scored.get(it["id"])
            if entry is None:
                return {"id": it["id"], "missing": True}
            tri = entry["scored_triples"]
            seen, uniq = set(), []
            for t in tri:
                k = (t[0], t[1], t[2])
                if k not in seen:
                    seen.add(k); uniq.append(k)
            lin = [f"{h} | {readable_relation(r)} | {t}" for h, r, t in uniq]
            budget = K._adaptive_budget(int(plans.get(it["id"], 1)))
            ctx_b, used = [], 0
            for s in lin:
                c = K._est_tokens(s)
                if used + c > budget:
                    break
                ctx_b.append(s); used += c
            ctx_100 = lin[:100]
            rec = {"id": it["id"], "question": it["question"], "gold": it["gold"], "budget": budget}
            for tag, ctx in (("budget", ctx_b), ("top100", ctx_100)):
                st = K._answer_cfg(it["question"], it["gold"], ctx, policy="strict", ds_metric=it["metric"])
                cp = K._answer_cfg(it["question"], it["gold"], ctx, policy="complementary", ds_metric=it["metric"])
                rec[tag] = {"strict": st, "comp": cp, "cascade": K._derive_cascade(st, cp),
                            "context_tokens": sum(K._est_tokens(s) for s in ctx), "n_triples": len(ctx), "gold_in_context": int(K._gold_in_strs(it["gold"], ctx))}
            return rec

        recs = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            for i, r in enumerate(ex.map(one, items), 1):
                recs.append(r)
                if i % 20 == 0 or i == len(items):
                    print(f"  [sgr {name}] {i}/{len(items)} ({time.time() - t0:.0f}s)", flush=True)
        ok = [r for r in recs if not r.get("missing")]
        summ = {tag: {p: round(100 * sum(r[tag][p]["hit"] for r in ok) / max(len(ok), 1), 1) for p in ("strict", "comp", "cascade")} for tag in ("budget", "top100")}
        out = {"system": "SubgraphRAG retriever (released scores) + Qwen reader", "commit": "Graph-COM/SubgraphRAG@48eb05e", "set": name,
               "n": len(ok), "n_missing": len(recs) - len(ok), "summary": summ, "elapsed_s": round(time.time() - t0, 1), "items": recs}
        (outdir / f"cmp_sgr_{name}{tag}.json").write_text(json.dumps(out, indent=1))
        print(f"  [sgr {name}] DONE {summ}", flush=True)


# ------------------------------------------------------------------------------------------------ RoG (out of distribution)
ROG_PLAN_INSTRUCTION = "Please generate a valid relation path that can be helpful for answering the following question: "
ROG_PLAN_TEMPLATE = "[INST] <<SYS>>\n<</SYS>>\n{instruction}{input} [/INST]"
ROG_PREDICT_TEMPLATE = "[INST] <<SYS>>\n<</SYS>>\n{instruction}\n\n{input} [/INST]"
ROG_SAQ_RULE_INSTRUCTION = ("Based on the reasoning paths, please answer the given question. Please keep the answer as simple as possible "
                            "and return all the possible answers as a list.")


def rog_parse_paths(preds: list[str]) -> list[list[str]]:
    out = []
    for p in preds:
        m = re.search(r"<PATH>(.*)<\/PATH>", p)
        if m is None:
            continue
        rels = [r.strip() for r in m.group(1).split("<SEP>") if r.strip()]
        if rels:
            out.append(rels)
    return out


def rog_bfs(G, start, rule):
    """RoG utils.graph_utils.bfs_with_rule (undirected nx.Graph, exact relation match)."""
    res, queue = [], collections.deque([(start, [])])
    while queue:
        node, path = queue.popleft()
        if len(path) == len(rule):
            res.append(path)
        if len(path) < len(rule):
            if node not in G:
                continue
            for nb in G.neighbors(node):
                rel = G[node][nb]["relation"]
                if rel != rule[len(path)] or len(path) > len(rule):
                    continue
                queue.append((nb, path + [(node, rel, nb)]))
    return res


def rog_path_str(path):
    s = ""
    for i, (h, r, t) in enumerate(path):
        s += f"{h} -> {r} -> {t}" if i == 0 else f" -> {r} -> {t}"
    return s.strip()


def run_rog(sets, outdir: Path, n: int, seed: int = 0, offset: int = 0, tag: str = ""):
    import networkx as nx
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
    torch.manual_seed(seed)
    from huggingface_hub import snapshot_download
    # safetensors only: the repository also holds pickled .bin weights, which are never downloaded or loaded
    path = snapshot_download("rmanluo/RoG", allow_patterns=["*.json", "*.safetensors", "tokenizer.model"])
    tok = AutoTokenizer.from_pretrained(path, use_fast=False)
    model = AutoModelForCausalLM.from_pretrained(path, device_map="auto", torch_dtype=torch.float16, use_safetensors=True)
    gen = pipeline("text-generation", model=model, tokenizer=tok)
    max_tok = 4096 - 100
    for name in sets:
        t0 = time.time()
        items = build_items(name, n, offset)
        recs = []
        for i, it in enumerate(items, 1):
            q = it["question"]
            ids = tok.encode(ROG_PLAN_TEMPLATE.format(instruction=ROG_PLAN_INSTRUCTION, input=q), return_tensors="pt").to("cuda")
            with torch.inference_mode():
                o = model.generate(input_ids=ids, num_beams=3, num_return_sequences=3, early_stopping=False, do_sample=False,
                                   return_dict_in_generate=True, output_scores=True, max_new_tokens=100)
            raw = [p.strip() for p in tok.batch_decode(o.sequences[:, ids.shape[1]:], skip_special_tokens=True)]
            rules = rog_parse_paths(raw)
            G = nx.Graph()
            for h, r, t in it["triples"]:
                G.add_edge(h, t, relation=str(r).strip())
            kg_rels = sorted({d["relation"] for _, _, d in G.edges(data=True)})
            # our labelled adaptation: nearest subgraph relation for each generated relation (MiniLM cosine)
            mapped = []
            if rules and kg_rels:
                with K._bi_lock:
                    E = np.asarray(K._bi_encoder.encode(kg_rels, batch_size=256, show_progress_bar=False), dtype=np.float32)
                    En = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
                    for rule in rules:
                        Q = np.asarray(K._bi_encoder.encode(rule, show_progress_bar=False), dtype=np.float32)
                        Qn = Q / (np.linalg.norm(Q, axis=1, keepdims=True) + 1e-9)
                        mapped.append([kg_rels[int(j)] for j in np.argmax(Qn @ En.T, axis=1)])
            rec = {"id": it["id"], "question": q, "gold": it["gold"], "rules": rules, "rules_mapped": mapped}
            for variant, rs in (("released", rules), ("relmap", mapped)):
                paths = [p for e in it["anchors"] for rule in rs for p in rog_bfs(G, e, rule)]
                lst = [rog_path_str(p) for p in paths]
                question = q if q.endswith("?") else q + "?"
                inp_q = "Question:\n" + question
                other = ROG_PREDICT_TEMPLATE.format(instruction=ROG_SAQ_RULE_INSTRUCTION, input="Reasoning Paths:\n\n\n" + inp_q)
                allp = "\n".join(lst)
                if len(tok.tokenize(other + allp)) >= max_tok:
                    rnd = random.Random(seed); rnd.shuffle(lst); keep = []
                    for p in lst:
                        if len(tok.tokenize(other + "\n".join(keep + [p]))) > max_tok:
                            break
                        keep.append(p)
                    allp = "\n".join(keep)
                prompt = ROG_PREDICT_TEMPLATE.format(instruction=ROG_SAQ_RULE_INSTRUCTION, input=f"Reasoning Paths:\n{allp}\n\n" + inp_q)
                with torch.inference_mode():
                    txt = gen(prompt, return_full_text=False, max_new_tokens=512)[0]["generated_text"]
                preds = [ln.strip() for ln in txt.split("\n") if ln.strip()]
                rec[variant] = {"n_paths": len(paths), "hit": score(it["metric"], preds, it["gold"]), "pred": preds, "answer_text": txt,
                            "gold_in_evidence": gold_in_text(it["gold"], allp), "evidence_chars": len(allp)}
            recs.append(rec)
            if i % 10 == 0:   # checkpoint: a stage cut by the CU cap still leaves its finished items (reported as partial)
                (outdir / f"cmp_rog_{name}{tag}.partial.json").write_text(json.dumps({"partial": True, "n": len(recs), "items": recs}))
            if i % 10 == 0 or i == len(items):
                print(f"  [rog {name}] {i}/{len(items)} released {100 * sum(r['released']['hit'] for r in recs) / len(recs):.1f} "
                      f"relmap {100 * sum(r['relmap']['hit'] for r in recs) / len(recs):.1f} ({time.time() - t0:.0f}s)", flush=True)
        out = {"system": "RoG (released checkpoint rmanluo/RoG)", "commit": "RManLuo/reasoning-on-graphs@ccf8ec8", "set": name, "n": len(recs),
               "acc_released": round(100 * sum(r["released"]["hit"] for r in recs) / max(len(recs), 1), 1),
               "acc_relmap": round(100 * sum(r["relmap"]["hit"] for r in recs) / max(len(recs), 1), 1),
               "pct_with_paths_released": round(100 * sum(r["released"]["n_paths"] > 0 for r in recs) / max(len(recs), 1), 1),
               "elapsed_s": round(time.time() - t0, 1), "items": recs}
        (outdir / f"cmp_rog_{name}{tag}.json").write_text(json.dumps(out, indent=1))
        print(f"  [rog {name}] DONE released={out['acc_released']} relmap={out['acc_relmap']} with-paths={out['pct_with_paths_released']}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", required=True, choices=["sgr", "tog", "rog", "items"])
    ap.add_argument("--sets", default=",".join(SETS_ALL))
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--offset", type=int, default=0, help="smoke tests: items after the test items")
    ap.add_argument("--outdir", default="/content/results_v3")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--encoder-device", default="cuda")
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--model", default="Qwen/Qwen3.8-27B")
    ap.add_argument("--tog-repo", default="/content/ext/tog")
    ap.add_argument("--sgr-dir", default="/content/ext/sgr_scored")
    ap.add_argument("--plans", default="/content/ext/exp9_plans.json")
    a = ap.parse_args()
    out = Path(a.outdir); out.mkdir(parents=True, exist_ok=True)
    K.init_models(a.base_url, a.model, device=a.encoder_device)
    sets = [s for s in a.sets.split(",") if s]
    tag = "" if a.offset == 0 else f"_smoke{a.offset}"
    if a.only == "items":   # smoke check: item counts and anchors, no LLM calls
        for s in sets:
            it = build_items(s, a.n, a.offset)
            print(s, len(it), "with anchors:", sum(bool(x["anchors"]) for x in it), "median triples:", sorted(len(x["triples"]) for x in it)[len(it) // 2],
                  "example:", it[0]["question"], it[0]["anchors"][:3], it[0]["triples"][:2], flush=True)
    elif a.only == "sgr":
        run_sgr(out, Path(a.sgr_dir), Path(a.plans), a.workers, a.n, a.offset, tag)
    elif a.only == "tog":
        run_tog(sets, out, Path(a.tog_repo), a.workers, a.n, a.offset, tag)
    else:
        run_rog(sets, out, a.n, offset=a.offset, tag=tag)


if __name__ == "__main__":
    main()
