"""
Learned write-time conflict detector for DCM (replaces the regex attribute router / polarity rule).

Question answered: does a small pretrained encoder (BERT / DeBERTa-NLI cross-encoder) detect "the new message
SUPERSEDES the stored fact" better than hand-written regexes, and without the false forgetting that zero-shot NLI shows?

Arms (all plug into FastDCMStore(pair_scorer=...); candidate selection = same speaker, cos >= 0.25, top-3):
  * NLI zero-shot            cross-encoder/nli-deberta-v3-base, score = P(contradiction)  (no training)
  * NLI fine-tuned           same checkpoint, binary head, fine-tuned on pairs from a SLOT- AND ENTITY-DISJOINT
                             luna-authored training set (results/v2/luna_conflict_train.json)
  * BERT fine-tuned          bert-base-uncased, same training pairs (shows how much the NLI prior matters)
Evaluation = bench.colab_qwen_dcm.run_luna_conflict protocol on the held-out luna set (precision / recall /
false-forgetting with Wilson CIs, by negative kind). The decision threshold is fixed at 0.5 (no tuning on the test set).

    python3 bench/learned_conflict_router.py --train results/v2/luna_conflict_train.json \
        --test results/v2/luna_conflict_set.json --out results/v2/learned_conflict_router.json
"""
from __future__ import annotations
import argparse, json, os, random, sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


def build_pairs(writes: list[dict], seed: int = 0) -> list[tuple[str, str, int]]:
    """(old_text, new_text, supersedes?) pairs from chronological per-entity events. Gold labels are used ONLY to
    build training pairs from the TRAIN set; the test set's labels are used only for scoring."""
    by_ent: dict[str, list[dict]] = {}
    for w in writes:
        by_ent.setdefault(w["entity"], []).append(w)
    pairs = []
    for ev in by_ent.values():
        ev.sort(key=lambda x: x["order"])
        cur = None  # the currently valid slot statement
        seen = []
        for w in ev:
            for old in seen:
                if w["gt_type"] == "update" and old is cur:
                    pairs.append((old["text"], w["text"], 1))
                else:
                    pairs.append((old["text"], w["text"], 0))
            if w["gt_type"] in ("initial", "update"):
                cur = w
            seen.append(w)
    return pairs


class ZeroShotNLI:
    name = "NLI zero-shot (deberta-v3-base, P(contradiction))"

    def __init__(self, ckpt="cross-encoder/nli-deberta-v3-base", batch=16):
        from sentence_transformers import CrossEncoder
        self.m = CrossEncoder(ckpt)
        self.batch = batch

    def __call__(self, new_text: str, old_texts: list[str]) -> list[float]:
        p = self.m.predict([(o, new_text) for o in old_texts], apply_softmax=True, batch_size=self.batch)
        p = np.asarray(p).reshape(len(old_texts), -1)
        return [float(x[0]) for x in p]  # label 0 = contradiction for cross-encoder/nli-*


def _is_cuda_alloc_failure(e: BaseException) -> bool:
    """CUDA out-of-memory shows up as torch.cuda.OutOfMemoryError *or* as a plain RuntimeError (CUBLAS_STATUS_ALLOC_FAILED,
    'CUDA error: out of memory') when the GPU is shared with the llama.cpp server."""
    msg = str(e)
    return type(e).__name__ == "OutOfMemoryError" or (isinstance(e, RuntimeError) and any(
        k in msg for k in ("CUBLAS_STATUS_ALLOC_FAILED", "out of memory", "CUDA error: out of memory", "CUDNN_STATUS_NOT_INITIALIZED")))


class FineTunedPair:
    def __init__(self, ckpt: str, label: str, max_len: int = 96):
        self.ckpt, self.name, self.max_len = ckpt, label, max_len
        self.tok = self.model = None
        self.dev = "cpu"
        self.force_cpu = False

    def fit(self, pairs, epochs=4, lr=3e-5, bs=16, seed=0, pos_weight=3.0):
        import torch
        try:
            out = self._fit(pairs, epochs, lr, bs, seed, pos_weight)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()   # hand the optimizer / activation memory back to the other components
            return out
        except Exception as e:   # noqa: BLE001
            if not _is_cuda_alloc_failure(e) or self.force_cpu:
                raise
            # The GPU is shared with the llama.cpp server (~16.5 GB of 22 GB): never lose a stage to a CUDA OOM, train on CPU instead.
            print(f"   [{self.name}] CUDA allocation failure during fine-tuning ({type(e).__name__}) -> retrying on CPU", flush=True)
            self.model = None
            torch.cuda.empty_cache()
            self.force_cpu = True
            return self._fit(pairs, epochs, lr, bs, seed, pos_weight)

    def save(self, path: str):
        Path(path).mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(path); self.tok.save_pretrained(path)
        (Path(path) / "pair_meta.json").write_text(json.dumps({"ckpt": self.ckpt, "name": self.name, "max_len": self.max_len}))

    @classmethod
    def load(cls, path: str):
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        meta = json.loads((Path(path) / "pair_meta.json").read_text())
        self = cls(meta["ckpt"], meta["name"], meta["max_len"])
        self.tok = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path).eval()
        self.dev = "cpu"
        if torch.cuda.is_available():
            try:
                self.model.to("cuda"); self.dev = "cuda"
            except Exception as e:   # noqa: BLE001
                if not _is_cuda_alloc_failure(e):
                    raise
                self.model.to("cpu"); self.force_cpu = True
        return self

    def _fit(self, pairs, epochs, lr, bs, seed, pos_weight):
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        torch.manual_seed(seed); random.seed(seed)
        self.tok = AutoTokenizer.from_pretrained(self.ckpt)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.ckpt, num_labels=2, id2label={0: "other", 1: "conflict"}, label2id={"other": 0, "conflict": 1}, ignore_mismatched_sizes=True)
        opt = torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=0.01)
        n = len(pairs); steps = epochs * ((n + bs - 1) // bs); step = 0
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / (0.1 * steps)) * max(0.0, 1 - s / steps))
        self.dev = "cuda" if (torch.cuda.is_available() and not self.force_cpu) else "cpu"
        self.model.to(self.dev).train()
        w = torch.tensor([1.0, pos_weight], device=self.dev)   # class weights must live on the same device as the logits
        for ep in range(epochs):
            random.shuffle(pairs)
            tot = 0.0
            for i in range(0, n, bs):
                b = pairs[i:i + bs]
                enc = self.tok([x[0] for x in b], [x[1] for x in b], truncation=True, max_length=self.max_len, padding=True, return_tensors="pt").to(self.dev)
                y = torch.tensor([x[2] for x in b]).to(self.dev)
                loss = torch.nn.functional.cross_entropy(self.model(**enc).logits, y, weight=w)
                loss.backward(); torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad(); step += 1; tot += float(loss) * len(b)
            print(f"   [{self.name}] epoch {ep + 1}/{epochs} loss {tot / n:.4f}", flush=True)
        self.model.eval()
        return self

    def __call__(self, new_text: str, old_texts: list[str]) -> list[float]:
        import torch
        try:
            with torch.no_grad():
                enc = self.tok(list(old_texts), [new_text] * len(old_texts), truncation=True, max_length=self.max_len, padding=True, return_tensors="pt").to(self.dev)
                return torch.softmax(self.model(**enc).logits, -1)[:, 1].tolist()
        except Exception as e:   # noqa: BLE001
            if self.dev == "cpu" or not _is_cuda_alloc_failure(e):
                raise
            print(f"   [{self.name}] CUDA allocation failure at inference ({type(e).__name__}) -> moving the classifier to CPU", flush=True)
            torch.cuda.empty_cache()
            self.model.to("cpu"); self.dev = "cpu"; self.force_cpu = True
            return self(new_text, old_texts)


def evaluate(scorer, writes, thr=0.5):
    """Same protocol / metric definitions as run_luna_conflict, with a pluggable pair scorer."""
    import colab_qwen_dcm as dcm
    items = [{"text": w["text"], "timestamp": f"{w['entity']}:{w['order']}", "speaker": w["entity"], "gt_type": w["gt_type"], "attribute": None} for w in writes]
    st = dcm.FastDCMStore(enable_dedup=True, enable_supersession=True, pair_scorer=scorer, pair_threshold=thr)
    st.batch_ingest(items)
    tp = fp = fn = tn = 0
    for lg in st.write_log:
        fired = lg["action"] == "superseded"
        if lg["gt_type"] == "update":
            tp, fn = (tp + 1, fn) if fired else (tp, fn + 1)
        else:
            fp, tn = (fp + 1, tn) if fired else (fp, tn + 1)
    by_kind = {}
    for kind in ("hard_negative", "coexisting", "initial"):
        tot = sum(1 for lg in st.write_log if lg["gt_type"] == kind)
        bad = sum(1 for lg in st.write_log if lg["gt_type"] == kind and lg["action"] == "superseded")
        by_kind[kind] = {"n": tot, "wrongly_superseded": bad, "fp_rate_ci95": dcm._wilson(bad, tot)}
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision": round(100 * tp / max(tp + fp, 1), 1), "precision_ci95": dcm._wilson(tp, tp + fp),
            "recall": round(100 * tp / max(tp + fn, 1), 1), "recall_ci95": dcm._wilson(tp, tp + fn),
            "false_forgetting_pct": round(100 * fp / max(fp + tn, 1), 2), "false_forgetting_ci95": dcm._wilson(fp, fp + tn),
            "by_negative_kind": by_kind}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", default="results/v2/luna_conflict_train.json")
    ap.add_argument("--test", default="results/v2/luna_conflict_set.json")
    ap.add_argument("--out", default="results/v2/learned_conflict_router.json")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--skip-bert", action="store_true")
    a = ap.parse_args()
    import colab_qwen_dcm as dcm
    dcm.init_models("http://127.0.0.1:1/v1", "none", encoder_device=a.device)
    train = json.loads(Path(a.train).read_text())["writes"]
    test = json.loads(Path(a.test).read_text())["writes"]
    assert not ({w["entity"] for w in train} & {w["entity"] for w in test}), "train/test entities overlap"
    assert not ({w["slot"] for w in train} & {w["slot"] for w in test}), "train/test slots overlap"
    pairs = build_pairs(train)
    npos = sum(p[2] for p in pairs)
    print(f"train pairs {len(pairs)} (positives {npos}); test writes {len(test)}")
    out = {"n_train_pairs": len(pairs), "n_train_positives": npos, "threshold": 0.5, "arms": {}}

    zs = ZeroShotNLI()
    out["arms"][zs.name] = evaluate(zs, test)
    print(zs.name, {k: out["arms"][zs.name][k] for k in ("precision", "recall", "false_forgetting_pct")}, flush=True)

    specs = [("cross-encoder/nli-deberta-v3-base", "NLI fine-tuned (deberta-v3-base, slot-disjoint train)")]
    if not a.skip_bert:
        specs.append(("bert-base-uncased", "BERT fine-tuned (bert-base-uncased, slot-disjoint train)"))
    for ckpt, label in specs:
        runs = []
        for sd in range(a.seeds):
            t0 = time.time()
            m = FineTunedPair(ckpt, label).fit(list(pairs), epochs=a.epochs, seed=sd)
            r = evaluate(m, test); r["seed"] = sd; r["train_sec"] = round(time.time() - t0)
            runs.append(r)
            print(label, f"seed{sd}", {k: r[k] for k in ("precision", "recall", "false_forgetting_pct")}, flush=True)
        out["arms"][label] = {"seeds": runs,
                              "mean_precision": round(float(np.mean([r["precision"] for r in runs])), 1),
                              "mean_recall": round(float(np.mean([r["recall"] for r in runs])), 1),
                              "mean_false_forgetting_pct": round(float(np.mean([r["false_forgetting_pct"] for r in runs])), 2)}
    Path(a.out).write_text(json.dumps(out, indent=1))
    print("saved", a.out)


if __name__ == "__main__":
    main()
