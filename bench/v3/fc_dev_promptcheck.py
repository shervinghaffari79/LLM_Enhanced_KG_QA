import os, sys, re, json, collections
sys.path.insert(0, "/content/repo/bench")
import colab_qwen_dcm as D
D.init_models("http://127.0.0.1:8000/v1", "Qwen/Qwen3.8-27B", encoder_device="cpu")
from huggingface_hub import hf_hub_download
import pyarrow.parquet as pq
path = hf_hub_download("ai-hyz/MemoryAgentBench", "data/Conflict_Resolution-00000-of-00001.parquet", repo_type="dataset")
rows = {r["metadata"]["source"]: r for r in pq.read_table(path).to_pylist()}
test_q = set()
for s in ("6k", "32k"):
    for k in ("sh", "mh"): test_q |= set(rows[f"factconsolidation_{k}_{s}"]["questions"])
ctx = rows["factconsolidation_sh_64k"]["context"]
facts=[{"text":m.group(2).strip(),"timestamp":m.group(1)} for l in ctx.split("\n") for m in [re.match(r"^(\d+)\.\s+(.*)$", l)] if m]
st = D.FastDCMStore(enable_dedup=False, enable_supersession=False); st.batch_ingest(facts)
out = {}
for kind, n in (("sh", 30), ("mh", 15)):
    r = rows[f"factconsolidation_{kind}_64k"]
    items = [(q, a) for q, a in zip(r["questions"], r["answers"]) if q not in test_q][:n]
    for name in ("ours", "official"):
        sc = idk = 0
        for q, a in items:
            ret = st.retrieve(q, top_k=20)
            if name == "official": o = D._llm_chat(D.FC_OFFICIAL_SYSTEM, D._fc_official_prompt(ret, q), max_tokens=48)
            else: o = D._llm_chat(D.FC_READER_SYSTEM, f"RETRIEVED FACTS:\n{D._format_mem_context(ret)}\n\nQUESTION:\n{q}", max_tokens=48)
            sc += D._sub_em(o["text"], a); idk += ("know" in o["text"].lower())
        out[f"{kind}_{name}"] = {"n": len(items), "subem": round(100*sc/len(items),1), "idk_pct": round(100*idk/len(items),1)}
        print(kind, name, out[f"{kind}_{name}"], flush=True)
json.dump(out, open("/content/fc_dev64k_promptcheck.json","w"), indent=1)
