"""
Colab VM bootstrap (run with `colab exec -f bench/colab_setup_qwen.py -s <session>`), documenting the exact serving stack
used for the Qwen3.8-27B experiments (resolves the vLLM-vs-llama.cpp inconsistency flagged in the R1 audit):

  llama.cpp (CUDA build, sm_89 for NVIDIA L4)  +  unsloth/Qwen3.8-27B-GGUF : Qwen3.8-27B-UD-Q4_K_M.gguf
  flags: -ngl 99 -fa on --cache-type-k q8_0 --cache-type-v q8_0 --reasoning-budget 0  (thinking disabled)
Expects the repo tarball at /content/repo.tgz (uploaded with `colab upload`). Idempotent.
"""
import os, subprocess, sys, time, shlex

def sh(cmd, check=True, **kw):
    print(f"$ {cmd}", flush=True)
    r = subprocess.run(cmd, shell=True, text=True, **kw)
    if check and r.returncode:
        raise SystemExit(f"command failed ({r.returncode}): {cmd}")
    return r

os.makedirs("/content", exist_ok=True)
os.chdir("/content")
if not os.path.isdir("/content/repo"):
    sh("mkdir -p repo && tar xzf repo.tgz -C repo")
sh("pip -q install sentence-transformers openai pyarrow huggingface_hub requests networkx numpy 2>&1 | tail -1", check=False)

if not os.path.exists("/content/llama.cpp/build/bin/llama-server"):
    sh("apt-get -qq install -y cmake >/dev/null 2>&1 || true", check=False)
    sh("[ -d llama.cpp ] || git clone --depth 1 https://github.com/ggml-org/llama.cpp")
    sh("cd llama.cpp && cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release > /dev/null "
       "&& cmake --build build -j $(nproc) --target llama-server 2>&1 | tail -3")

gguf = "/content/models/Qwen3.8-27B-UD-Q4_K_M.gguf"
if not os.path.exists(gguf):
    sh("mkdir -p /content/models && python -c \"from huggingface_hub import hf_hub_download; "
       "hf_hub_download('unsloth/Qwen3.8-27B-GGUF','Qwen3.8-27B-UD-Q4_K_M.gguf',local_dir='/content/models')\"")

if subprocess.run("curl -s http://127.0.0.1:8000/health", shell=True, capture_output=True, text=True).stdout.find("ok") < 0:
    slots = os.environ.get("QWEN_SLOTS", "4")
    ctx = int(slots) * 8192
    sh(f"nohup /content/llama.cpp/build/bin/llama-server -m {gguf} --alias Qwen/Qwen3.8-27B -ngl 99 -fa on "
       f"--cache-type-k q8_0 --cache-type-v q8_0 --reasoning-budget 0 -c {ctx} -np {slots} --host 127.0.0.1 --port 8000 "
       f"> /content/llama.log 2>&1 &")
    for i in range(120):
        out = subprocess.run("curl -s http://127.0.0.1:8000/health", shell=True, capture_output=True, text=True).stdout
        if "ok" in out:
            print("llama-server healthy after", i * 5, "s"); break
        time.sleep(5)
    else:
        sh("tail -30 /content/llama.log", check=False); raise SystemExit("llama-server did not become healthy")
sh("nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv")
