#!/usr/bin/env python3
# End-to-end round-time decomposition for MTP (n=1,2,3,4): dumps per-round
# draft-gen / verify-decode / accept timing (LLAMA_DUMP_MTP_ROUNDS) plus
# verify batch-size histogram, so slowdowns can be attributed by phase and
# by actual verification batch size rather than inferred from kernel
# microbenchmarks (see mtp-batch-invariance-report.md Part III Stage 5).
import json, os, subprocess, sys, time, signal
import urllib.request

ROOT = "/tmp/claude-1000/-home-keiji-llama-cpp/2512da1d-6d4f-4752-a7c6-2c66024f8fd0/scratchpad/mtp_experiment"
SERVER_BIN = "/home/keiji/llama.cpp/build-mtp-test/bin/llama-server"
MODEL = "/media/keiji/data/models/gemma-4-12b-it-Q4_K_M.gguf"
MTP_MODEL = "/media/keiji/data/models/mtp-gemma-4-12b-it-Q8_0.gguf"
PORT = 8097
HOST = "127.0.0.1"
PROMPTS = json.load(open(os.path.join(ROOT, "prompts.json")))
OUT_DIR = os.path.join(ROOT, "round_accounting")
os.makedirs(OUT_DIR, exist_ok=True)

# canonical bit-exact + decode-once env, same as Stage 2/4
BASE_ENV = {
    "GGML_FORCE_FA_NCOLS1": "1",
    "GGML_MMVQ_MAX_BATCH": "16",
    "GGML_MMVQ_FORCE_NWARPS4": "1",
}

def wait_ready(timeout=180):
    url = f"http://{HOST}:{PORT}/health"
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if r.status == 200: return True
        except Exception: pass
        time.sleep(1)
    return False

def start_server(extra_env, extra_args, dump_path, log_path):
    if os.path.exists(dump_path):
        os.remove(dump_path)
    env = os.environ.copy(); env["CUDA_VISIBLE_DEVICES"] = "0"
    env.update(BASE_ENV); env.update(extra_env)
    env["LLAMA_DUMP_MTP_ROUNDS"] = dump_path
    args = [SERVER_BIN, "-m", MODEL, "--host", HOST, "--port", str(PORT),
            "-ngl", "999", "-c", "8192", "--temp", "0", "--no-mmap", "--slots"] + extra_args
    logf = open(log_path, "w")
    proc = subprocess.Popen(args, env=env, stdout=logf, stderr=subprocess.STDOUT)
    if not wait_ready():
        proc.terminate(); raise RuntimeError(f"server failed, see {log_path}")
    return proc

def stop_server(proc):
    proc.send_signal(signal.SIGINT)
    try: proc.wait(timeout=20)
    except subprocess.TimeoutExpired: proc.kill(); proc.wait()

def send_chat(prompt):
    url = f"http://{HOST}:{PORT}/v1/chat/completions"
    payload = {"messages": [{"role": "user", "content": prompt}], "temperature": 0, "top_k": 1,
               "max_tokens": 48, "cache_prompt": False, "seed": 42,
               "chat_template_kwargs": {"enable_thinking": False}}
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read().decode("utf-8"))

def run(config_name, n, decode_once):
    extra_env = {}
    if decode_once:
        extra_env["GGML_MMVQ_Q4K_DECODE_ONCE"] = "1"
    dump_path = os.path.join(OUT_DIR, f"{config_name}_rounds.jsonl")
    log_path = os.path.join(OUT_DIR, f"{config_name}_server.log")
    proc = start_server(extra_env, ["-md", MTP_MODEL, "--spec-type", "draft-mtp", "-ngld", "999",
                                     "--spec-draft-n-max", str(n)], dump_path, log_path)
    rates = []
    try:
        for item in PROMPTS:
            resp = send_chat(item["prompt"])
            rates.append(resp["timings"]["predicted_per_second"])
    finally:
        stop_server(proc)
    avg = sum(rates)/len(rates)
    print(f"[{config_name}] n={n} decode_once={decode_once} avg_tok_s={avg:.2f}", flush=True)
    return avg

if __name__ == "__main__":
    for n in [1, 2, 3, 4]:
        run(f"n{n}_old", n, decode_once=False)
        run(f"n{n}_new", n, decode_once=True)
    print("done")
