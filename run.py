#!/usr/bin/env python3
"""Start each server in turn, benchmark it, record memory and power, stop it."""
import argparse, json, os, signal, subprocess, threading, time, urllib.request
from pathlib import Path

import bench

ROOT, CFG = bench.ROOT, bench.CFG
RESULTS = ROOT / "results"
VLLM = ROOT / ".venv" / "bin" / "vllm"
LLAMA = ROOT / "llama.cpp" / "build" / "bin" / "llama-server"


def command(s):
    folder = ROOT / "models" / s["model"]
    if s["engine"] == "vllm":
        return [VLLM, "serve", folder, "--served-model-name", "bench", "--port", CFG["port"],
                "--trust-remote-code", "--max-model-len", CFG["context"], "--max-num-seqs", CFG["slots"],
                "--gpu-memory-utilization", "0.90", "--kv-cache-dtype", s["kv"],
                "--attention-config.indexer_kv_dtype", "bf16",  # fp8 needs a newer GPU than Ampere
                "--no-enable-prefix-caching", "--limit-mm-per-prompt", '{"image":0,"video":0}',
                "--reasoning-parser", "qwen4"]
    gguf = sorted(folder.rglob("*.gguf"))[0]  # first shard; llama.cpp finds the others
    return [LLAMA, "-m", gguf, "--alias", "bench", "--port", CFG["port"], "-ngl", "999", "-fa", "on",
            "--jinja", "-c", s.get("context", CFG["context"]),
            "-np", s.get("slots", CFG["slots"]), "-kvu", "-ctk", s["kv"], "-ctv", s["kv"],
            "--no-cache-prompt", "--cache-ram", "0", "--lazy-mode", "off"]


def gpu():
    out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used,power.draw",
                                   "--format=csv,noheader,nounits", "-i", "0"], text=True)
    return [float(x) for x in out.split(",")]


def wait(proc, minutes=60):
    for _ in range(minutes * 30):
        if proc.poll() is not None:
            raise RuntimeError(f"server exited with code {proc.returncode}, see its log")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{CFG['port']}/health", timeout=2) as r:
                if r.status == 200:
                    return
        except OSError:
            pass
        time.sleep(2)
    raise RuntimeError("server did not become healthy")


def stop(proc):
    if proc.poll() is None:
        os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.wait(60)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
    time.sleep(10)


def run(s):
    out = RESULTS / f"{s['name']}.json"
    if out.exists():
        print("skip", s["name"], "(result exists)")
        return
    out.parent.mkdir(exist_ok=True)
    cmd = [str(c) for c in command(s)]
    print("==", s["name"], "\n  ", " ".join(cmd), flush=True)
    if s["engine"] == "llama":
        # Qwen4 has a large lookup table that llama.cpp reads from disk. vLLM keeps it in RAM, so
        # load the files into the page cache first; otherwise this would measure the disk.
        for f in sorted((ROOT / "models" / s["model"]).rglob("*.gguf")):
            subprocess.run(["cat", str(f)], stdout=subprocess.DEVNULL, check=True)
    samples, done = [], threading.Event()

    def sample():
        while not done.wait(1):
            samples.append(gpu())

    with open(out.with_suffix(".log"), "w") as log:
        t0 = time.time()
        path = os.pathsep.join([str(VLLM.parent), "/usr/local/cuda/bin", os.environ["PATH"]])
        env = {**os.environ, "PATH": path, "VLLM_USE_RUST_FRONTEND": "1", "VLLM_ENGINE_READY_TIMEOUT_S": "3600"}
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, env=env)
        try:
            wait(proc)
            ready = time.time() - t0
            idle = gpu()[0]
            threading.Thread(target=sample, daemon=True).start()
            data = bench.run_all(f"http://127.0.0.1:{CFG['port']}", CFG, s.get("only"))
        finally:
            done.set()
            stop(proc)
    data.update(setup=s, command=cmd, ready_s=ready, vram_loaded_mib=idle,
                vram_peak_mib=max(x[0] for x in samples), power_median_w=sorted(x[1] for x in samples)[len(samples) // 2])
    out.write_text(json.dumps(data, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--quick", action="store_true", help="tiny run of every setup, kept in results-quick/")
    a = ap.parse_args()
    if a.quick:
        bench.make_quick(CFG)
        RESULTS = ROOT / "results-quick"
    failed = []
    for setup in CFG["setups"]:
        if a.only and setup["name"] not in a.only:
            continue
        try:
            run(setup)
        except Exception as e:  # keep the paid GPU busy with the remaining setups
            failed.append(setup["name"])
            print("FAILED", setup["name"], e, flush=True)
    print("failed:", failed or "none")
