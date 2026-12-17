# llama.cpp vs vLLM on one GPU

One model (Qwen4-35B-A3B), one GPU, the same client and the same prompts for both engines.

Results and discussion: [vLLM vs llama.cpp](https://www.alekseialeinikov.com/en/blog/topics/ai/vllm-vs-llama-cpp-speed-quality-benchmark).

What it measures:

1. **Speed** at 1, 4, 8, 16 and 32 clients: total tokens per second, time to first token.
2. **Quality** on a fixed subset of MMLU-Pro, compared question by question.
3. **Long-context recall** with different KV-cache formats.

The two engines do not run the same file well, so formats are paired by size: NVFP4 (vLLM) with
Q4_K_M (llama.cpp). Q8_0 is measured for quality only. That is a comparison of what you would
really deploy, not of identical weights. Speculative decoding (MTP), prefix caching and thinking are off.

## Run

`config.json` is sized for one NVIDIA GPU with 40 GB (A100), 80 GB of RAM and 130 GB of free disk. The
image must contain the CUDA toolkit. `config.96gb.json` adds FP8 for a 96 GB card; it has not been run.

```bash
./setup.sh
.venv/bin/python run.py
.venv/bin/python report.py
```

`run.py` skips setups that already have a result, so it can be restarted. Server logs are in `results/`.
