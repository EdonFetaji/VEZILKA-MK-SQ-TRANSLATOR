# Serving TG-20 with vLLM (one A100)

```bash
pip install vllm
bash serve.sh                       # hosts EdonFetaji/translategemma-mk-sq-tg20 on :8000 (vLLM downloads it)
QUANT=fp8 bash serve.sh             # same, FP8
python client.py --dir mk-sq "Добро утро."
python client.py --dir sq-mk --file in.sq.txt --out out.mk.txt
```

## What makes it fast

**The model** (`export.py`, already applied to the published repo): TG-20 is saved as `Gemma3ForConditionalGeneration`, which carries a SigLIP vision tower and projector (~0.4B params). Translation never uses them.
- The export keeps only the language model, as `Gemma3ForCausalLM`.
- The tensors are copied byte for byte, so the weights are bit-identical. Logits match the original exactly in fp32; in bf16 they differ only by kernel rounding (checked on a tiny Gemma 3).
- What you get from vLLM: a plain decoder, with no multimodal profiling or encoder cache, less memory, a faster start, and more KV cache.
- The shards drop from 24.4 GB to about 23.5 GB.

**The server** (`serve.sh`):

| Flag | Why |
|---|---|
| `--dtype bfloat16` | the trained weights; no quantization by default |
| `--max-model-len 2048` | sentences plus an ~80-token prompt; a short context leaves more KV blocks for concurrent requests |
| `--gpu-memory-utilization 0.92` | a dedicated A100: whatever the weights don't use goes to KV cache, giving more parallel sequences |
| `--max-num-seqs 256` | decode is memory-bandwidth-bound, so batching 256 sequences costs about the same per step as 1 |
| `--max-num-batched-tokens 16384` | big prefill chunks for bulk jobs |
| `--enable-prefix-caching` | the ~70-token instruction is identical per direction, so it's computed once and reused |
| `--generation-config vllm` | ignore the checkpoint's sampling defaults; the client sends greedy |
| CUDA graphs, FlashAttention-2 | vLLM defaults on A100 (Gemma 3's head_dim of 256 is supported) |

**The client** sends token ids, not chat messages. vLLM's chat endpoint drops TranslateGemma's `source_lang_code`/`target_lang_code`. So the client renders the exact training/eval prompt with the model's chat template, decodes greedily with `max_tokens = min(1024, 2·src+32)`, stops at `<end_of_turn>`, and keeps 256 requests in flight. For bulk files, the server's continuous batching gets close to offline throughput.

## Expected speed (A100 80 GB, ~2 TB/s; estimates)

| | bf16 | `QUANT=fp8` |
|---|---|---|
| One request, decode | ~55–70 tok/s (≈0.5 s per sentence) | ~85–110 tok/s |
| 256 concurrent | ~3–5k tok/s (≈100–150 sentences/s) | somewhat higher |

- **A100 40 GB** works the same (24 GB of weights leaves ~12 GB of KV cache); use `MAX_SEQS=128`.
- **`QUANT=fp8`:** the A100 has no FP8 tensor cores, so vLLM runs FP8 *weight-only* through Marlin kernels. Weight bytes halve, which speeds up memory-bound decode.
  - It's the only big lever left for single-request latency, and it's off by default.
  - Turn it on only after FLORES_DEV/GAZ_DEV chrF++ and COMET show no drop against bf16.
- **Speculative decoding (n-gram) isn't used:** mk is Cyrillic and sq is Latin, so the output rarely copies prompt n-grams and acceptance is low.
- **Exact outputs:** vLLM's greedy output can differ from the HF `generate` eval hyps in a few tokens (batch-dependent kernels).
