# Qwen4 35B A3B

The experimental `qwen4-35b-a3b` recipe runs the text tower of
[Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/tree/96ea0a8503cae69ab63ba4710bce595e50d2998e)
on one GB10. Use a SparkLab source build containing this recipe.

```bash
sparklab plan qwen4-35b-a3b
sparklab pull qwen4-35b-a3b
sparklab run qwen4-35b-a3b -- --host 127.0.0.1 --port 18764
```

The 60.2 GB download runs directly from safetensors. The planner reserves a
48 GiB runtime budget. The native engine keeps block-FP8 experts in unified
memory, caches 1,024 expert slots on the GPU and reads the 20B n-gram table
by row. The recipe allows one request and 8,192 tokens including the response.

```bash
curl http://127.0.0.1:18764/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen4-35B-A3B-FP8","messages":[{"role":"user","content":"What is 17 times 23?"}],"temperature":0,"max_tokens":64,"chat_template_kwargs":{"enable_thinking":false}}'
```

SparkLab uses the bundled `tokenizer-compat` fast tokenizer and Jinja template
without executing the checkpoint's tokenizer code. Qwen documents possible
control-token ID differences from its reference tokenizer. This profile covers
text only. Vision, tool calls, MTP and long-context behavior are unverified.

## GB10 smoke test

On December 11, 2026, all 33 weight files matched the pinned SHA-256 hashes.
The full 40-layer model answered arithmetic, capital-city and string-reversal
prompts correctly. It also returned 15 for 8 + 7 with default thinking and
recalled a passcode from a 2,284-token prompt.

Three greedy streams with thinking disabled used 35 input and 128 output
tokens each. Median decode speed was **23.47 tokens/s** and median time to
first content was **0.629 s**. The first arithmetic request took 2.27 s to
first content. Other GPU services were active and host swap was already in use.
See the [trial measurements](../../benchmarks/gb10/results/GB10-QWENFOUR-001.json)
for prompts and timing definitions. These checks cover short text generation.

On a December 14 rerun with other services and CPU tests active, the first
request exceeded a 120-second client timeout while several GiB of model memory
were in swap. All five checks passed on retry. Allow extra time for the first
request on a busy host and check swap activity if it stalls.

The test host had an older kernel cache and encountered a CUDA allocation
error on initial startup. To reproduce the successful run with JIT compilation
and the CUDA 13 toolkit on PATH, use the following command after pulling.

```bash
SPARKLAB_DISABLE_KERNEL_CACHE=1 PYTORCH_ALLOC_CONF=expandable_segments:False \
  sparklab run qwen4-35b-a3b -- --host 127.0.0.1 --port 18764
```
