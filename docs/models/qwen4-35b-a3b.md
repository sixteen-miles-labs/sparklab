# Qwen4 35B A3B

The Fast / Experimental `qwen4-35b-a3b` recipe runs the text tower of
[Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8/tree/96ea0a8503cae69ab63ba4710bce595e50d2998e)
on one GB10. Use a SparkLab source build containing this recipe.

```bash
sparklab plan qwen4-35b-a3b
sparklab pull qwen4-35b-a3b
sparklab run qwen4-35b-a3b -- --host 127.0.0.1 --port 18764
```

The 60.2 GB download runs directly from safetensors. The planner reserves a
48 GiB runtime budget. Recipe 0.2.0 loads the routed FP8 experts onto the GPU
one layer at a time and releases the checkpoint pages after each copy. The
20B n-gram table stays on disk. No FTW conversion is required.

One request can use 33,024 tokens including the response. A 32,768-token
input leaves 256 tokens for output. Prefill uses chunks of up to 2,048 tokens.

```bash
curl http://127.0.0.1:18764/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen4-35B-A3B-FP8","messages":[{"role":"user","content":"What is 17 times 23?"}],"temperature":0,"max_tokens":64,"chat_template_kwargs":{"enable_thinking":false}}'
```

SparkLab uses the bundled `tokenizer-compat` fast tokenizer and Jinja template
without executing the checkpoint's tokenizer code. Qwen documents possible
control-token ID differences from its reference tokenizer. This profile covers
text only. Vision and speculative decoding remain unqualified.

## GB10 measurements

The [0.2.0 result](../../benchmarks/gb10/results/GB10-QWENFOUR-002.json)
records **27.61 decode tokens/s** and **0.100 s to first content** on a shared
GB10. These are medians across three warm, greedy streams with 35 input and
128 output tokens each and thinking disabled. The first arithmetic request
took 1.17 s to first content. The earlier [0.1.0 offload recipe](../../benchmarks/gb10/results/GB10-QWENFOUR-001.json)
measured 23.47 tokens/s and 0.629 s on the same prompt set. All six visible
responses matched the offload recheck. The runs took place at different times.

A 32,768-token prompt recovered the requested code in 31.39 s. The model also
recalled three codes placed near the beginning, middle and end of separate
32,768-token synthetic ledgers. Each request took about 31.6 s end to end.
It produced typed single and parallel tool calls, used a tool
result in a follow-up, separated streamed reasoning from the final answer,
and passed the four fixed Python clamp cases.

The old offload profile once exceeded a 120-second client timeout under swap
pressure. On the revised loader run, host swap was already in use, but the
Linux swap-out counter stayed flat from launch through the short probes.
The Fast designation describes the intended workload. Release-image
certification and NVMe stall qualification remain open.

## Tool use

Put the task and output format in the initial user message. After executing
the tool, append the assistant tool call and the matching `role: tool` result.
Send that history back with the tool result last.

Two one-hour runs used the same server with one active request, greedy
decoding and thinking disabled. Each turn required one correctly typed
multiply call and an exact numeric response after the result.

| Message order | Correct calls | Exact final replies | Restarts | Host swap-outs |
|---|---:|---:|---:|---:|
| Tool result last | 2,011/2,011 | 2,011/2,011 | 0 | 0 |
| Additional user instruction after result | 1,962/1,962 | 1,888/1,962 | 0 | 0 |

Of the 74 strict failures, 49 had empty visible content. Both message order
and prompt wording changed between runs. The tests cover a narrow arithmetic
workload and do not establish general agent reliability.

## Reproduction

The test host had an older kernel cache. The following command used JIT
compilation with the CUDA 13 toolkit on PATH and disabled expandable segments.

```bash
SPARKLAB_DISABLE_KERNEL_CACHE=1 PYTORCH_ALLOC_CONF=expandable_segments:False \
  sparklab run qwen4-35b-a3b -- --host 127.0.0.1 --port 18764
```

Run the tool loop in a second terminal on the same Linux host.

```bash
python benchmarks/bench_qwen4_agent.py --direct --seconds 3600 > qwen4-agent.jsonl
python benchmarks/bench_qwen4_agent.py --seconds 3600 > qwen4-followup.jsonl
```

The loop sends a tool request followed by a tool result each turn. It checks
the argument types, exact digits and server identity, and samples memory
and swap counters. A mismatch produces a nonzero exit after the run.

## Experimental native MTP

To test speculative decoding with the official FP8 source, append the two
speculation options to the launch command. SparkLab reads the draft tensors
directly from the checkpoint index. An explicit `SPARKLAB_QWEN4_MTP_PATH`
can point to a compatible draft safetensors file or its
`model.safetensors.index.json`.

```bash
sparklab run qwen4-35b-a3b -- --host 127.0.0.1 --port 18764 \
  --speculative-method mtp --speculative-tokens 1
```

[GB10-QWENFOUR-003](../../benchmarks/gb10/results/GB10-QWENFOUR-003.json)
compares one active request on the shared GB10. Each setting used three
short correctness checks, then three 35-input, 128-output greedy streams
with thinking disabled. Speed and time to first token are medians.
Acceptance totals cover the three long streams.

| Draft tokens | Decode tok/s | Warm TTFT | Accepted proposals |
|---:|---:|---:|---:|
| 0 (default) | 27.35 | 102 ms | — |
| 1 | 33.88 | 104 ms | 125/189 |
| 2 | 30.77 | 113 ms | 145/285 |
| 3 | 30.08 | 118 ms | 147/376 |

Every setting answered the three short questions correctly. All nine
speculative long responses differed from their target-only counterparts.
The one-token draft gave the highest throughput in this sample. Leave
speculation disabled when comparing exact greedy outputs. Host swap-outs
increased during testing, which also included checkpoint downloads.

## Four-client agent comparison

A shared GB10 ran the same FP8 target with a 65,792-token window, a
69,632-token shared pool, four active requests and graph sizes up to four.
The three test histories used the same 300 integer pairs, greedy decoding
and thinking off. The server also handled other regression requests during
part of this run.

| Instructions | Exact replies | Failures |
|---|---:|---:|
| Before the call, tool result last | 300/300 | 0 |
| After the tool result | 289/300 | 11 |
| Both before and after | 266/300 | 34 |

Every initial call used the correct typed arguments. The extra user message
sometimes prompted a second tool request. The benchmark never executes it.

A separate client tested the original follow-up with one optional retry.
When an exact-copy check failed, the client kept the original history,
prepended a plain-text instruction and set `tool_choice` to `none`. Of
300 turns, 289 passed immediately, 10 recovered and one still added prose.
The retry client overlapped part of the four-client run. Repeating the 74
previously failing pairs separately gave 71 immediate passes and three
recoveries. These results apply to exact copying where the client already
knows the expected answer. The server performs no automatic retries.

To reproduce the comparison, launch the source recipe with these overrides.
The pool accommodates one full-length input alongside shorter requests.

```bash
sparklab run qwen4-35b-a3b -- --host 127.0.0.1 --port 18764 \
  --cuda-graph-max-bs 4 --max-running-requests 4 \
  --max-seq-len-override 65792 --num-tokens 69632
```

Run each benchmark separately. Both commands exit nonzero if any turn fails.

```bash
python benchmarks/bench_qwen4_agent.py --compare 300
python benchmarks/bench_qwen4_agent.py --retry-final --turns 300
```

On this configuration, three 65,536-token synthetic ledgers returned
their exact release codes in 75.05, 73.85 and 73.92 seconds. Four simultaneous
short requests each repeated their own distinct reference correctly.
The extended suite in `benchmarks/quality/qwen4_regression.py` passed
15/15 cases, including five coding, four reasoning, three recall and
three tool checks. These probes do not qualify the wider settings for
production. The recipe retains its original window and concurrency limits.

### Four full-length requests

A separate FP8 trial increased the shared pool to `--num-tokens 264192`
with the same four-request settings. Four clients submitted independent
65,536-token ledgers together with a 64-token output cap. Each response
returned its own correct code in five tokens. All four completed in
295.55 seconds wall time. The server reported 43.57 GiB afterward.
Host swap-out counters stayed flat across this run. The nearly five-minute
batch time limits the usefulness of this configuration for interactive chat.

## NVFP4 comparison

The [RadixArk checkpoint](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4/tree/b5e5f103d0413640b83981af5b9cb932fd0e6d53)
stores NVFP4 target experts and packed BF16 draft experts. Keep the pinned
source directory available for draft loading after FTW conversion. The
following experiment uses a separate checkpoint and leaves the catalog
recipe unchanged. Set `SRC` to the local source directory and `FTW` to
a new output directory.

```bash
sparklab checkpoint --model "$SRC" --out "$FTW" --moe-backend offload --nvfp4-backend triton
SPARKLAB_QWEN4_MTP_PATH="$SRC/model.safetensors.index.json" \
  sparklab serve --model-path "$FTW" --served-model-name RadixArk/Qwen4-35B-A3B-NVFP4 \
  --host 127.0.0.1 --port 18764 --attention-backend qsa \
  --moe-backend offload --moe-storage disk --moe-host-cache-gb 0 \
  --moe-cache-auto --moe-preload-all --nvfp4-backend triton \
  --cuda-graph-max-bs 1 --cache-type radix --page-size 16 --max-running-requests 1 \
  --max-seq-len-override 33024 --num-tokens 33792 --max-prefill-length 2048 \
  --speculative-method mtp --speculative-tokens 1
```

Omit the final pair of speculation options for target-only decoding.
The FTW conversion took 83 seconds and caused substantial memory pressure
on the shared host. Host swap-outs increased during conversion. The
serving figures below measure the server after all requests and exclude
conversion memory.

[GB10-QWENFOUR-004](../../benchmarks/gb10/results/GB10-QWENFOUR-004.json)
uses the same three short checks and three greedy streams as the FP8 sweep.

| Draft tokens | Decode tok/s | Warm TTFT | Server GiB | Accepted proposals |
|---:|---:|---:|---:|---:|
| 0 | 27.57 | 116 ms | 24.07 | — |
| 1 | 32.27 | 127 ms | 25.85 | 112/189 |
| 2 | 32.34 | 133 ms | 25.93 | 139/286 |
| 3 | 28.55 | 140 ms | 25.99 | 148/373 |

All three short checks passed at each depth. None of the nine speculative
long responses exactly matched the corresponding NVFP4 target response.
NVFP4 target-only serving used about 13 GiB less than FP8 target-only.
The throughput difference between one and two drafts was too small to
rank them confidently on three streams. This configuration remains an
experiment outside the catalog.

### Extended quality checks

The repository's `benchmarks/quality/qwen4_regression.py --suite extended`
tests five coding tasks, four reasoning tasks, three tool calls and three
exact-copy requests with repeated filler around a synthetic verification key.
The FP8 target-only run used the four-request settings above. The other
runs used a single request slot.

| Configuration | Total passed | Exact-copy recall |
|---|---:|---:|
| FP8 target only | 15/15 | 3/3 |
| FP8 with one draft token | 15/15 | 3/3 |
| NVFP4 target only | 12/15 | 0/3 |
| NVFP4 with two draft tokens | 13/15 | 1/3 |

The NVFP4 target returned two correct keys with extra formatting and
declined one prompt. With two draft tokens it declined two prompts.
These small samples show an exact-output reliability issue in both NVFP4
runs. They do not isolate the cause or establish general model quality.
