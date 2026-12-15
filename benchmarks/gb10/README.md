# SparkLab GB10 benchmark evidence

This directory contains compact, reviewable summaries for SparkLab model
recipes. Raw logs and large result streams stay outside the source repository.

- [GB10-QWENFOUR-004](results/GB10-QWENFOUR-004.json) records the RadixArk
  NVFP4 target with packed BF16 drafts. Two draft tokens reached 32.34 tok/s
  at 25.93 GiB of reported server memory.
- [GB10-QWENFOUR-003](results/GB10-QWENFOUR-003.json) compares Qwen4 FP8
  target-only decode with native MTP depths 1–3. The fastest depth reached
  33.88 tok/s. Longer greedy outputs differed at every depth.
- [GB10-QWENFOUR-002](results/GB10-QWENFOUR-002.json) records Qwen4 35B A3B
  with resident FP8 experts, 32K recall and two one-hour tool loops.
  All 2,011 direct turns passed. Adding a user instruction after the tool
  result produced 74 strict reply failures across 1,962 turns.
- `results/GB10-DSV41-OPT-002.json` records the optimized native DeepSeek V4.1
  Flash short probe: 0.969 decode tok/s and 74.387 s warm TTFT, medians of three
  trials after one full-length warmup with 74 input and 128 output tokens. The
  prior `GB10-DSV41-PORTFOLIO-001` result was 0.244 tok/s and 343.131 s TTFT.
- `results/GB10-QWENVISION-001.json` records native image-input integration for
  Qwen3.6-35B-A3B and Qwen3.8-27B: color/order/repeat and API checks pass;
  both models fail the single OCR probe.
- `result.schema.json` defines the versioned summary contract.
- `results/GB10-QWEN38-27B-PORTFOLIO-001.json` reruns the original 96-input/
  128-output short probe on the default RadixArk + FP4 prefill + DFlash2-12 recipe:
  49.52 tok/s and 0.125 s warm TTFT, medians of three trials after one warmup.
  The separate 8K/256 comparison remains in `QWEN38_27B_FAST.md`.
- `results/GB10-DSV4-PREFIX-006.json` records safe replay-free compressor-prefix
  commits and shared verification metadata: 14.02 tok/s over 128 tokens and
  9.96 tok/s over 256 tokens. It also identifies the older first-rejection
  capture bug and records the unselected cost-aware/re-drafting experiments.
- `results/GB10-QWENNVIDIA-003.json` evaluates ideas from MiaAI-Lab's single-Spark
  recipe. Opt-in 65K draft vocabulary improves the math median to 35.28 tok/s
  but regresses Chinese; BF16 recurrent state also loses on the short math probe.
  The default profile and portfolio metrics remain unchanged.
- `results/GB10-QWENNVIDIA-002.json` records the NVIDIA FTW publication and
  accepted-prefix GDN/PLE state commits: 31.97 tok/s, 0.260 s warm TTFT,
  13.9% above its baseline with zero rejection replay; quality remains Experimental.
- `results/GB10-QWENNVIDIA-001.json` compares NVIDIA and Inferact Qwen3.8
  Flash-Next checkpoints: NVIDIA MTP3 reaches 28.08 tok/s versus 30.10 tok/s
  for Inferact on the matched short probe, before the NVIDIA migration and
  accepted-prefix optimization.
- `results/GB10-QWEN38-FP8-PLE-005.json` measures NVFP4 routed experts with a
  50%-smaller FP8 external PLE table.
- `results/GB10-QWEN38-HYBRID-006.json` adds physical FP8 resident projections:
  22.16 tok/s, 3.36 GiB lower server VRAM, exact 128-token output parity, and a
  passing 4096-token-cap W1 smoke gate.
- `results/GB10-DSV4-ADAPTIVE-004.json` records confidence-adaptive DSpark,
  replay-free first-draft rejection commits, residency profiling, true FP8
  window/compressed KV, and packed FP4 Lightning-Indexer storage.
- `results/GB10-DSV4-SMALLM-005.json` records the SM121 small-row FP8/BF16 kernels,
  the 6,550-slot residency and confidence-threshold sweeps, and the selected
  three-trial DSpark5 burst median of 13.15 tok/s. Its 256-token control records
  why target-only remains the sustained/default profile.
- `results/GB10-BASELINE-001.json` records the measured DeepSeek V4 launch baseline.
- `results/GB10-DSV4-SPARSE-001.json` records the optimized DeepSeek V4 route-first
  sparse-prefill probe: 10.28 decode tok/s and 0.604 s warm TTFT, with the baseline
  output hash preserved.
- `results/GB10-DSV4-DSPARK-002.json` records the fused 0731 checkpoint's fixed
  256-token DSpark matrix. The target-only control reached 7.41 tok/s; N=1/3/5/7
  reached 7.07/6.19/5.97/5.16 tok/s, so speculation remains opt-in for the
  single-GB10 disk-offload recipe.
- `results/GB10-DSV4-RESIDENCY-003.json` records the unified-memory residency
  optimization: removing the unused host expert LRU raised target-only decode
  from 7.41 to 8.67 tok/s and DSpark N=1 from 7.07 to 8.27 tok/s.
- `results/GB10-QWEN36-FAST-001.json` records the Qwen3.6 NVFP4 Fast
  performance probe.
- `results/GB10-QWEN36-MTP-003.json` records the native BF16 MTP sweep. Three drafts
  reproduced the target-only output hash and accepted 41/50 proposals, but measured only
  8.57 tok/s versus the 52.63 tok/s control before short-batch kernel optimization.
- `results/GB10-QWEN36-MTP-004.json` records the optimized native MTP path. Width two
  reached 74.42 tok/s versus its matched 45.38 tok/s eager control on the 256-token
  Triton-attention probe, a 64.0% gain and 10.60x the prior width-two implementation.
- `results/GB10-QWEN36-MTP-005.json` records replay-free Qwen3.6 MTP2: a three-trial
  median of 80.55 tok/s and 0.367 s warm TTFT, with exact output-hash parity against
  the fresh eager target-only control on the measured prompt. Broader MTP
  certification remains outstanding.
- `results/GB10-QWEN38-27B-001.json` records the dense Qwen3.8-27B ModelOpt
  NVFP4 result: 8.83 decode tok/s, 0.144 s warm TTFT, exact 64K recall, and
  passing reasoning, tool-call, and coding-agent probes.
- `results/GB10-QWEN38-DFLASH-002.json` records the native DFlash2-8 profile:
  27.28 decode tok/s and 0.162 s warm TTFT across three matched trials, with
  exact target-only output parity.
- `results/GB10-QWEN38-DFLASH-003.json` records the optimized DFlash2-8 profile:
  35.48 decode tok/s and 0.153 s warm TTFT across three trials, with exact
  target-only output parity and zero rejection replays. The profile clears the
  Fast performance thresholds; the remaining certification gates are outstanding.
- `results/GB10-QWEN38-DFLASH-004.json` records immediate drafting after rejection,
  fixed-width verification graphs, and the 4/8/12/16 width sweep. DFlash2-12 reached
  45.88 tok/s on the original 128-token probe; matched 512-token math/coding/prose
  medians reached 59.58/37.51/19.26 tok/s. The short probe preserved target parity;
  complete longer traces can differ with verification grouping.
- `results/GB10-QWEN38-FRONTIER-001.json` records the certified text-only
  Qwen3.8-Flash-Next result for the superseded NVFP4 recipe.
- `results/GB10-QWEN38-FP8-001.json` records the official FP8 recipe's measured
  complete-checkpoint performance probe; it does not pass Frontier admission and predates
  the current Inferact NVFP4 recipe.
- `results/GB10-QWEN38-NVFP4-001.json` records the current Inferact NVFP4 recipe's
  complete-checkpoint performance probe: 12.58 decode tok/s and 0.786 s warm TTFT.
- `results/GB10-QWEN38-NVFP4-OPT-003.json` records the current default concurrent
  profile: 16.84 single-stream decode tok/s, 0.306 s repeated-prompt TTFT, and
  61.79 aggregate tok/s at concurrency four.
- `results/GB10-QWEN38-MTP-007.json` records the optimized native MTP sweep. The selected
  three-draft profile measured 30.67 decode tok/s and 0.258 s warm TTFT, a 55.35%
  improvement over its controlled target-only run; all three selected-profile trials
  reproduced the same 128-token output hash.
- `results/GB10-QWEN38-CONC-009.json` records the native SparkLab batch-eight profile.
  Raising request admission and dense-QSA graph capture from four to eight increased
  concurrency-eight aggregate throughput from 55.64 to 85.72 tok/s and reduced p95
  TTFT from 9.709 to 0.867 seconds.
- `results/GB10-QWEN38-VLLM-008.json` records a separate vLLM QSA optimization on the
  Mia-AiLab NVFP4 checkpoint. Scale-hoisted FP8 KV dequantization and an 8-sequence
  scheduler raised concurrency-eight aggregate decode from 60.16 to 90.52 tok/s and
  reduced p95 TTFT from 13.874 to 1.699 seconds.
- `results/GB10-GLM53-NVFP4-001.json` records the GLM-5.3 Flash NVFP4
  complete-checkpoint probe: 4.46 decode tok/s and 5.760 s warm TTFT. Its corrected
  greedy probe reaches the reference answer; the broader quality gates remain outstanding.
- `results/GB10-GLM53-OPT-006.json` records GLM-5.3 Flash MTP3 with direct KDA state
  commits: a three-trial median of 7.77 tok/s and 6.395 s warm TTFT, 3.4% above the
  fresh MTP3 control. Every trial preserved its output and eliminated rejection replay,
  at an additional 0.55 GiB of device allocation with fixed expert-cache capacity.
- `results/GB10-DSV41-DSPARK-003.json` records the opt-in native DeepSeek V4.1
  DSpark-5 prototype: 1.053 decode tok/s on the fixed 74-input/128-output probe,
  8.6% above the target-only median. Accepted-prefix state commits eliminated all
  rejection replay and both measured trials matched the target-only output hash.
- `results/GB10-KIMI-001.json` records the full Kimi K3 ModelOpt NVFP4 FTW
  capacity experiment with SparkLab's GB10 resident FP8 profile: 0.161 decode tok/s,
  395.405 s warm TTFT, exact 256-token completion, and zero runtime OOM/swap-out.
  Cross-rung greedy determinism and answer correctness are explicitly not established.

The Qwen3.8 recipe version 0.8.0 passes the Frontier performance, context, capability,
and focused quality gates but remains Experimental because its clean-revision 60-minute
endurance gate is outstanding. MTP is an opt-in batch-one greedy profile; its result does
not replace the separate default/concurrent-profile measurements. Historical Qwen3.8
results do not transfer across checkpoint revisions and recipe versions.

A model catalog entry may cite a result ID, but that evidence does not make the
recipe Certified by itself. Tier latency, context, correctness, agent, and
endurance gates must all pass on a release artifact.

Complete-checkpoint tier evidence follows `certification.schema.json` and can be
evaluated without changing catalog state:

```bash
sparklab gate <recipe> <evidence.json> --json
```

Reduced-layer, dummy-weight, or mismatched-recipe evidence is rejected even for
Research admission.

- `results/GB10-QWENVISION-002.json` records native Flash-Next image integration: five short image checks, two sparse-context image checks and four API checks pass; the OCR exact-text check fails.

- `results/GB10-QWENVISIONPERF-001.json` compares Qwen3.6 native vision with vLLM eager target-only and recipe-derived MTP3 profiles. See [method and results](../vision/README.md).
