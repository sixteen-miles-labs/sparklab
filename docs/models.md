# SparkLab model portfolio

The catalog is a set of versioned **checkpoint + GB10 recipe** entries. A model
family, parameter count, or successful import does not earn a product tier.

Use the catalog as the authoritative machine-readable view:

```bash
sparklab models
sparklab models --role primary
sparklab models --json
```

## Tiers and gates

| Tier | User promise | Required GB10 gate |
|---|---|---|
| Fast | Routine chat, editing, and short agent loops | ≥20 decode tok/s, ≤5 s warm TTFT, ≥32K usable context, no normal-operation NVMe stalls, and a stable 60-minute agent trace |
| Frontier | Hard coding, reasoning, and long agent work | ≥5 decode tok/s, ≤20 s warm TTFT, ≥64K usable context, bounded NVMe traffic, and the same 60-minute stability gate |
| Research | Complete or novel models outside the interactive envelope | Correct full-model output, bounded memory, and no swap growth; no latency promise |

Every tier also requires output correctness, reasoning/tool parsing, a fixed
coding-agent task, and versioned benchmark evidence. Status means:

- **Certified:** every gate for the intended tier passed on the release image.
- **Preview:** end-to-end evidence exists but at least one product gate remains.
- **Experimental:** engineering evaluation only; no usability promise.

## Current recipes

| Model | Parameter | Quantization | Recipe | Status | tok/s | TTFT(s) |
|---|---|---|---|---|---:|---:|
| **Fast — routine chat, editing, and short agent loops** |  |  |  |  |  |  |
| [Qwen3.6-35B-A3B](https://huggingface.co/nvidia/Qwen3.6-35B-A3B-NVFP4) | 35B total / 3B active | NVFP4 · Marlin + MTP4 container | `qwen3.6-35b-a3b` | Preview | 112.08 | 1.436 |
| [Qwen3.8-27B](https://huggingface.co/RadixArk/Qwen3.8-27B-NVFP4) | 27B dense | NVFP4 · FP4 prefill + DFlash2-12 (greedy) | `qwen3.8-27b` | Experimental | 49.52 | 0.125 |
| [Qwen4 35B A3B](models/qwen4-35b-a3b.md) | 35B LM + 20B n-gram / 3B active | FP8 · resident experts | `qwen4-35b-a3b` | Experimental | 27.61 | 0.100 |
| **Frontier — hard coding, reasoning, and long agent work** |  |  |  |  |  |  |
| [Qwen3.8-Flash-Next](https://huggingface.co/oakmindai/Qwen3.8-Flash-Next-NVFP4-FTW) | 125B LM + 55B auxiliary / 6B active | NVFP4 · FTW + optional MTP3 | `qwen3.8-flash-next` | Experimental | 31.97 | 0.260 |
| [DeepSeek V4 Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731) | 284B total / 13B active | DS-FP4 · FTW + optional DSpark5 | `deepseek-v4` | Preview | 14.02 | 0.515 |
| [GLM-5.3 Flash](https://huggingface.co/oakmindai/GLM-5.3-Flash-NVFP4-FTW) | 320B total / 18B active | NVFP4 + KDA FP8 · FTW + optional MTP3 | `glm-5.3-flash` | Experimental | 7.77 | 6.395 |
| **Research — complete or novel models outside the interactive envelope** |  |  |  |  |  |  |
| [DiffusionGemma 26B A4B](models/diffusiongemma-26b-a4b.md) | 26B total / 4B active | NVFP4 · vLLM block diffusion | `diffusiongemma-26b-a4b` | Experimental | — | — |
| [Inkling 2 Mini](models/inkling-2-mini.md) | 26.4B total / 5.4B effective active | NVFP4 / MXFP8 · vLLM looped MoE | `inkling-2-mini` | Experimental | — | — |
| [DeepSeek V4.1 Flash](https://huggingface.co/oakmindai/DeepSeek-V4.1-Flash-FTW) | 552B total / 8–16B active | MXFP4 / MXFP8 · disk streaming + optional DSpark5 | `deepseek-v4.1-flash` | Experimental | 1.05 | 76.329 |
| [DeepSeek V4.1 Flash 1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017) | 552B total / 8–16B active | MXFP4 / MXFP8 · native disk streaming | `deepseek-v4.1-flash-1017` | Experimental | — | — |
| [GLM-5.3](https://huggingface.co/oakmindai/GLM-5.3-NVFP4-FTW) | 753B total / 40B active | NVFP4 + resident FP8 · FTW + optional DFlash2-4 | `glm-5.3` | Experimental fallback | 1.29 | 2.085 |
| [Kimi K3](https://huggingface.co/oakmindai/Kimi-K3-NVFP4-FTW) | 2.8T total / 16 of 896 experts | ModelOpt NVFP4/FP8 · FTW | `kimi-k3` | Experimental | 0.16 | 395.405 |

Model links point to the selected source or published FTW checkpoint. GLM-5.3
and Kimi K3 use pinned prebuilt artifacts with reproducible source-conversion paths.
Qwen3.6 converts its pinned NVIDIA source into a separate Marlin FTW inside its container.
DeepSeek V4.1 Flash uses a byte-preserving Oakmind mirror of the original mixed
MXFP4/MXFP8 checkpoint; its model-owned safetensors path does not use the generic FTW
container. See its [run instructions](models/deepseek-v4.1-flash.md).
The [1017 update](models/deepseek-v4.1-flash-1017.md) has a separately pinned recipe
and uses its updated prompt encoder and grouped attention activation quantization.
Full-checkpoint inference and performance for 1017 are unverified; dashes mean unmeasured.
SparkLab 0.1.3 includes the current Qwen3.8-Flash-Next runtime and checkpoint
support.

Parameter counts come from model publishers, and performance values come from the
evidence attached to each recipe. Certification applies only to that exact checkpoint
and recipe version. Portfolio performance and warm-TTFT columns use the selected
single-stream profile; concurrent-serving results remain in model-specific evidence.

Qwen3.8-27B recipe 0.4.0 uses the original AIME-25 short-prompt probe: 96 input
tokens, 128 output tokens, thinking enabled, temperature 0, one warmup and three
measured trials. The portfolio reports median decode speed and warm TTFT.
The separate 30-request 8K/256 workload averages 27.47 tok/s and 5.432 s TTFT;
these workloads are not interchangeable.

Qwen3.6 recipe 0.6.0 defaults to the Marlin/MTP4 container. The portfolio row uses
the two-repeat 8K-input/256-output C1 mean: 112.08 tok/s and 1.436 s TTFT. A one-hour
zero-swap run passed, but the profile remains Preview because the fixed quality
screen found differences from the previous native target-only reference.

GLM-5.3 Flash's selected opt-in MTP3 profile measured a three-trial median of 7.77 tok/s
and 6.395 s warm TTFT after eliminating rejection replay. All three trials reproduced
the fresh MTP3 baseline's output. Target-only remains the default, with its separate
6.27 tok/s, 5.681 s result; broader certification remains outstanding.

The previous Inferact Qwen3.8-Flash-Next checkpoint measured 85.72 aggregate tok/s
with native target-only batch-eight serving. That concurrency result does not transfer
to the current NVIDIA checkpoint. Its selected MTP3 metric is batch-one.

DiffusionGemma uses an isolated vLLM backend and reports completion throughput including
TTFT in its [benchmark notes](models/diffusiongemma-26b-a4b.md); its block emission does
not supply a comparable autoregressive decode metric for this table.

## Evidence and caveats

| Model | Current result | Evidence |
|---|---|---|
| DiffusionGemma 26B A4B | Isolated vLLM NVFP4: thinking-on 1024-token probe measured 66.29 end-to-end completion tok/s and 4.172 s TTFT. Six cases, 18 measured requests, three API smoke checks; broad quality, context, and endurance gates remain unrun. | [GB10-DIFFUSIONGEMMA-001](../benchmarks/gb10/results/GB10-DIFFUSIONGEMMA-001.json), [run instructions and method](models/diffusiongemma-26b-a4b.md) |
| Qwen3.6-35B-A3B | Default Marlin/MTP4 container: 112.08 tok/s, 28 serving checks and 1,411 requests over one zero-swap hour. Preview with documented quality differences; previous native artifact remains available. | [GB10-QWEN36-MARLIN-001](../benchmarks/gb10/results/GB10-QWEN36-MARLIN-001.json), [qualification](../benchmarks/qwen36_marlin/QUALIFICATION.md) |
| Qwen3.8-27B | Default RadixArk + FP4 prefill + greedy DFlash2-12: 49.52 tok/s and 0.125 s warm TTFT on the original short probe. Three trials produced identical output, which differs from the previous Inferact profile. The broader screen passed 70/74 quality and 29/29 serving checks; full Fast certification remains pending. | [short portfolio probe](../benchmarks/gb10/results/GB10-QWEN38-27B-PORTFOLIO-001.json), [8K comparison and verification](../benchmarks/gb10/QWEN38_27B_FAST.md) |
| Qwen3.8-Flash-Next | NVIDIA MTP3 with accepted-prefix state commits measured 31.97 tok/s and 0.260 s warm TTFT, 13.9% above its baseline with zero rejection replay. Output differs from target-only; prior Inferact certification evidence does not transfer. | [NVIDIA baseline](../benchmarks/gb10/results/GB10-QWENNVIDIA-001.json), [accepted-prefix commits](../benchmarks/gb10/results/GB10-QWENNVIDIA-002.json) |
| DeepSeek V4 Flash | The selected three-trial DSpark5 burst profile reaches 14.02 tok/s with replay-free compressor-prefix commits. This fixes the previous first-rejection carry shortcut; target-only remains the default and full certification is pending. | [GB10-DSV4-PREFIX-006](../benchmarks/gb10/results/GB10-DSV4-PREFIX-006.json) |
| GLM-5.3 Flash | The opt-in MTP3 profile reached a median 7.77 tok/s with no rejection replay, 3.4% above its fresh baseline and identical output across three trials. NVMe sensitivity and the remaining certification gates keep it Experimental. | [target-only](../benchmarks/gb10/results/GB10-GLM53-MHC-003.json), [MTP sweep](../benchmarks/gb10/results/GB10-GLM53-MTP-004.json), [optimized MTP3](../benchmarks/gb10/results/GB10-GLM53-OPT-005.json), [KDA state commits](../benchmarks/gb10/results/GB10-GLM53-OPT-006.json) |
| GLM-5.2 | Below Frontier speed and recorded swap growth, so it remains Experimental. | [Experiment](../exps/exp_glm5_2_gb10.md) |
| GLM-5.3 | Opt-in DFlash2-4 measured 1.29 tok/s and 2.085 s warm TTFT on a 256-token probe, 16.4% faster than the saved same-length target-only baseline. Exact greedy parity and completed-answer quality are unverified. Target-only remains the default; the separate draft has research/evaluation license restrictions. | [DFlash2 and native MTP](../benchmarks/gb10/results/GB10-GLM53-SPEC-003.json), [target-only](../benchmarks/gb10/results/GB10-GLM53-RESEARCH-OPT-002.json) |
| Kimi K3 | Complete-checkpoint serving was measured, but correctness and cross-run determinism are not established. | [GB10-KIMI-001](../benchmarks/gb10/results/GB10-KIMI-001.json) |

## Running a recipe

For structured yes/no, choice, and score decisions, the experimental
[`djev` recipe](models/djev.md) runs DiffusionGemma through a pinned vLLM container.
Its decision latency and request throughput are separate from the chat portfolio
metrics above.

Use the recipe workflow for a validated checkpoint and configuration:

```bash
sparklab plan <recipe> --prepare
sparklab pull <recipe> --prepare
sparklab run <recipe>
```

`--prepare` uses a pinned prebuilt FTW artifact when one is available. Use
`--from-source` to reproduce conversion locally. FTW arranges weights for fast loading;
the recipe defines any precision conversions. Separately quantized artifacts do not
inherit the source recipe's certification.

## FTW and NVMe execution

FTW is SparkLab's self-contained fast-load checkpoint format. It stores model metadata,
resident tensors, and routed-expert banks in indexed shards. Preparation can repack
existing quantized weights or apply recipe-specific conversions, such as resident FP8
storage. Check the exact recipe and artifact fingerprint before reusing a prepared model.

In disk mode (`--moe-storage disk`), the runtime reads routed expert rows from local
NVMe into bounded host staging buffers and a GPU expert cache. Resident weights, expert
caches, KV and recurrent state, and workspaces still need to fit the unified-memory
budget. `--moe-preload-all` instead requires the entire routed-expert bank to fit in
memory. Swap is not counted as usable model capacity.

Use `sparklab plan <recipe> --prepare` to check storage and memory requirements before
downloading. Source conversion may need space for both the source checkpoint and the
prepared artifact; prebuilt FTW downloads avoid that conversion. Disk-backed throughput
and TTFT depend on NVMe performance and expert-cache residency.

SparkLab can load additional uncataloged architectures, but only recipes returned by
`sparklab models` are part of the supported GB10 portfolio. Direct conversion and serving
options are documented in [cli.md](cli.md).
