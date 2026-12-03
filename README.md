---
title: Pramaan — Proof of Art
emoji: 🧵
colorFrom: blue
colorTo: red
sdk: docker
app_port: 8000
base_path: /studio
hf_oauth: true
pinned: false
models:
  - reflection/Beam-1.0-501B-A23B
tags:
  - beam
  - openenv
  - reinforcement-learning
  - verifiable-rewards
  - benchmark
  - generative-art
  - india
thumbnail: https://huggingface.co/spaces/kshitijthakkar/pramaan-proof-of-art/resolve/main/assets/space-card.png
short_description: "AI drew it. Math checked it. Proof of art you can verify."
suggested_hardware: cpu-basic
---

# Pramaan — Proof of Art

**AI drew it. Math checked it.**

*Proof of art that you can verify.*

<p align="center"><img src="assets/pramaan-mark.png" alt="Pramaan geometric loop mark" width="112"></p>

**Public demo:** [Pramaan on Hugging Face Spaces](https://huggingface.co/spaces/kshitijthakkar/pramaan-proof-of-art).

**Demo music:** Bombay Summer by Shane Ivers, [CC BY 4.0](https://www.silvermansound.com).

**Beam baseline (eval-v2.1):** Beam designs pass every check on the first try 23.6% of the time (17 of 72), and pass all checks within three proposals 65.3% of the time (47 of 72) · 36 states and Union Territories covered.

Pramaan is a generative-art benchmark inspired by Indian geometric craft traditions. Models propose structured PatternDSL designs; an independent deterministic checker evaluates declared rules on a fixed 64×64 raster, returns concrete counterexamples, and produces replayable certificates. The benchmark covers seven grammars, including dot fields, repeat patterns, Sikku Kolam loops, and Jaali lattices.

These designs are mathematical reinterpretations, not artisan-authentic work, ritual guidance, or physical printing guarantees. They do not replace craft practitioners. Ajrakh is practiced in Gujarat, Rajasthan, and Sindh in Pakistan. See [CITATIONS.md](CITATIONS.md) for cultural and technical references.

The project includes a Gradio Space, a sourced traditions registry covering 36 states and Union Territories, a 10-model leaderboard and comparison Arena, and an OpenEnv reinforcement-learning environment. Some examples draw on festival welcome patterns; the wider collection preserves the distinct traditions and communities represented by its sources.

## Examples

### Pramaan demo

![Pramaan demo: replayable geometric designs checked by the verifier](assets/pramaan-demo-v7.gif)

[Watch the demo video](media/pramaan-demo-v7.mp4) · [Poster](media/pramaan-demo-v7-poster.png)

### A replay with a visible counterexample

This Himachal Pradesh Kinnauri replay shows three Beam attempts from one saved benchmark trajectory. The first two fail the symmetry check; the third passes every check. The witness marks identify the pixel mismatch on attempt 1, and the rewards are read from the saved run.

![Three replay-verified Kinnauri attempts, with the first symmetry counterexample marked](assets/kinnauri-proof-replay-strip.png)

Pixel (16, 21) and its mirror (47, 21) differ.

### Beam designs that the checker passed

These gallery examples passed the checker. They are illustrative gallery examples, separate from the benchmark results below.

| | | |
| --- | --- | --- |
| ![Gujarat — Bandhani dot field](assets/beam_g2_gj_bandhani_preview.png)<br>Gujarat — Bandhani | ![Assam — Gamosa border and motif band](assets/beam_g4_as_gamosa_grid_preview.png)<br>Assam — Gamosa | ![Tamil Nadu — Sikku Kolam weave](assets/beam_g6_tn_kolam_sikku_preview.png)<br>Tamil Nadu — Sikku Kolam |
| ![Bihar — Aripana rotational field](assets/beam_g5_br_aripana_rotational_preview.png)<br>Bihar — Aripana | ![Jharkhand — Singhbhum mural bands](assets/beam_g3_jh_singhbhum_bands_preview.png)<br>Jharkhand — Singhbhum mural bands | ![Gujarat — Sidi Saiyyed Jaali lattice](assets/beam_g7_gj_sidi_saiyyed_jaali_preview.png)<br>Gujarat — Sidi Saiyyed Jaali |

## Run locally

```bash
# Windows PowerShell: py -3.12 -m venv .venv
# Activate: .venv\Scripts\Activate.ps1
# macOS/Linux: python3.12 -m venv .venv && source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python app.py
```

The app opens with a checked example and works without model credentials. To enable local Beam generation, copy `.env.example` to `.env` and set `HF_TOKEN`. For the hosted Space, set it in **Settings → Secrets** with Inference Providers access. The token is used server-side; never put it in tracked files or browser inputs. Each worker permits one active generation, queues up to 32 app events, and defaults to a 40-request UTC-day cap including repairs and transient retries. Lower the cap with `PRAMAAN_DAILY_MODEL_CALL_CAP` in Space variables.

Prompts are sent to Hugging Face Inference Providers only when live generation is requested. Private runs are kept in the visitor's session; generated files use temporary worker storage, downloads expire after one hour, and the Gradio file cache is cleaned hourly. Space publishing is off. To share a community result, open a pull request on the community dataset; submissions are replay-audited before a maintainer merges them. Those records remain separate from the official training and benchmark datasets. The built-in example works offline.

## Run the benchmark and submit

- **On the Space:** the Models tab can run a private community evaluation using your provider key. Results remain in your session and are not published from the Space.
- **Locally:** add an entry to `benchmarks/models.json` with a unique `key`, provider, supported `api_style`, `model_id`, HTTPS `base_url`, `api_key_env`, `request_params`, and known `pricing`; place the key only in your local environment. A key such as `my-lab/new-model` is allowed. Then run and package your result:

```bash
uv run --project . python benchmarks/run.py --suite benchmarks/suites/eval-v2.1.jsonl \
  --models benchmarks/models.json --model my-lab/new-model --output benchmarks/results/my-run.jsonl
uv run --project . python -m scripts.pack_submission \
  benchmarks/results/my-run.jsonl benchmarks/results/my-run.zip
```

Sign in to Hugging Face locally with `hf auth login`, then upload the archive as a proposed dataset change. The upload opens a pull request; it does not publish accepted rows until the maintainer audits and merges it:

```bash
uv run --project . python -c "from huggingface_hub import HfApi; HfApi().upload_file(path_or_fileobj='benchmarks/results/my-run.zip', path_in_repo='submissions/my-run.zip', repo_id='kshitijthakkar/pramaan-community-runs', repo_type='dataset', commit_message='Submit replay-audited community run', create_pr=True)"
```

The packer creates a SHA-256 manifest and rejects mismatched suites, duplicate tasks, or credential-bearing data. Community model names are self-reported and unverified; accepted rows remain separate from the official benchmark and training datasets.

## Replay certificates and trajectories

The [examples directory](examples) contains design files, certificates, and saved trajectories for passing, repaired, and deliberately failing patterns. Gallery-only samples are illustrative; they are not benchmark results or training records. Run `python scripts/check_builtin_examples.py` to replay the bundled certificates and trajectories. To inspect the intentionally failing D4 design, run:

```bash
python -m pramaan.verify --design examples/ajrakh_d4_counterexample.pattern.json --certificate examples/ajrakh_d4_counterexample.certificate.json --json
```

Exit code `1` is expected for this fixture because D4 symmetry fails; `certificate_replay.matches` should be `true` when the saved failure report matches fresh replay.

The Space Home page replays the saved Himachal Pradesh Kinnauri geometric-border example. Its proof card shows the checked attempt, witness, reward, design and pixel hashes, validator version, and certificate exclusions so the result can be independently recomputed.

## What is checked

The verifier checks strict PatternDSL v0.1/v0.2 input, a bounded 64×64 canvas, allowlisted geometry, and complexity limits. Depending on grammar, checks include reflection and rotational symmetry, dot clearance, stripe periods, grid quantization, Kolam mirror placement and exact loop counts, Jaali connectivity, hole margins, open fraction, palette, and layer registration. Certificates record canonical design and raster digests and can be recomputed from the saved design.

`EXACT_DISCRETE` means exhaustive checks of this finite raster model. Jaali minimum-web thickness uses a square morphological opening and is labeled `APPROXIMATE`. Raster periodicity does not prove continuous vector tangent or seam continuity. Certificates are unsigned: the verifier recomputes claims, but the JSON itself is not tamper-proof. Pixel checks do not establish print spacing, manufacturing behavior, structural suitability, or cultural authenticity.

The host, not the model, controls palette and constraint profile. Model output is parsed as data; model-authored code and HTML/SVG are never executed or rendered. Download bundles can include the image, PatternDSL, certificate, raw proposals, verifier feedback, full execution trajectory, token counts, timing, and cost evidence. Traces are not training-eligible until consented, reviewed, and replay-validated. Public runs are not silently added to a shared corpus.

## Model benchmark

The published `eval-v2.1` comparison covers 23 model arms on the same 72 frozen task IDs (1,656 model-task records). Every arm uses the deterministic verifier, a 4,096-token output ceiling, and up to three proposals per task. Provider errors count as failed tasks in pass rates. Gemma 4 26B A4B IT had one targeted resume pass after HTTP 503 errors; remaining provider errors are shown below.

| Model | Tasks | Pass@1 | Pass@3 | Provider errors | Rate-card estimate / cap* |
| --- | ---: | ---: | ---: | ---: | ---: |
| Beam | 72/72 | 23.6% | 65.3% | 0 | $0.44 |
| Claude Fable 5.1 | 72/72 | 41.7% | 87.5% | 0 | $20.63 / $22 cap |
| Claude Fable 5.2 | 72/72 | 59.7% | 91.7% | 0 | $11.46 / $22 cap |
| Claude Haiku 5.5 | 72/72 | 22.2% | 54.2% | 0 | $0.32 / $10 cap |
| Claude Opus 5.5 | 72/72 | 8.3% | 90.3% | 0 | $7.42 / $10 cap |
| Claude Sonnet 5.5 | 72/72 | 8.3% | 69.4% | 0 | $3.69 / $10 cap |
| HY4 Flash | 72/72 | 9.7% | 23.6% | 0 | $0.56 / $10 cap |
| Kimi K3.1 Pro | 72/72 | 26.4% | 69.4% | 11 | $2.56 / $10 cap |
| MiniMax M3.1 Flash | 72/72 | 2.8% | 12.5% | 20 | $0.27 / $10 cap |
| DeepSeek V4 Flash | 72/72 | 4.2% | 9.7% | 0 | $0.43 / $10 cap |
| Gemini 3.1 Flash Lite | 72/72 | 18.1% | 29.2% | 1 | Free ($0) |
| Gemini 3.5 Flash Lite | 72/72 | 6.9% | 20.8% | 1 | Free ($0) |
| Gemma 4 26B A4B IT | 72/72 | 1.4% | 5.6% | 55 | Free ($0) |
| GPT-6 Astra | 72/72 | 81.9% | 93.1% | 0 | $7.05 / $10 cap |
| GPT-6 Luna | 72/72 | 2.8% | 12.5% | 0 | $0.15 / $10 cap |
| GPT-6.1 Sol | 72/72 | 79.2% | 91.7% | 0 | $1.51 / $10 cap |
| GPT-6.1 Terra | 72/72 | 52.8% | 79.2% | 0 | $0.96 / $10 cap |
| Inkling 2 Mini | 72/72 | 2.8% | 16.7% | 0 | $0.25 / $2 cap |
| Mistral Large 4 | 72/72 | 8.3% | 23.6% | 12 | $3.22 / $10 cap |
| Mistral Medium Latest | 72/72 | 0.0% | 6.9% | 1 | $2.69 / $10 cap |
| Mistral Small 2603 | 72/72 | 0.0% | 1.4% | 0 | $0.19 / $10 cap |
| Z.ai GLM 5.3 | 72/72 | 0.0% | 0.0% | 2 | $4.45 / $10 cap |
| Z.ai GLM 5.3 Flash | 72/72 | 0.0% | 0.0% | 0 | $0.50 / $10 cap |

Beam's saved first-attempt outcomes were 17 passes, 42 readable designs that broke a rule, and 13 unreadable proposals; 47 of 72 tasks passed within three proposals.

The checker measures declared geometry, not visibility: 78 of 687 accepted PASS@3 designs show less than 2% visible ink across all 23 models (66 are solid colour; 12 contain some ink).

*Mistral amounts include recorded prior probes, earlier attempts, settled rate-card estimates, and outstanding reservations; each model's full history is counted against its own $10 cap. Every Mistral model remained below its cap. Provider invoices were unavailable. The Google free-tier runs used a $0 rate card. Gemma 4 26B A4B IT returned 17 model responses and 55 HTTP 503 errors; its pass rates use all 72 tasks. Gemma 4 31B IT was excluded after repeated provider errors. Results are one observed run, not a confidence claim about future performance.

**Beam baseline:** 23.6% passed on the first proposal; repair accepted 30 of 55 initial failures (54.5%); 65.3% passed within three proposals. [See the 23-model leaderboard in the Space](https://huggingface.co/spaces/kshitijthakkar/pramaan-proof-of-art#/leaderboard).
**Unsatisfiable task:** `py_kolam-as-practised-in-puducherry-easy-35` requests one loop on a 2×2 D2 Kolam grid. Exhaustive enumeration shows that this frozen profile permits either zero or two loops, never one. The prompt stays in the shared benchmark denominator for every model; it has no reference pattern and the paid results were not rerun. The reference dataset contains 71 verified designs for the other tasks.

Third-party model outputs are evaluation data only (`training_eligible=false`). They are not used to train the evaluated models. See the [benchmark protocol](docs/benchmark-protocol.md), [trajectory schema and reuse policy](benchmarks/TRAJECTORY_DATASET.md), and the [Hugging Face Evaluation Results documentation](https://huggingface.co/docs/hub/eval-results).

## Development

For local development, install the pinned dependencies and run the checks:

```bash
python -m pytest -q
python scripts/run_local_checks.py
```

The checks use integer-grid raster masks and pinned Pillow drawing conventions; results are not proofs about continuous or manufactured objects.

## Published resources

- [Live Space](https://huggingface.co/spaces/kshitijthakkar/pramaan-proof-of-art) for the interactive studio and model comparison.
- [GitHub repository](https://github.com/Mandark-droid/Proof-of-Art) with the verifier, evaluation protocol, and client code.
- [Pramaan Collection](https://huggingface.co/collections/kshitijthakkar/pramaan-proof-of-art) with the Space and public datasets.
- [Evaluation dataset](https://huggingface.co/datasets/kshitijthakkar/pramaan-proof-of-art-eval-v2.1) with model results, replayable trajectories, leaderboard rows, and references.
- [Training dataset](https://huggingface.co/datasets/kshitijthakkar/pramaan-proof-of-art-train-v1) with SFT, repair, preference, and trajectory exports. This is the published `train-v1` snapshot; the corrected `train-v1.2` briefs have not yet been evaluated or exported as training records.
- [OpenEnv dataset](https://huggingface.co/datasets/kshitijthakkar/pramaan-proof-of-art-openenv) with separate training and evaluation transition splits.

The Space, source repository, benchmark results, training export, and RL transitions are published as distinct artifacts. The published training snapshot does not grow automatically when someone runs a model; private run traces remain private unless a contributor submits a dataset pull request and it is audited and merged.
## RL environment

The same Docker Space serves the Studio at [`/studio`](https://kshitijthakkar-pramaan-proof-of-art.hf.space/studio/) and the OpenEnv playground at [`/web`](https://kshitijthakkar-pramaan-proof-of-art.hf.space/web/). The environment uses no model credentials; each action is parsed and checked by the deterministic verifier. Its reward bands are:

| Reward | Meaning |
| --- | --- |
| `0` | Unreadable or rejected input, including an invalid verifier report. |
| `0.2` to under `0.8` | Readable design that passes some, but not all, hard checks. |
| `1.0` | Every hard check passes; the environment returns a replayable certificate. |

The reward measures declared geometric checks; it does not test whether the rendered design has visible ink. The `/web` playground includes Beam's saved Himachal Kinnauri symmetry failure and witness.

```python
import json
from pathlib import Path

from pramaan_env import PramaanAction
from pramaan_env.server.environment import PramaanEnvironment

task_id = "hp_kinnauri-shawl-geometric-border-easy-8"
row = next(
    json.loads(line)
    for line in Path("benchmarks/results/eval-v2.1-beam-20261030.jsonl").read_text().splitlines()
    if json.loads(line).get("prompt_id") == task_id
)
first = next(attempt["candidate"] for attempt in row["attempts"] if attempt["index"] == 1)
third = next(attempt["candidate"] for attempt in row["attempts"] if attempt["index"] == 3)

for candidate in (first, third):  # replay saved attempts 1 and 3 in fresh episodes
    env = PramaanEnvironment()
    env.reset(task_id=task_id, suite="eval-v2.1")
    result = env.step(PramaanAction(pattern_json=json.dumps(candidate)))
    print(result.reward)  # 0.725, then 1.0
```

The Kinnauri snippet replays held-out examples for demonstration; the held-out eval suite is not for training. For training, the tested reward adapter resets a separate `train-v1` episode for each completion. It was tested on saved passing and failing designs plus unreadable input. **No model has been trained on the Pramaan environment yet.** TRL wiring has not been run.

```python
from pramaan_env import PramaanAction
from pramaan_env.server.environment import PramaanEnvironment

def pramaan_reward(completions, task_id, **kwargs):
    rewards = []
    for completion, task in zip(completions, task_id):
        text = completion if isinstance(completion, str) else completion[0]["content"]
        env = PramaanEnvironment()
        env.reset(task_id=task, suite="train-v1")
        rewards.append(env.step(PramaanAction(pattern_json=text)).reward)
    return rewards
```

## Datasets

The [eval-v2.1 dataset](https://huggingface.co/datasets/kshitijthakkar/pramaan-proof-of-art-eval-v2.1) contains the 72-task held-out suite across 36 states and Union Territories, with replay-verified results and accepted previews for 23 models. Third-party benchmark records are evaluation-only and carry `training_eligible=false`.

The published [train-v1 dataset](https://huggingface.co/datasets/kshitijthakkar/pramaan-proof-of-art-train-v1) has four exports: 339 SFT rows, 195 repair rows, 50 preference rows, and 144 trajectories. It is a historical prompt-suite snapshot and is separate from `eval-v2.1`. The corrected `train-v1.2` suite contains 144 sanitized briefs, including the Garo D2 opposite-edge mirror wording, but has not been evaluated or exported as training records.

The [OpenEnv dataset](https://huggingface.co/datasets/kshitijthakkar/pramaan-proof-of-art-openenv) contains role-separated reset/step records, actions, verifier evidence, rewards, and termination metadata in separate training and evaluation splits. See [the trajectory schema and reuse policy](benchmarks/TRAJECTORY_DATASET.md) for roles, provenance, and split rules.

Browse the [public Pramaan — Proof of Art collection](https://huggingface.co/collections/kshitijthakkar/pramaan-proof-of-art) for the Space and published evaluation, training, and OpenEnv datasets.
