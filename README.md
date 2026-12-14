# harbor-rua-harnesses

Standalone, paper-faithful **Harbor RUA (`robot-1`)** harness catalog — cleanly decoupled from the core `harbor` and `harbor-rua` repositories and from individual simulator packages (`harbor-rua-libero`, etc.).

## Architecture: 3-Layer Separation + Composable Harnesses

| Layer | Owned By | Complexity | Contents |
| --- | --- | --- | --- |
| **Task** | Benchmark task (`instruction.md`) | O(tasks) | Natural-language goal & per-episode seed |
| **Environment / Embodiment** | Simulator adapter (`EmbodimentSpec`) | O(benchmarks) | Devices, cameras, workspace bounds, calibration, and optional pure physical `metadata["environment_prompt"]` |
| **Harness** | **This repository** | O(methods) | Model-facing tool surface / JSON protocol, observation encoding, orientation representation, history policy, runtime deps, and paper prompt |

Because each harness dynamically adapts to `obs.devices`, `spec.arm_names()`, `$arm_names`, `{embodiment_prompt}`, `{robot_api_md}`, and opt-in `{environment_prompt}`, a single harness works across **both single-arm (LIBERO, RoboLab, MockArm) and dual-arm (RoboDojo)** embodiments without per-task branching.

When benchmark presets or per-task tweaks are needed, harnesses compose cleanly via:
- **Static composition (`extends`)**: inherit from a base harness and layer reusable `mixins/` (`system_prompt_append`, tool additions/overrides, `remove_tools`, `runtime` union).
- **Dynamic per-task overrides (`task_overrides`)**: match `task` with `fnmatch` globs (`libero/spatial/*`, etc.) inside `robot-1` at runtime.
- **Declarative container deps (`runtime`)**: declare `check_imports`, `python_packages`, optional `pip_index_url`, and `setup_command`; `robot-1` probes and ensures them before Turn 0 (defaulting to stable China PyPI mirrors: Tsinghua TUNA + Aliyun/Tencent fallback).
- **Zero-dependency persistent Python kernel**: `python_exec` tools with `persistent_kernel: true` run inside `harbor-rua`'s built-in pure-stdlib Unix-socket persistent Python worker — zero Jupyter or third-party kernel dependencies required.

## Available Harnesses

| Harness | Path | Paper / Style | Response Mode | Single-Arm | Dual-Arm | Runtime Deps |
| --- | --- | --- | --- | :---: | :---: | --- |
| **PEAR** | `harnesses/pear/harness.yaml` | `mit-han-lab/pear` (delta cm/rad JSON) | `json_block` | Yes | Yes | None |
| **Code-as-Policies** | `harnesses/code_as_policy/harness.yaml` | HexaShell-style Python cells | `tool_calls` | Yes | Yes | `numpy`, `pillow` (auto-checked) |
| **ZAP** | `harnesses/zap/harness.yaml` | arXiv:2610.35817 (5-tool ZAP deg) | `tool_calls` | Yes | Yes | None |
| **RoboProbe / JustRUA** | `harnesses/roboprobe_justrua/harness.yaml` | RoboProbe L3 + JustRUA (20-step EEF) | `tool_calls` | Yes | Yes | Built-in stdlib kernel |
| **JustRUA (Flat Dual-Arm)** | `harnesses/roboprobe_justrua/dual_arm_flat.yaml` | Paper-exact `left_*` / `right_*` schema | `tool_calls` | No (`min_arms: 2`) | Yes | Built-in stdlib kernel |
| **Direct EEF** | `harnesses/direct_eef/harness.yaml` | Open-RUA pose + B-spline + gripper | `tool_calls` | Yes | Yes | None |
| **Stitched Multi-View** | `harnesses/stitched_multiview/harness.yaml` | User visual & context hooks | `tool_calls` | Yes | Yes | None |
| **Trajectory-Act** | `harnesses/trajectory_act/harness.yaml` | Full-history isomorphic `act`/`finished` | `tool_calls` | Yes | Yes | Optional `pillow` (JPEG) |
| **RoboLab Agent-EEF** | `harnesses/robolab_agent_eef/harness.yaml` | NVIDIA Astranomy SOTA (`execute_eef_target`, 1–5 step hold + DROID geometry) | `tool_calls` | Yes | Yes | Optional `pillow` (JPEG) |
| **RoboEnv Coding** | `harnesses/roboenv_coding/harness.yaml` | Official RoboUniverse-10K (`arXiv:2611.31002`) CLI/SDK-native coding-agent (`codex` / `claude-code`) | `tool_calls` | Yes | Yes | `roboenv` CLI/SDK (`rua_expose_mcp: false`) |

### Reusable Mixins (`mixins/`)

- `mixins/python_scratchpad.yaml` — Adds a persistent `run_python` scratchpad tool (+ `numpy`/`pillow` runtime check) to any tool-calling harness.
- `mixins/stitched_multiview.yaml` — Layers horizontal camera stitching + Turn-0/latest image retention hooks onto any harness.

> Paper-exact benchmark presets live under `harnesses/pear/presets/`, `harnesses/trajectory_act/presets/` (`libero.yaml`, `robodojo.yaml`, `robolab.yaml`, `robouniverse.yaml`), and `harnesses/robolab_agent_eef/presets/` (`baseline.yaml`) using `extends: ../harness.yaml`.

## Usage with Harbor (`robot-1`)

### 1. Zero-Token Local Preview (`rua harness preview`)
Validate rendered system prompt, tool schemas, stitched images, history pruning, and remote portability in 1 second without calling an LLM:

```bash
rua harness preview harnesses/stitched_multiview/harness.yaml \
  --embodiment robodojo \
  --out-dir /tmp/preview_out
```

### 2. Zero-Container Hot-Sim Local Debugging (`rua dev`)
Run a single local episode against an ephemeral Mock adapter or a warm `rua-server` (`--server-url http://127.0.0.1:8765`, e.g. over SSH port-forwarding to a GPU box), then inspect the ATIF trajectory with `harbor view`:

```bash
# Built-in robot-1 runtime
rua dev --harness harnesses/direct_eef/harness.yaml \
  --mixin mixins/stitched_multiview.yaml \
  --model openai/gpt-5.4 \
  --server-url http://127.0.0.1:8765 \
  --task libero_spatial/0 --seed 0

# External MCP agent (codex | claude-code | opencode) over multimodal rua-mcp
rua dev --agent codex \
  --harness harnesses/direct_eef/harness.yaml \
  --mixin mixins/stitched_multiview.yaml \
  --model openai/gpt-5.4 \
  --base-url https://api.highwayapi.ai/openai/v1 \
  --server-url http://127.0.0.1:8765 \
  --task libero_spatial/0 --seed 0
```

### 3. Remote Harbor Server / Production Submission (auto-inline & auto-bundle)
`harbor run --server https://harbor.pokebot.tech` automatically flattens local `harness` / `harness_mixins` (`robot-1`) and `rua_harness` / `rua_harness_mixins` (external MCP agents like `codex`), bundles any referenced local `.py` hooks/helpers into `metadata._harbor_rua_bundle`, and switches `robot-1` to isolated `execution_mode="container"` automatically:

```bash
# robot-1
harbor run --server https://harbor.pokebot.tech \
  -c job.yaml --agent robot-1 --model openai/gpt-5.4 \
  --ak harness=harnesses/direct_eef/harness.yaml \
  --ak harness_mixins=mixins/stitched_multiview.yaml

# External MCP agent (e.g. Codex) on the exact same RUA benchmark tasks
harbor run --server https://harbor.pokebot.tech \
  -c job.yaml --agent codex --model openai/gpt-5.4 \
  --ak skip_install=true \
  --ak rua_harness=harnesses/direct_eef/harness.yaml \
  --ak rua_harness_mixins=mixins/stitched_multiview.yaml
```

You can also explicitly export a self-contained flat JSON/YAML dict (local `.py` hooks are bundled automatically) via `rua harness export` or `scripts/export_inline_harness.py`:

```bash
rua harness export harnesses/direct_eef/harness.yaml \
  --mixin mixins/python_scratchpad.yaml \
  --name direct_eef_with_python
```

## Testing

```bash
pytest tests/ -v
```
