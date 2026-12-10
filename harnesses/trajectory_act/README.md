# Trajectory-Act Harness (Single-Arm & Dual-Arm)

Full-history, embodiment-agnostic `trajectory_act` harness supporting both **dual-arm (RoboDojo)** and **single-arm (LIBERO / MockArm)** embodiments via one isomorphic `act` / `finished` protocol:

- **Tools**:
  - Dual-arm (RoboDojo): `act(left?, right?)` and `finished()`.
  - Single-arm (LIBERO): `act(arm={position?, orientation?, gripper?})` and `finished()`.
  - Targets use absolute world-frame grasp-center `position` in meters, extrinsic XYZ `orientation` divided by $\pi$, and normalized `gripper` in `[0, 1]`.
- **Observation**:
  - Turn-0 `### Goal` header + ordered camera images (JPEG encoded when Pillow is installed, PNG fallback otherwise) + compact 3-decimal `State` JSON keyed identically to the `act` arm keys (`{"left":...,"right":...}` or `{"arm":...}`).
  - By default (`metadata.include_image_resolution: true`), both the system prompt (`### Context`) and every per-camera label explicitly declare the actual sent pixel resolution `WxH` (e.g., `Head camera (640x480): `, `Overhead camera (agentview, 512x512): `, `Left shoulder camera (over_shoulder_left_camera, 640x360): `). Set `metadata.include_image_resolution: false` to omit resolution annotations.
  - RoboDojo keeps the exact 3-camera order/labels (`Head camera`, `Left wrist camera`, `Right wrist camera`) and X5 URDF TCP offset (`0.1501 m`).
  - LIBERO automatically orders overhead before wrist (`Overhead camera (agentview)`, `Wrist camera (robot0_eye_in_hand)`) and uses the adapter's `grasp_site_pose` directly.
- **History**: Keeps all observation images across the episode (no pruning).
- **Partial Updates & Error Recovery**: Omitted `position`/`orientation` holds the action-start TCP value; omitted `gripper` retains the previous gripper command. Invalid JSON, bad targets, multi-tool calls, or unknown tool names raise `ValueError` so `robot-1` feeds back the rejection reason and retries within `sampling.max_consecutive_format_errors` (configured to `20`).
- **Step Budget**: Matches PEAR (`config.metadata.max_control_steps` -> `spec.metadata.pear_max_control_steps` -> default `100`, i.e., `100` on LIBERO and `250` on RoboDojo).

## Image Resolution & CoT Alignment

When onboarding a new benchmark or collecting trajectories for CoT / reasoning distillation, always verify the **effective resolution sent to the model**: strong VLMs infer pixel coordinates `(u, v)` and principal points `(W/2, H/2)` inside `reasoning_content`, so downstream CoT training must match the resolution used during collection (or condition on the explicit `WxH` declared in the system prompt and camera labels).

| Embodiment / Preset | Native Render Resolution | `max_image_dim` | Sent to Model (`WxH`) | Notes |
| :--- | :---: | :---: | :---: | :--- |
| `presets/libero.yaml` | `256×256` / `512×512` | unset (native) | native (`256x256` / `512x512`) | 2 cameras; `thumbnail` never upscales |
| `presets/robodojo.yaml` | `640×480` / `512×512` | unset (native) | native (`640x480` / `512x512`) | 3 cameras |
| `presets/robolab.yaml` | `1280×720` | **`640`** | **`640x360`** | 3 cameras; matches official Astranomy 640px JPEG (~58% fewer image tokens than raw 720p) |

> For any new high-resolution simulator (720p/1080p+), explicitly set `metadata.max_image_dim` in its preset (e.g., `640`) to match your target student vision resolution and avoid silent quadratic token blowup.

## Presets

- `harness.yaml` — Universal entry (`min_arms: 1`); adapts prompt, camera labels, and tool schema automatically from `EmbodimentSpec` (supports RoboDojo, LIBERO, RoboLab, and MockArm).
- `presets/libero.yaml` — Explicit LIBERO single-arm preset (`min_arms: 1, max_arms: 1`, LIBERO camera/direction/auto-end notes).
- `presets/robodojo.yaml` — Explicit RoboDojo dual-arm preset (`min_arms: 2, max_arms: 2`, exact RoboDojo dual-arm prompt & rejection phrasing).
- `presets/robolab.yaml` — Explicit NVIDIA RoboLab (DROID) single-arm preset (`min_arms: 1, max_arms: 1`, DROID 3-camera labels/order, direction & reachable workspace notes, `max_control_steps: 35`, `rot_tol_rad: 0.15`, `gripper_hold_steps: 6`, `report_short_moves: true`, `max_image_dim: 640` matching official 640×360 JPEG input, and auto-end note).

## RoboLab Quickstart (TI-ONE)

- **Image & Quotas**: `pokebot.tencentcloudcr.com/data-infra/harbor-rua-robolab:v1` (`rsg-ps4kmrdf` / `HCC-N50p-72G` / `gpu_hundredths: 20` / `4C` / `24576 MiB`; shared CFS assets auto-mounted at `/mnt/benchmarks/robolab/assets`; full 120-task catalog in `songshuguifish/harbor-rua-robolab`).
- **Recommended Controller**: Works on both native `abs_ik` (default, faster transit on short 20s tasks like `BowlStackingLeftOnRightTask`) and `bounded_dls_ik` (gentler near small/rolling objects like `MarkerInMugTask`).
- **`llm-gateway`**: When using `https://llm-gateway.pokebot.tech/v1`, set `use_previous_response_id: false` and pass your `OPENAI_API_KEY`.
- **Recommended Budget**: `max_turns: 80` (typical RoboLab episodes finish in `9–23` turns).

```yaml
# robolab_trajectory_act_job.yaml
job_name: robolab-trajectory-act-eval
n_attempts: 1
n_concurrent_trials: 5
datasets:
  # Pre-synced RoboLab-120 suite on Prod & Staging CFS (120 tasks; displays real task names in Harbor UI)
  - path: /data/files/_tasks/robolab-120
    # task_names: ["banana-in-bowl-ep00", "rubiks-cube-ep00"]
environment:
  type: tione
  override_cpus: 4
  override_memory_mb: 24576
  kwargs:
    image: pokebot.tencentcloudcr.com/data-infra/harbor-rua-robolab:v1
    resource_group_id: rsg-ps4kmrdf
    gpu_type: HCC-N50p-72G
    gpu_hundredths: 20
    max_runtime_sec: 16200
agents:
  - name: robot-1
    model_name: openai/gpt-6-astra
    base_url: https://llm-gateway.pokebot.tech/v1
    override_timeout_sec: 14400
    env:
      OPENAI_API_KEY: "${OPENAI_API_KEY}"
    kwargs:
      execution_mode: container
      adapter_kwargs:
        action_mode: bounded_dls_ik   # or abs_ik; optional: min_episode_length_s: 60
      base_url: https://llm-gateway.pokebot.tech/v1
      use_previous_response_id: false
      reasoning_effort: medium
      reset_timeout_sec: 600
      max_turns: 140
      harness: harnesses/trajectory_act/presets/robolab.yaml
```
