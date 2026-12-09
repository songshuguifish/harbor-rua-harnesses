# Trajectory-Act Harness (Single-Arm & Dual-Arm)

Full-history, embodiment-agnostic `trajectory_act` harness supporting both **dual-arm (RoboDojo)** and **single-arm (LIBERO / MockArm)** embodiments via one isomorphic `act` / `finished` protocol:

- **Tools**:
  - Dual-arm (RoboDojo): `act(left?, right?)` and `finished()`.
  - Single-arm (LIBERO): `act(arm={position?, orientation?, gripper?})` and `finished()`.
  - Targets use absolute world-frame grasp-center `position` in meters, extrinsic XYZ `orientation` divided by $\pi$, and normalized `gripper` in `[0, 1]`.
- **Observation**:
  - Turn-0 `### Goal` header + ordered camera images (JPEG encoded when Pillow is installed, PNG fallback otherwise) + compact 3-decimal `State` JSON keyed identically to the `act` arm keys (`{"left":...,"right":...}` or `{"arm":...}`).
  - RoboDojo keeps the exact 3-camera order/labels (`Head camera: `, `Left wrist camera: `, `Right wrist camera: `) and X5 URDF TCP offset (`0.1501 m`).
  - LIBERO automatically orders overhead before wrist (`Overhead camera (agentview): `, `Wrist camera (robot0_eye_in_hand): `) and uses the adapter's `grasp_site_pose` directly.
- **History**: Keeps all observation images across the episode (no pruning).
- **Partial Updates & Error Recovery**: Omitted `position`/`orientation` holds the action-start TCP value; omitted `gripper` retains the previous gripper command. Invalid JSON, bad targets, multi-tool calls, or unknown tool names raise `ValueError` so `robot-1` feeds back the rejection reason and retries within `sampling.max_consecutive_format_errors` (configured to `20`).
- **Step Budget**: Matches PEAR (`config.metadata.max_control_steps` -> `spec.metadata.pear_max_control_steps` -> default `100`, i.e., `100` on LIBERO and `250` on RoboDojo).

## Presets

- `harness.yaml` — Universal entry (`min_arms: 1`); adapts prompt, camera labels, and tool schema automatically from `EmbodimentSpec` (supports RoboDojo, LIBERO, RoboLab, and MockArm).
- `presets/libero.yaml` — Explicit LIBERO single-arm preset (`min_arms: 1, max_arms: 1`, LIBERO camera/direction/auto-end notes).
- `presets/robodojo.yaml` — Explicit RoboDojo dual-arm preset (`min_arms: 2, max_arms: 2`, exact RoboDojo dual-arm prompt & rejection phrasing).
- `presets/robolab.yaml` — Explicit NVIDIA RoboLab (DROID) single-arm preset (`min_arms: 1, max_arms: 1`, DROID 3-camera labels/order, direction & reachable workspace notes, `max_control_steps: 35`, `rot_tol_rad: 0.15`, `gripper_hold_steps: 6`, `report_short_moves: true`, and auto-end note).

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
tasks:
  - path: /opt/harbor/tasks/robot-1-eval
environment:
  type: tione
  override_cpus: 4
  override_memory_mb: 24576
  kwargs:
    image: pokebot.tencentcloudcr.com/data-infra/harbor-rua-robolab:v1
    resource_group_id: rsg-ps4kmrdf
    gpu_type: HCC-N50p-72G
    gpu_hundredths: 20
    max_runtime_sec: 2700
agents:
  - name: robot-1
    model_name: openai/gpt-6-astra
    base_url: https://llm-gateway.pokebot.tech/v1
    override_timeout_sec: 2400
    env:
      OPENAI_API_KEY: "${OPENAI_API_KEY}"
    kwargs:
      task: BananaInBowlTask   # e.g. RubiksCubeTask, BowlStackingLeftOnRightTask, ButterAboveRaisinTask, MarkerInMugTask
      seed: 0
      execution_mode: container
      adapter_kwargs:
        action_mode: abs_ik    # or bounded_dls_ik
      base_url: https://llm-gateway.pokebot.tech/v1
      use_previous_response_id: false
      reasoning_effort: medium
      reset_timeout_sec: 300
      max_turns: 80
      harness: harnesses/trajectory_act/presets/robolab.yaml
```
