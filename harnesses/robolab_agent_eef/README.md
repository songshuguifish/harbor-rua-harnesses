# RoboLab Agent-EEF Harness (Astranomy SOTA Direct Control)

Faithful Harbor RUA (`robot-1`) port of **NVIDIA SRL's Astranomy SOTA direct-robot-control policy** (`Agent-EEF` + `gripper_camera_geometry_prompt`, ~74.8% zero-shot on RoboLab-120; source: `NVlabs/RoboLab` `policies/ai_native/common/agent_eef.py`, `policies/ai_native/common/prompts.py`, `policies/ai_native/agentic/session.py`).

## Key Characteristics

- **Single Bounded Control Tool (`execute_eef_target`)**:
  - Single-arm DROID: `execute_eef_target(target={position, quaternion_wxyz, gripper_closed}, steps, reason)`.
  - Multi-arm generalization: `execute_eef_target(targets={<arm>: ...}, steps, reason)`.
  - Holds one complete absolute EEF target for `1–5` control steps at `15 Hz` with no trajectory interpolation (`ChunkAction(space="eef_pose", settle_at_end=False)` on RoboLab, `MoveAction` fallback on move-only embodiments).
  - No model-controlled `finished` action — RoboLab decides task termination natively (recommended `max_turns: 150`).
- **Exact Robotiq `base_link` Flange Coordinates & Geometry Prompt**:
  - Default `harness.yaml` enables `prompt_family: gripper_camera_geometry_prompt` (DROID robot-root frame, Robotiq 2F-85 flange-to-pad linkage table, and nominal 3-camera OpenGL extrinsics/intrinsics).
  - Automatically inverts `RobolabAdapter`'s fingertip `grasp_site_pose` back to Robotiq `base_link` flange `ee_pos / ee_quat` using `spec.devices[0].metadata` (`grasp_site_offset_in_eef_m`, `eef_offset_rot_wxyz`), and maps target flange poses back to `grasp_site_pose` with zero drift.
- **Strict Pre-Step Safety & Error Recovery**:
  - Rejects targets exceeding `0.05 m` translation or `0.35 rad` rotation from the latest measured flange pose, invalid `steps`, non-unit/zero quaternions, or non-boolean gripper values before advancing simulation (`robot-1` feeds back the rejection reason within `max_consecutive_format_errors: 20`).
- **Observations**:
  - Full persistent conversation history (`max_image_turns: null`).
  - Aspect-preserving `640 px` JPEG-85 camera frames (`over_shoulder_left_camera`, `over_shoulder_right_camera`, `wrist_cam`) paired with the exact `agent-eef` JSON `policy` payload (`measured_state`, `geometry_state`, `control`, `feedback` with `Post-chunk measured tracking`).
- **Low-Level Controller Parity (`bounded_dls_ik`)**:
  - Works out-of-the-box with `RobolabAdapter`'s default `abs_ik` mode (`DroidIKActionCfg`).
  - For bit-for-bit parity with NVIDIA's official `DroidJointTargetAdapter` (`damping=0.05`, `0.02 m` translation / `0.1 rad` rotation / `0.05 rad/joint` per-tick caps), set `ROBOLAB_ACTION_MODE=bounded_dls_ik` on the RoboLab simulation container (supported in `harbor-rua-robolab`).

## Presets

- `harness.yaml` — Default SOTA DROID entry (`gripper_camera_geometry_prompt`, auto-falls back to `baseline` on non-DROID embodiments).
- `presets/baseline.yaml` — Geometry-free embodiment-agnostic `baseline` preset (`prompt_family: baseline`).

## Usage

```bash
harbor run --server https://harbor-staging.pokebot.tech \
  -c job.yaml \
  -a robot-1 -m openai/<model> \
  --ak harness=harnesses/robolab_agent_eef/harness.yaml \
  --ak task=BananaInBowlTask \
  --ak seed=0 \
  --ak max_turns=150
```
