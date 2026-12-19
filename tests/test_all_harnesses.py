"""Cross-embodiment validation matrix for all standalone harbor-rua harnesses.

Verifies every harness loads cleanly and compiles valid, guard-checked RobotActions
across single-arm (MockArm / LIBERO-like) and dual-arm (RoboDojo-like) embodiments.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from harbor_rua.codecs.orientation import rpy_to_quat
from harbor_rua.contracts import (
    ArmFeedback,
    CameraObservation,
    CameraSpec,
    ChunkAction,
    ControlAction,
    ControlCapabilities,
    DeviceAction,
    DeviceSpec,
    EmbodimentSpec,
    ExecutionReceipt,
    MoveAction,
    PoseSE3,
    ResetParams,
    RobotObservation,
)
from harbor_rua.guards import (
    CompatibilityError,
    check_compatibility,
    validate_robot_action,
)
from harbor_rua.harness import (
    DeclarativeHarnessCompiler,
    FormattedObservation,
    ImagePart,
    TextPart,
    load_harness,
    resolve_harness_dict,
)
from harbor_rua.server.adapters import MockArmAdapter

REPO_ROOT = Path(__file__).resolve().parents[1]
HARNESSES_DIR = REPO_ROOT / "harnesses"
MIXINS_DIR = REPO_ROOT / "mixins"


def _make_robodojo_dual_arm_spec_and_obs() -> tuple[EmbodimentSpec, RobotObservation]:
    """Synthetic dual-arm RoboDojo-like embodiment (left_arm + right_arm)."""
    spec = EmbodimentSpec(
        integration="robodojo",
        embodiment_id="robodojo_bimanual_aloha",
        world_frame="world",
        control_frequency_hz=20.0,
        max_episode_steps=400,
        is_simulated=True,
        devices=[
            DeviceSpec(
                name="left_arm",
                kind="arm",
                control_frame="world",
                grasp_site="left_grip_site",
                workspace_min_m=(-0.5, -0.5, 0.0),
                workspace_max_m=(0.6, 0.5, 1.2),
            ),
            DeviceSpec(
                name="right_arm",
                kind="arm",
                control_frame="world",
                grasp_site="right_grip_site",
                workspace_min_m=(-0.5, -0.5, 0.0),
                workspace_max_m=(0.6, 0.5, 1.2),
            ),
        ],
        cameras=[
            CameraSpec(name="head", role="overhead", width=512, height=512),
            CameraSpec(name="left_wrist", role="wrist", width=512, height=512),
            CameraSpec(name="right_wrist", role="wrist", width=512, height=512),
        ],
        capabilities=ControlCapabilities(
            supported_actions=["move", "chunk", "device", "control"],
            move_spaces=["eef_pose", "joint"],
            chunk_spaces=["joint"],
            supported_clock_modes=["paused", "realtime"],
            pose_solver="native_ik",
            rotation_dof="full",
            gripper_mode="continuous",
        ),
        metadata={
            "gripper_max_width_m": 0.10,
            "environment_prompt": "- head: fixed overhead camera; +x up, +y left.",
        },
    )
    start_q = rpy_to_quat(-1.57, 0.0, 1.57)
    obs = RobotObservation(
        observation_id="obs_dojo_0",
        state_version=0,
        native_steps=0,
        remaining_steps=400,
        ended=False,
        instruction="Pass the cup from the right hand to the left hand.",
        observation_profile="rgb_calibrated",
        devices={
            "left_arm": ArmFeedback(
                grasp_site_pose=PoseSE3(
                    position=(0.25, 0.22, 0.30), quaternion=start_q
                ),
                gripper_measured=1.0,
                gripper_command=1.0,
                metadata={
                    "base_frame_pose": {
                        "x_m": 0.25,
                        "y_m": 0.22,
                        "z_m": 0.30,
                        "roll_rad": -1.57,
                        "pitch_rad": 0.0,
                        "yaw_rad": 1.57,
                    },
                    "gripper_gap_m": 0.10,
                },
            ),
            "right_arm": ArmFeedback(
                grasp_site_pose=PoseSE3(
                    position=(0.25, -0.22, 0.30), quaternion=start_q
                ),
                gripper_measured=0.5,
                gripper_command=0.5,
                metadata={
                    "base_frame_pose": {
                        "x_m": 0.25,
                        "y_m": -0.22,
                        "z_m": 0.30,
                        "roll_rad": -1.57,
                        "pitch_rad": 0.0,
                        "yaw_rad": 1.57,
                    },
                    "gripper_gap_m": 0.05,
                },
            ),
        },
        cameras={
            "head": CameraObservation(
                name="head",
                image_path="/tmp/head.png",
                width=512,
                height=512,
                captured_at_s=0.0,
            ),
            "left_wrist": CameraObservation(
                name="left_wrist",
                image_path="/tmp/left_wrist.png",
                width=512,
                height=512,
                captured_at_s=0.0,
            ),
            "right_wrist": CameraObservation(
                name="right_wrist",
                image_path="/tmp/right_wrist.png",
                width=512,
                height=512,
                captured_at_s=0.0,
            ),
        },
    )
    return spec, obs


def test_pear_universal_handles_both_libero_single_arm_and_robodojo_dual_arm(
    tmp_path: Path,
) -> None:
    pear = load_harness(HARNESSES_DIR / "pear" / "harness.yaml")
    assert isinstance(pear, DeclarativeHarnessCompiler)
    assert pear.response_mode == "json_block"

    # 1. Single-arm (MockArm / LIBERO-like)
    adapter = MockArmAdapter()
    single_obs = adapter.reset(
        ResetParams(task="mock/pick-and-place", seed=0, record_video=False),
        output_dir=tmp_path,
    )
    single_spec = adapter.spec().model_copy(
        update={
            "metadata": {
                "gripper_max_width_m": 0.08,
                "environment_prompt": "- agentview: +x down, +y right.",
            }
        }
    )
    check_compatibility(pear.requirements(), single_spec)
    sys_prompt = pear.render_system_prompt(single_spec)
    assert "- agentview: +x down, +y right." in sys_prompt

    fmt_single = pear.format_observation(single_obs, single_spec)
    assert isinstance(fmt_single, FormattedObservation)
    assert isinstance(fmt_single.parts[0], TextPart)
    single_json = json.loads(fmt_single.parts[0].text)
    assert set(single_json.keys()) == {"arm", "gripper"}

    invs_single = pear.parse_response(
        '```json\n{"arm": {"x": 5, "y": -2, "z": 0, "roll": 0, "pitch": 0, "yaw": 0.1}, "gripper": {"width": -1}}\n```',
        [],
        single_spec,
        state_version=0,
    )
    assert len(invs_single) == 1
    act_single = invs_single[0].directive.action
    assert isinstance(act_single, MoveAction)
    assert set(act_single.arms.keys()) == {"arm"}
    assert act_single.arms["arm"].waypoints[0].gripper == 0.0
    assert validate_robot_action(act_single, single_spec) is None

    # 2. Dual-arm (RoboDojo-like)
    dojo_spec, dojo_obs = _make_robodojo_dual_arm_spec_and_obs()
    check_compatibility(pear.requirements(), dojo_spec)
    assert "- head: fixed overhead camera" in pear.render_system_prompt(dojo_spec)

    fmt_dojo = pear.format_observation(dojo_obs, dojo_spec)
    assert isinstance(fmt_dojo, FormattedObservation)
    assert isinstance(fmt_dojo.parts[0], TextPart)
    dojo_json = json.loads(fmt_dojo.parts[0].text)
    assert set(dojo_json.keys()) == {
        "left_arm",
        "right_arm",
        "left_gripper",
        "right_gripper",
    }
    assert dojo_json["left_gripper"]["width"] == 10.0
    assert dojo_json["right_gripper"]["width"] == 5.0

    invs_dojo = pear.parse_response(
        '```json\n{"left_arm": {"x": 0, "y": 0, "z": 0, "roll": 1.57, "pitch": 0, "yaw": 0}, '
        '"right_arm": {"x": 0, "y": 0, "z": -5, "roll": 0, "pitch": 0, "yaw": 0}, '
        '"left_gripper": {"width": 0}, "right_gripper": {"width": -1}}\n```',
        [],
        dojo_spec,
        state_version=0,
    )
    assert len(invs_dojo) == 1
    act_dojo = invs_dojo[0].directive.action
    assert isinstance(act_dojo, MoveAction)
    assert set(act_dojo.arms.keys()) == {"left_arm", "right_arm"}
    assert act_dojo.arms["left_arm"].waypoints[0].gripper is None
    assert act_dojo.arms["right_arm"].waypoints[0].gripper == 0.0
    assert act_dojo.arms["right_arm"].waypoints[0].pose is not None
    assert act_dojo.arms["right_arm"].waypoints[0].pose.position == pytest.approx(
        (0.0, 0.0, -0.05)
    )
    assert validate_robot_action(act_dojo, dojo_spec) is None


def test_pear_presets_load_and_validate() -> None:
    dojo_spec, dojo_obs = _make_robodojo_dual_arm_spec_and_obs()
    single_spec = MockArmAdapter().spec()

    pear_libero = load_harness(HARNESSES_DIR / "pear" / "presets" / "libero.yaml")
    check_compatibility(pear_libero.requirements(), single_spec)
    assert "+y toward its right" in pear_libero.render_system_prompt(single_spec)

    pear_dojo = load_harness(HARNESSES_DIR / "pear" / "presets" / "robodojo.yaml")
    with pytest.raises(CompatibilityError):
        check_compatibility(pear_dojo.requirements(), single_spec)
    check_compatibility(pear_dojo.requirements(), dojo_spec)
    fmt = pear_dojo.format_observation(dojo_obs, dojo_spec)
    assert isinstance(fmt, FormattedObservation)
    assert isinstance(fmt.parts[0], TextPart)
    assert set(json.loads(fmt.parts[0].text).keys()) == {
        "left_arm",
        "right_arm",
        "left_gripper",
        "right_gripper",
    }


def test_all_other_harnesses_work_on_single_and_dual_arm(tmp_path: Path) -> None:
    adapter = MockArmAdapter()
    single_obs = adapter.reset(
        ResetParams(task="mock/pick-and-place", seed=1, record_video=False),
        output_dir=tmp_path,
    )
    single_spec = adapter.spec()
    dojo_spec, dojo_obs = _make_robodojo_dual_arm_spec_and_obs()

    # Code-as-Policies
    cap = load_harness(HARNESSES_DIR / "code_as_policy" / "harness.yaml")
    for sp in (single_spec, dojo_spec):
        check_compatibility(cap.requirements(), sp)
        assert "Robot Python API" in cap.render_system_prompt(sp)

    # ZAP (no longer over-requires `device`; injects embodiment prompt)
    zap = load_harness(HARNESSES_DIR / "zap" / "harness.yaml")
    pose_only_spec = single_spec.model_copy(
        update={
            "capabilities": single_spec.capabilities.model_copy(
                update={"supported_actions": ["move", "control"]}
            )
        }
    )
    check_compatibility(zap.requirements(), pose_only_spec)
    check_compatibility(zap.requirements(), dojo_spec)
    assert "left_arm" in zap.render_system_prompt(dojo_spec)
    zap_move = zap.compile_call(
        "move_to",
        {
            "arms": {
                "left_arm": {
                    "x": 0.2,
                    "y": 0.2,
                    "z": 0.3,
                    "slot_yaw_deg": 0.0,
                    "tilt_deg": 0.0,
                    "tilt_dir_deg": 0.0,
                }
            }
        },
        dojo_spec,
        state_version=0,
    )
    assert isinstance(zap_move.action, MoveAction)
    assert validate_robot_action(zap_move.action, dojo_spec) is None

    # RoboProbe / JustRUA universal (works on BOTH single-arm `arm` and dual-arm `left_arm`/`right_arm`)
    jr = load_harness(HARNESSES_DIR / "roboprobe_justrua" / "harness.yaml")
    check_compatibility(jr.requirements(), single_spec)
    check_compatibility(jr.requirements(), dojo_spec)
    jr_single = jr.compile_call(
        "move_eef",
        {"arms": {"arm": {"x": 0.2, "y": 0.0, "z": 0.2, "gripper": 0.0}}},
        single_spec,
        state_version=0,
    )
    assert isinstance(jr_single.action, MoveAction)
    assert validate_robot_action(jr_single.action, single_spec) is None

    jr_dual = jr.compile_call(
        "move_eef",
        {
            "arms": {
                "left_arm": {"x": 0.2, "y": 0.2, "z": 0.3},
                "right_arm": {"gripper": 0.0},
            }
        },
        dojo_spec,
        state_version=0,
    )
    assert isinstance(jr_dual.action, MoveAction)
    assert validate_robot_action(jr_dual.action, dojo_spec) is None

    # RoboProbe / JustRUA flat dual-arm variant (rejects single-arm; maps left/right -> left_arm/right_arm)
    jr_flat = load_harness(HARNESSES_DIR / "roboprobe_justrua" / "dual_arm_flat.yaml")
    with pytest.raises(CompatibilityError):
        check_compatibility(jr_flat.requirements(), single_spec)
    check_compatibility(jr_flat.requirements(), dojo_spec)
    jr_flat_act = jr_flat.compile_call(
        "move_eef",
        {
            "left_x": 0.2,
            "left_y": 0.2,
            "left_z": 0.3,
            "right_gripper": 0.0,
        },
        dojo_spec,
        state_version=0,
    )
    assert isinstance(jr_flat_act.action, MoveAction)
    assert set(jr_flat_act.action.arms.keys()) == {"left_arm", "right_arm"}
    assert validate_robot_action(jr_flat_act.action, dojo_spec) is None

    # Direct EEF (valid profiles only, no invalid `fast`)
    direct = load_harness(HARNESSES_DIR / "direct_eef" / "harness.yaml")
    schemas = {
        s["function"]["name"]: s["function"]["parameters"]
        for s in direct.tool_schemas(dojo_spec)
    }
    assert schemas["move_pose"]["properties"]["arm"]["enum"] == [
        "left_arm",
        "right_arm",
    ]
    assert "fast" not in schemas["move_pose"]["properties"]["profile"]["enum"]
    d_traj = direct.compile_call(
        "move_trajectory",
        {
            "arm": "left_arm",
            "points": [[0.2, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0]],
        },
        dojo_spec,
        state_version=0,
    )
    assert isinstance(d_traj.action, MoveAction)
    assert d_traj.action.arms["left_arm"].representation == "bspline_control_points"
    assert validate_robot_action(d_traj.action, dojo_spec) is None

    # Stitched multi-view
    stitched = load_harness(HARNESSES_DIR / "stitched_multiview" / "harness.yaml")
    check_compatibility(stitched.requirements(), single_spec)
    check_compatibility(stitched.requirements(), dojo_spec)
    fmt_stitched = stitched.format_observation(single_obs, single_spec)
    assert isinstance(fmt_stitched, FormattedObservation)
    stitched_act = stitched.compile_call(
        "move_arm",
        {
            "arm": "right_arm",
            "x": 0.2,
            "y": -0.2,
            "z": 0.3,
            "roll": math.degrees(math.pi),
        },
        dojo_spec,
        state_version=0,
    )
    assert isinstance(stitched_act.action, MoveAction)
    assert validate_robot_action(stitched_act.action, dojo_spec) is None


def test_mixins_composition_and_export_inline_script(tmp_path: Path) -> None:
    import subprocess
    import sys

    single_spec = MockArmAdapter().spec()
    dojo_spec, _ = _make_robodojo_dual_arm_spec_and_obs()

    # 1. Compose direct_eef + python_scratchpad + stitched_multiview mixins
    composed_yaml = tmp_path / "composed.yaml"
    composed_yaml.write_text(
        json.dumps(
            {
                "extends": [
                    str(HARNESSES_DIR / "direct_eef" / "harness.yaml"),
                    str(MIXINS_DIR / "python_scratchpad.yaml"),
                    str(MIXINS_DIR / "stitched_multiview.yaml"),
                ],
                "name": "direct_eef_stitched_python",
                "task_overrides": [
                    {
                        "match": "libero/spatial/*",
                        "system_prompt_append": "Focus on spatial relations carefully.",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    composed = load_harness(composed_yaml)
    assert isinstance(composed, DeclarativeHarnessCompiler)
    assert composed.name == "direct_eef_stitched_python"
    tool_names = [t.name for t in composed.config.tools]
    assert "move_pose" in tool_names
    assert "run_python" in tool_names
    assert composed.config.runtime.check_imports == ["numpy", "PIL"]
    assert "PYTHON SCRATCHPAD" in composed.config.system_prompt
    assert "STITCHED MULTI-VIEW" in composed.config.system_prompt
    check_compatibility(composed.requirements(), single_spec)
    check_compatibility(composed.requirements(), dojo_spec)

    # Task override specialization
    specialized = composed.for_task("libero/spatial/0")
    assert "Focus on spatial relations carefully." in specialized.config.system_prompt
    assert composed.for_task("robodojo/cup") is composed

    # 2. Flat inline export script CLI
    out_file = tmp_path / "exported.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "export_inline_harness.py"),
            str(HARNESSES_DIR / "pear" / "presets" / "libero.yaml"),
            "--output",
            str(out_file),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.returncode == 0
    exported = json.loads(out_file.read_text(encoding="utf-8"))
    assert "extends" not in exported
    assert "system_prompt_append" not in exported
    assert exported["name"] == "pear_delta_libero"
    reloaded = load_harness(exported)
    assert "+y toward its right" in reloaded.render_system_prompt(single_spec)

    # 3. Code-as-Policies declares runtime deps
    cap_flat = resolve_harness_dict(HARNESSES_DIR / "code_as_policy" / "harness.yaml")
    assert cap_flat["runtime"]["check_imports"] == ["numpy", "PIL"]
    assert cap_flat["runtime"]["python_packages"] == ["numpy", "pillow"]

    # 4. Every catalog harness & stitched_multiview mixin exports and bundles cleanly for container execution
    from harbor_rua.harness import (
        bundle_local_hooks,
        find_local_file_hooks,
        has_harness_bundle,
        materialize_harness_bundle,
    )

    for yaml_path in sorted(HARNESSES_DIR.rglob("*.yaml")):
        flat = resolve_harness_dict(yaml_path)
        if find_local_file_hooks(flat):
            bundled = bundle_local_hooks(flat, source_root=yaml_path.parent)
            assert has_harness_bundle(bundled)
            mat, base_dir = materialize_harness_bundle(
                bundled,
                tmp_path / f"mat_{yaml_path.parent.name}_{yaml_path.stem}",
            )
            assert load_harness(mat, base_dir=base_dir).name == flat["name"]

    composed_flat = resolve_harness_dict(composed_yaml)
    assert find_local_file_hooks(composed_flat)
    composed_bundled = bundle_local_hooks(composed_flat)
    assert has_harness_bundle(composed_bundled)
    mat_comp, comp_base = materialize_harness_bundle(
        composed_bundled, tmp_path / "mat_composed"
    )
    assert (
        load_harness(mat_comp, base_dir=comp_base).name == "direct_eef_stitched_python"
    )


def test_trajectory_act_robodojo_protocol_partial_hold_and_rejections() -> None:
    single_spec = MockArmAdapter().spec()
    dojo_spec, dojo_obs = _make_robodojo_dual_arm_spec_and_obs()

    traj = load_harness(HARNESSES_DIR / "trajectory_act" / "harness.yaml")
    assert traj.name == "trajectory_act"
    assert traj.response_mode == "tool_calls"
    assert traj.sampling.parallel_tool_calls is False
    assert traj.sampling.max_consecutive_format_errors == 20
    sys_prompt = traj.render_system_prompt(dojo_spec)
    assert "RoboDojo" not in sys_prompt
    assert "### Motion Guidance" in sys_prompt
    assert sys_prompt == traj.__class__().render_system_prompt(dojo_spec)
    # Exact parity with RoboDojo dual-arm prompt + explicit camera resolutions.
    assert "initial head, left wrist and right wrist images" in sys_prompt
    assert (
        "Camera image resolutions (width x height, pixels): "
        "Head camera 512x512, Left wrist camera 512x512, Right wrist camera 512x512."
        in sys_prompt
    )
    assert "forward=+Y, backward=-Y, left=-X, right=+X, up=+Z, down=-Z." in sys_prompt
    assert "At zero orientation the tool's outward axis points along +X." in sys_prompt

    # Verify modal top-down grasp gimbal-lock orientation matches scipy as_euler("xyz") / pi
    top_down_obs = dojo_obs.model_copy(
        update={
            "devices": {
                **dojo_obs.devices,
                "left_arm": dojo_obs.devices["left_arm"].model_copy(
                    update={
                        "grasp_site_pose": PoseSE3(
                            position=(-0.30, 0.05, 0.90),
                            quaternion=(0.5, -0.5, 0.5, 0.5),
                        )
                    }
                ),
            }
        }
    )
    fmt_td = traj.format_observation(top_down_obs, dojo_spec, turn_index=1)
    assert isinstance(fmt_td, FormattedObservation)
    td_state = json.loads(
        [p.text for p in fmt_td.parts if isinstance(p, TextPart)][-1].removeprefix(
            "\nState: "
        )
    )
    assert td_state["left"]["ee_pose"][3:] == [-0.5, 0.5, 0.0]

    # Universal trajectory_act supports both single-arm and dual-arm; robodojo preset enforces 2 arms.
    check_compatibility(traj.requirements(), single_spec)
    check_compatibility(traj.requirements(), dojo_spec)
    traj_dojo_preset = load_harness(
        HARNESSES_DIR / "trajectory_act" / "presets" / "robodojo.yaml"
    )
    with pytest.raises(CompatibilityError):
        check_compatibility(traj_dojo_preset.requirements(), single_spec)
    check_compatibility(traj_dojo_preset.requirements(), dojo_spec)
    assert traj_dojo_preset.render_system_prompt(dojo_spec) == sys_prompt

    # Tool schemas: exact act + finished
    schemas = traj.tool_schemas(dojo_spec)
    assert [s["function"]["name"] for s in schemas] == ["act", "finished"]
    act_props = schemas[0]["function"]["parameters"]["properties"]
    assert set(act_props.keys()) == {"left", "right"}
    assert set(act_props["left"]["properties"].keys()) == {
        "position",
        "orientation",
        "gripper",
    }

    # Turn 0 prefers obs.detailed_instruction > obs.instruction > placeholder instruction.md
    detailed_obs = dojo_obs.model_copy(
        update={
            "detailed_instruction": "Pass the cup.\n\nDetailed steps.\n\n## Failure thresholds\n- Do not lift."
        }
    )
    fmt_detailed = traj.format_observation(
        detailed_obs,
        dojo_spec,
        instruction="Generic task wrapper placeholder.",
        turn_index=0,
    )
    assert isinstance(fmt_detailed, FormattedObservation)
    assert isinstance(fmt_detailed.parts[0], TextPart)
    assert (
        fmt_detailed.parts[0].text
        == "### Goal\nPass the cup.\n\nDetailed steps.\n\n## Failure thresholds\n- Do not lift.\n\n"
    )

    # Turn 0 falls back to obs.instruction over generic instruction.md when detailed_instruction is None
    fmt0 = traj.format_observation(
        dojo_obs,
        dojo_spec,
        instruction="Generic task wrapper placeholder.",
        turn_index=0,
    )
    assert isinstance(fmt0, FormattedObservation)
    assert isinstance(fmt0.parts[0], TextPart)
    assert (
        fmt0.parts[0].text
        == "### Goal\nPass the cup from the right hand to the left hand.\n\n"
    )
    text_parts0 = [p.text for p in fmt0.parts if isinstance(p, TextPart)]
    assert text_parts0[1:4] == [
        "Head camera (512x512): ",
        "Left wrist camera (512x512): ",
        "Right wrist camera (512x512): ",
    ]
    assert text_parts0[-1].startswith("\nState: {")
    parsed_state = json.loads(text_parts0[-1].removeprefix("\nState: "))
    assert set(parsed_state.keys()) == {"left", "right"}
    assert len(parsed_state["left"]["ee_pose"]) == 6
    assert parsed_state["left"]["gripper"] == pytest.approx(1.0)
    assert parsed_state["right"]["gripper"] == pytest.approx(0.5)

    # Turn 1 omits ### Goal
    fmt1 = traj.format_observation(
        dojo_obs,
        dojo_spec,
        instruction="Stack the cups.",
        turn_index=1,
    )
    assert isinstance(fmt1, FormattedObservation)
    assert isinstance(fmt1.parts[0], TextPart)
    assert fmt1.parts[0].text == "Head camera (512x512): "

    # Partial pose hold: left position-only holds orientation; right gripper-only holds pose
    # Note: RoboDojo adapter uses 0.155 m tool offset while trajectory_act uses 0.1501 m URDF center,
    # so PoseAction shifts +0.0049 m along the tool +X axis so the resulting flange matches 0.1501 m exactly.
    from harbor_rua.codecs.orientation import quat_to_rotmat

    invs = traj.parse_response(
        "",
        [
            {
                "id": "call-1",
                "type": "function",
                "function": {
                    "name": "act",
                    "arguments": json.dumps(
                        {
                            "left": {"position": [0.1, 0.2, 0.3]},
                            "right": {"gripper": 0.25},
                        }
                    ),
                },
            }
        ],
        dojo_spec,
        state_version=0,
    )
    assert len(invs) == 1
    act = invs[0].directive.action
    assert isinstance(act, MoveAction)
    assert validate_robot_action(act, dojo_spec) is None
    left_wp = act.arms["left_arm"].waypoints[0]
    right_wp = act.arms["right_arm"].waypoints[0]
    assert left_wp.pose is not None
    rot_left = quat_to_rotmat(dojo_obs.devices["left_arm"].grasp_site_pose.quaternion)
    expected_adapter_pos = tuple(
        c + (0.155 - 0.1501) * rot_left[i][0] for i, c in enumerate((0.1, 0.2, 0.3))
    )
    assert left_wp.pose.position == pytest.approx(expected_adapter_pos, abs=1e-6)
    assert left_wp.pose.quaternion == pytest.approx(
        dojo_obs.devices["left_arm"].grasp_site_pose.quaternion
    )
    assert left_wp.gripper is None
    assert right_wp.pose is None
    assert right_wp.gripper == pytest.approx(0.25)

    # Accepted receipt formats as empty string (no extra prose before observation)
    ok_receipt = ExecutionReceipt(
        request_id=act.request_id, accepted=True, status="reached"
    )
    assert traj.format_tool_result(invs[0], [ok_receipt]) == ""

    # Invalid arguments, multi-tool, and unknown tools raise ValueError for robot-1 retry recovery
    with pytest.raises(ValueError, match="gripper must be between 0 and 1"):
        traj.parse_response(
            "",
            [
                {
                    "id": "call-bad",
                    "type": "function",
                    "function": {
                        "name": "act",
                        "arguments": '{"left":{"gripper":2}}',
                    },
                }
            ],
            dojo_spec,
            state_version=0,
        )
    with pytest.raises(ValueError, match="exactly one act or finished"):
        traj.parse_response(
            "",
            [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "finished", "arguments": "{}"},
                },
                {
                    "id": "c2",
                    "type": "function",
                    "function": {"name": "finished", "arguments": "{}"},
                },
            ],
            dojo_spec,
            state_version=0,
        )
    with pytest.raises(ValueError, match="Expected act targets"):
        traj.parse_response(
            "",
            [
                {
                    "id": "c1",
                    "type": "function",
                    "function": {"name": "bogus", "arguments": "{}"},
                }
            ],
            dojo_spec,
            state_version=0,
        )

    # Server-side rejection receipt formats with upstream rejection prefix
    rej_receipt = ExecutionReceipt(
        request_id=act.request_id,
        accepted=False,
        status="rejected",
        stop_reason="ik failed",
    )
    assert (
        traj.format_tool_result(invs[0], [rej_receipt])
        == "Action rejected; neither arm moved. Error: ik failed"
    )

    # finished({}) compiles to finish control action
    fin_invs = traj.parse_response(
        "",
        [
            {
                "id": "call-fin",
                "type": "function",
                "function": {"name": "finished", "arguments": "{}"},
            }
        ],
        dojo_spec,
        state_version=0,
    )
    assert len(fin_invs) == 1
    assert isinstance(fin_invs[0].directive.action, ControlAction)
    assert fin_invs[0].directive.action.op == "finish"

    # Real RoboDojoAdapter-style robot_root spec: world-frame PoseAction passes validator cleanly
    robot_root_spec = dojo_spec.model_copy(
        update={
            "devices": [
                DeviceSpec(
                    name="left_arm",
                    kind="arm",
                    control_frame="robot_root",
                    grasp_site="left_gripper_tool",
                    workspace_min_m=(-0.10, -0.10, -0.25),
                    workspace_max_m=(0.85, 0.70, 0.65),
                ),
                DeviceSpec(
                    name="right_arm",
                    kind="arm",
                    control_frame="robot_root",
                    grasp_site="right_gripper_tool",
                    workspace_min_m=(-0.10, -0.70, -0.25),
                    workspace_max_m=(0.85, 0.10, 0.65),
                ),
            ]
        }
    )
    rr_dir = traj.compile_call(
        "act",
        {"left": {"position": [-0.25, 0.15, 0.95], "orientation": [0.0, 0.5, 0.25]}},
        robot_root_spec,
        state_version=0,
    )
    assert isinstance(rr_dir.action, MoveAction)
    assert rr_dir.action.arms["left_arm"].frame == "world"
    assert validate_robot_action(rr_dir.action, robot_root_spec) is None


def _make_libero_single_arm_spec_and_obs() -> tuple[EmbodimentSpec, RobotObservation]:
    """Synthetic single-arm LIBERO embodiment matching LiberoAdapter."""
    spec = EmbodimentSpec(
        integration="libero",
        embodiment_id="libero_panda_7dof_osc",
        world_frame="world",
        control_frequency_hz=20.0,
        max_episode_steps=220,
        is_simulated=True,
        devices=[
            DeviceSpec(
                name="arm",
                kind="arm",
                control_frame="world",
                grasp_site="gripper0_grip_site",
                workspace_min_m=(-0.55, -0.55, 0.0),
                workspace_max_m=(0.65, 0.55, 1.40),
            )
        ],
        cameras=[
            CameraSpec(name="agentview", role="overhead", width=512, height=512),
            CameraSpec(name="robot0_eye_in_hand", role="wrist", width=512, height=512),
        ],
        capabilities=ControlCapabilities(
            supported_actions=["move", "chunk", "device", "control"],
            move_spaces=["eef_pose"],
            chunk_spaces=["eef_pose"],
            supported_clock_modes=["paused", "realtime"],
            pose_solver="osc",
            rotation_dof="full",
            gripper_mode="continuous",
        ),
        metadata={
            "gripper_max_width_m": 0.08,
            "environment_prompt": (
                "- agentview: fixed overhead camera; the robot's base is at the top of its image, "
                "+x points toward the bottom of the image and +y toward its right.\n"
                "- robot0_eye_in_hand: camera mounted on the gripper; with the gripper pointing straight down "
                "at yaw 0, +x points toward the top of its image and +y toward its left.\n"
                "- the episode ends automatically as soon as the task goal is satisfied."
            ),
        },
    )
    down_q = rpy_to_quat(math.pi, 0.0, 0.0)
    obs = RobotObservation(
        observation_id="obs_libero_0",
        state_version=0,
        native_steps=0,
        remaining_steps=220,
        ended=False,
        instruction="pick up the black bowl between the plate and the ramekin and place it on the plate",
        observation_profile="rgb_calibrated",
        devices={
            "arm": ArmFeedback(
                grasp_site_pose=PoseSE3(
                    position=(-0.15, 0.02, 1.12), quaternion=down_q
                ),
                gripper_measured=0.95,
                gripper_command=1.0,
                # Include synthetic flange_pose to verify LIBERO never applies RoboDojo's +X X5 shift.
                metadata={
                    "flange_pose": [-0.15, 0.02, 1.22, *down_q],
                    "gripper_gap_m": 0.076,
                },
            )
        },
        cameras={
            # Deliberately reversed dict order to ensure overhead still precedes wrist.
            "robot0_eye_in_hand": CameraObservation(
                name="robot0_eye_in_hand",
                image_path="/tmp/libero_wrist.png",
                width=512,
                height=512,
                captured_at_s=0.0,
            ),
            "agentview": CameraObservation(
                name="agentview",
                image_path="/tmp/libero_agentview.png",
                width=512,
                height=512,
                captured_at_s=0.0,
            ),
        },
    )
    return spec, obs


def test_trajectory_act_libero_single_arm_and_presets() -> None:
    libero_spec, libero_obs = _make_libero_single_arm_spec_and_obs()
    dojo_spec, _ = _make_robodojo_dual_arm_spec_and_obs()

    universal = load_harness(HARNESSES_DIR / "trajectory_act" / "harness.yaml")
    libero_preset = load_harness(
        HARNESSES_DIR / "trajectory_act" / "presets" / "libero.yaml"
    )
    assert libero_preset.name == "trajectory_act_libero"

    # Compatibility: preset enforces single-arm only
    check_compatibility(universal.requirements(), libero_spec)
    check_compatibility(libero_preset.requirements(), libero_spec)
    with pytest.raises(CompatibilityError):
        check_compatibility(libero_preset.requirements(), dojo_spec)

    for compiler in (universal, libero_preset):
        sys_prompt = compiler.render_system_prompt(libero_spec)
        assert "forward=+X" in sys_prompt
        assert "+y toward its right" in sys_prompt
        assert "+y toward its left" in sys_prompt
        assert 'State reports the arm under "arm"' in sys_prompt
        assert "avoid calling finished() prematurely" in sys_prompt
        assert "modest calibration move" in sys_prompt
        assert "forward=+Y" not in sys_prompt
        assert "left and right arms separately" not in sys_prompt
        assert "outward axis points along +X" not in sys_prompt

        # Isomorphic single-arm tool schema: act(arm={position?, orientation?, gripper?}) + finished()
        schemas = compiler.tool_schemas(libero_spec)
        assert [s["function"]["name"] for s in schemas] == ["act", "finished"]
        act_props = schemas[0]["function"]["parameters"]["properties"]
        assert set(act_props.keys()) == {"arm"}
        assert set(act_props["arm"]["properties"].keys()) == {
            "position",
            "orientation",
            "gripper",
        }

        # Turn 0 observation: Goal + ordered overhead/wrist images + isomorphic State JSON
        fmt0 = compiler.format_observation(libero_obs, libero_spec, turn_index=0)
        assert isinstance(fmt0, FormattedObservation)
        text_parts0 = [p.text for p in fmt0.parts if isinstance(p, TextPart)]
        img_parts0 = [p for p in fmt0.parts if isinstance(p, ImagePart)]
        assert text_parts0[0].startswith("### Goal\npick up the black bowl")
        assert text_parts0[1:3] == [
            "Overhead camera (agentview, 512x512): ",
            "Wrist camera (robot0_eye_in_hand, 512x512): ",
        ]
        assert [p.camera_name for p in img_parts0] == [
            "agentview",
            "robot0_eye_in_hand",
        ]
        state0 = json.loads(text_parts0[-1].removeprefix("\nState: "))
        assert set(state0.keys()) == {"arm"}
        # Exact grasp_site_pose (no RoboDojo +X flange shift applied)
        assert state0["arm"]["ee_pose"][:3] == [-0.15, 0.02, 1.12]
        assert state0["arm"]["gripper"] == pytest.approx(0.95)

        # Turn 1 omits Goal
        fmt1 = compiler.format_observation(libero_obs, libero_spec, turn_index=1)
        assert isinstance(fmt1, FormattedObservation)
        assert isinstance(fmt1.parts[0], TextPart)
        assert fmt1.parts[0].text == "Overhead camera (agentview, 512x512): "

        # Partial pose hold: position-only keeps current orientation and exact target position
        invs = compiler.parse_response(
            "",
            [
                {
                    "id": "call-libero-1",
                    "type": "function",
                    "function": {
                        "name": "act",
                        "arguments": json.dumps(
                            {"arm": {"position": [0.05, -0.10, 0.95]}}
                        ),
                    },
                }
            ],
            libero_spec,
            state_version=0,
        )
        assert len(invs) == 1
        act = invs[0].directive.action
        assert isinstance(act, MoveAction)
        assert validate_robot_action(act, libero_spec) is None
        assert set(act.arms.keys()) == {"arm"}
        wp0 = act.arms["arm"].waypoints[0]
        assert wp0.pose is not None
        assert wp0.pose.position == pytest.approx((0.05, -0.10, 0.95))
        assert wp0.pose.quaternion == pytest.approx(
            libero_obs.devices["arm"].grasp_site_pose.quaternion
        )
        assert wp0.gripper is None
        assert act.guard.max_control_steps == 100

        # Gripper-only call emits pose=None
        grip_invs = compiler.parse_response(
            "",
            [
                {
                    "id": "call-libero-2",
                    "type": "function",
                    "function": {
                        "name": "act",
                        "arguments": json.dumps({"arm": {"gripper": 0.0}}),
                    },
                }
            ],
            libero_spec,
            state_version=1,
        )
        grip_act = grip_invs[0].directive.action
        assert isinstance(grip_act, MoveAction)
        assert grip_act.arms["arm"].waypoints[0].pose is None
        assert grip_act.arms["arm"].waypoints[0].gripper == pytest.approx(0.0)
        assert validate_robot_action(grip_act, libero_spec) is None

        # Dual-arm keys are rejected on LIBERO
        with pytest.raises(ValueError, match="act requires arm target"):
            compiler.parse_response(
                "",
                [
                    {
                        "id": "call-bad-arm",
                        "type": "function",
                        "function": {
                            "name": "act",
                            "arguments": json.dumps({"left": {"gripper": 0.0}}),
                        },
                    }
                ],
                libero_spec,
                state_version=1,
            )

        # Single-arm rejection phrasing
        rej_receipt = ExecutionReceipt(
            request_id=act.request_id,
            accepted=False,
            status="rejected",
            stop_reason="workspace_bounds_exceeded",
        )
        assert (
            compiler.format_tool_result(invs[0], [rej_receipt])
            == "Action rejected; arm did not move. Error: workspace_bounds_exceeded"
        )

        # finished() still works
        fin_invs = compiler.parse_response(
            "",
            [
                {
                    "id": "call-libero-fin",
                    "type": "function",
                    "function": {"name": "finished", "arguments": "{}"},
                }
            ],
            libero_spec,
            state_version=1,
        )
        assert isinstance(fin_invs[0].directive.action, ControlAction)
        assert fin_invs[0].directive.action.op == "finish"

    # Preset works even when environment_prompt is absent (e.g. older container or preview)
    bare_libero_spec = libero_spec.model_copy(
        update={"metadata": {"gripper_max_width_m": 0.08}}
    )
    bare_prompt = libero_preset.render_system_prompt(bare_libero_spec)
    assert "+x points toward the bottom of the image" in bare_prompt
    assert "+y toward its left" in bare_prompt


def test_yaml_harnesses_handle_partial_pose_hold_and_malformed_args() -> None:
    dojo_spec, dojo_obs = _make_robodojo_dual_arm_spec_and_obs()
    left_pose = dojo_obs.devices["left_arm"].grasp_site_pose

    # 1. roboprobe_justrua universal
    jr = load_harness(HARNESSES_DIR / "roboprobe_justrua" / "harness.yaml")
    # Stateless partial pose / malformed args raise ValueError (not silent drop)
    with pytest.raises(ValueError):
        jr.compile_call("move_eef", {}, dojo_spec, state_version=0)
    with pytest.raises(ValueError):
        jr.compile_call("move_eef", {"arms": ["bad"]}, dojo_spec, state_version=0)
    with pytest.raises(ValueError, match="requires all three"):
        jr.compile_call(
            "move_eef", {"arms": {"left_arm": {"y": 0.15}}}, dojo_spec, state_version=0
        )
    with pytest.raises(ValueError, match="requires all three"):
        jr.compile_call(
            "move_eef",
            {"arms": {"left_arm": {"x": 0.2, "gripper": 0.5}}},
            dojo_spec,
            state_version=0,
        )
    # After an observation, omitted pose/orientation components hold current state
    jr.format_observation(dojo_obs, dojo_spec)
    jr_y_only = jr.compile_call(
        "move_eef", {"arms": {"left_arm": {"y": 0.15}}}, dojo_spec, state_version=0
    )
    assert isinstance(jr_y_only.action, MoveAction)
    jr_wp = jr_y_only.action.arms["left_arm"].waypoints[0]
    assert jr_wp.pose is not None
    assert jr_wp.pose.position == pytest.approx(
        (left_pose.position[0], 0.15, left_pose.position[2])
    )
    assert jr_wp.pose.quaternion == pytest.approx(left_pose.quaternion)

    # 2. roboprobe_justrua dual_arm_flat
    jr_flat = load_harness(HARNESSES_DIR / "roboprobe_justrua" / "dual_arm_flat.yaml")
    with pytest.raises(ValueError):
        jr_flat.compile_call("move_eef", {}, dojo_spec, state_version=0)
    with pytest.raises(ValueError, match="requires all three"):
        jr_flat.compile_call("move_eef", {"left_y": 0.15}, dojo_spec, state_version=0)
    jr_flat.format_observation(dojo_obs, dojo_spec)
    jr_flat_y = jr_flat.compile_call(
        "move_eef", {"left_y": 0.15}, dojo_spec, state_version=0
    )
    assert isinstance(jr_flat_y.action, MoveAction)
    jr_flat_wp = jr_flat_y.action.arms["left_arm"].waypoints[0]
    assert jr_flat_wp.pose is not None
    assert jr_flat_wp.pose.position == pytest.approx(
        (left_pose.position[0], 0.15, left_pose.position[2])
    )
    assert jr_flat_wp.pose.quaternion == pytest.approx(left_pose.quaternion)

    # 3. direct_eef: absolute mode never silently snaps to identity_quat
    direct = load_harness(HARNESSES_DIR / "direct_eef" / "harness.yaml")
    with pytest.raises(ValueError, match="requires quaternion_wxyz or rpy_rad"):
        direct.compile_call(
            "move_pose",
            {"arm": "left_arm", "position": [0.2, 0.2, 0.3]},
            dojo_spec,
            state_version=0,
        )
    # Delta mode without orientation uses identity_quat (zero rotation delta)
    d_delta = direct.compile_call(
        "move_pose",
        {"arm": "left_arm", "mode": "delta", "position": [0.01, 0.0, 0.0]},
        dojo_spec,
        state_version=0,
    )
    assert isinstance(d_delta.action, MoveAction)
    d_delta_wp = d_delta.action.arms["left_arm"].waypoints[0]
    assert d_delta_wp.pose is not None
    assert d_delta_wp.pose.quaternion == pytest.approx((1.0, 0.0, 0.0, 0.0))
    # Absolute mode after observation holds current quaternion
    direct.format_observation(dojo_obs, dojo_spec)
    d_abs_hold = direct.compile_call(
        "move_pose",
        {"arm": "left_arm", "position": [0.2, 0.2, 0.3]},
        dojo_spec,
        state_version=0,
    )
    assert isinstance(d_abs_hold.action, MoveAction)
    d_abs_wp = d_abs_hold.action.arms["left_arm"].waypoints[0]
    assert d_abs_wp.pose is not None
    assert d_abs_wp.pose.quaternion == pytest.approx(left_pose.quaternion)
    with pytest.raises(ValueError):
        direct.compile_call("move_pose", {"arm": "left_arm"}, dojo_spec)
    with pytest.raises(ValueError):
        direct.compile_call("move_trajectory", {"arm": "left_arm"}, dojo_spec)
    with pytest.raises(ValueError):
        direct.compile_call("set_gripper", {"arm": "left_arm"}, dojo_spec)

    # 4. zap & stitched_multiview: malformed / missing args raise ValueError
    zap = load_harness(HARNESSES_DIR / "zap" / "harness.yaml")
    with pytest.raises(ValueError):
        zap.compile_call("move_to", {"arms": []}, dojo_spec)
    with pytest.raises(ValueError, match="missing required field"):
        zap.compile_call("move_to", {"arms": {"left_arm": {"x": 0.1}}}, dojo_spec)
    with pytest.raises(ValueError):
        zap.compile_call("set_gripper", {"openings": None}, dojo_spec)

    stitched = load_harness(HARNESSES_DIR / "stitched_multiview" / "harness.yaml")
    with pytest.raises(ValueError, match="requires x, y, and z"):
        stitched.compile_call("move_arm", {"arm": "left_arm", "x": 0.2}, dojo_spec)


def _make_robolab_droid_spec_and_obs() -> tuple[EmbodimentSpec, RobotObservation]:
    """Synthetic single-arm NVIDIA RoboLab DROID spec & obs matching RobolabAdapter."""
    from harbor_rua.codecs.orientation import (
        normalize_quaternion,
        quat_multiply,
        quat_rotate_vec,
    )

    eef_offset_rot = (0.5, -0.5, 0.5, -0.5)
    grasp_offset_in_eef = (0.0, 0.0, 0.145)
    # Downward Robotiq base_link flange pose: local +X points downward (-Z)
    flange_pos = (0.45, 0.05, 0.35)
    flange_quat = normalize_quaternion((0.70710678, 0.0, 0.70710678, 0.0))
    eef_quat = normalize_quaternion(quat_multiply(flange_quat, eef_offset_rot))
    offset_world = quat_rotate_vec(eef_quat, grasp_offset_in_eef)
    grasp_pos = (
        flange_pos[0] + offset_world[0],
        flange_pos[1] + offset_world[1],
        flange_pos[2] + offset_world[2],
    )

    spec = EmbodimentSpec(
        integration="robolab",
        embodiment_id="droid_franka_robotiq_2f85",
        world_frame="world",
        control_frequency_hz=15.0,
        max_episode_steps=750,
        is_simulated=True,
        devices=[
            DeviceSpec(
                name="arm",
                kind="arm",
                control_frame="world",
                grasp_site="robotiq_2f85_fingertip_center",
                workspace_min_m=(0.05, -0.75, -0.05),
                workspace_max_m=(0.95, 0.75, 0.95),
                metadata={
                    "robot_model": "Franka Panda + Robotiq 2F-85 (DROID)",
                    "grasp_site_offset_in_eef_m": list(grasp_offset_in_eef),
                    "eef_offset_rot_wxyz": list(eef_offset_rot),
                    "gripper_max_opening_m": 0.085,
                },
            )
        ],
        cameras=[
            CameraSpec(
                name="over_shoulder_left_camera", role="side", width=1280, height=720
            ),
            CameraSpec(
                name="over_shoulder_right_camera", role="side", width=1280, height=720
            ),
            CameraSpec(name="wrist_cam", role="wrist", width=1280, height=720),
        ],
        capabilities=ControlCapabilities(
            supported_actions=["move", "chunk", "device", "control"],
            move_spaces=["eef_pose"],
            chunk_spaces=["eef_pose"],
            supported_clock_modes=["paused", "realtime"],
            pose_solver="dls",
            rotation_dof="full",
            gripper_mode="binary",
        ),
        metadata={
            "benchmark": "NVlabs/RoboLab",
            "environment_prompt": (
                "Single-arm DROID tabletop manipulation setup (Franka Emika Panda 7-DoF arm "
                "with Robotiq 2F-85 parallel-jaw gripper, max opening 8.5 cm)."
            ),
        },
    )
    obs = RobotObservation(
        observation_id="obs_robolab_0",
        state_version=0,
        native_steps=0,
        remaining_steps=750,
        ended=False,
        instruction="Pick up the banana and place it in the bowl",
        observation_profile="rgb_calibrated",
        devices={
            "arm": ArmFeedback(
                grasp_site_pose=PoseSE3(position=grasp_pos, quaternion=eef_quat),
                gripper_measured=1.0,
                gripper_command=1.0,
            )
        },
        cameras={
            "wrist_cam": CameraObservation(
                name="wrist_cam",
                image_path="/tmp/wrist.png",
                width=1280,
                height=720,
                captured_at_s=0.0,
            ),
            "over_shoulder_left_camera": CameraObservation(
                name="over_shoulder_left_camera",
                image_path="/tmp/left.png",
                width=1280,
                height=720,
                captured_at_s=0.0,
            ),
            "over_shoulder_right_camera": CameraObservation(
                name="over_shoulder_right_camera",
                image_path="/tmp/right.png",
                width=1280,
                height=720,
                captured_at_s=0.0,
            ),
        },
    )
    return spec, obs


def test_trajectory_act_robolab_single_arm_and_preset() -> None:
    spec, obs = _make_robolab_droid_spec_and_obs()
    universal = load_harness(HARNESSES_DIR / "trajectory_act" / "harness.yaml")
    preset = load_harness(HARNESSES_DIR / "trajectory_act" / "presets" / "robolab.yaml")
    assert preset.name == "trajectory_act_robolab"

    for compiler in (universal, preset):
        check_compatibility(compiler.requirements(), spec)
        prompt = compiler.render_system_prompt(spec)
        assert "forward=+X" in prompt
        assert "ends automatically" in prompt
        assert "over_shoulder_left_camera" in prompt

        schemas = compiler.tool_schemas(spec)
        assert [s["function"]["name"] for s in schemas] == ["act", "finished"]
        assert set(schemas[0]["function"]["parameters"]["properties"]) == {"arm"}

        formatted = compiler.format_observation(obs, spec, turn_index=0)
        image_order = [
            p.camera_name for p in formatted.parts if isinstance(p, ImagePart)
        ]
        assert image_order == [
            "over_shoulder_left_camera",
            "over_shoulder_right_camera",
            "wrist_cam",
        ]
        # Partial pose hold + gripper close compiles cleanly to valid MoveAction
        directive = compiler.compile_call(
            "act",
            {"arm": {"position": [0.46, 0.05, 0.22], "gripper": 0.0}},
            spec,
            state_version=0,
        )
        assert isinstance(directive.action, MoveAction)
        wp = directive.action.arms["arm"].waypoints[0]
        assert wp.pose is not None
        assert wp.pose.position == pytest.approx((0.46, 0.05, 0.22))
        assert wp.gripper == pytest.approx(0.0)
        validate_robot_action(directive.action, spec)

    # Explicit WxH resolution in system prompt & per-camera labels reflects max_image_dim
    assert (
        "Camera image resolutions (width x height, pixels): "
        "Left shoulder camera (over_shoulder_left_camera) 640x360, "
        "Right shoulder camera (over_shoulder_right_camera) 640x360, "
        "Wrist camera (wrist_cam) 640x360." in preset.render_system_prompt(spec)
    )
    assert "1280x720" in universal.render_system_prompt(spec)
    preset_fmt0 = preset.format_observation(obs, spec, turn_index=0)
    preset_texts0 = [p.text for p in preset_fmt0.parts if isinstance(p, TextPart)]
    assert preset_texts0[1:4] == [
        "Left shoulder camera (over_shoulder_left_camera, 640x360): ",
        "Right shoulder camera (over_shoulder_right_camera, 640x360): ",
        "Wrist camera (wrist_cam, 640x360): ",
    ]
    # Opt-out via include_image_resolution=False omits resolution cleanly
    no_res = load_harness(
        {
            "extends": str(
                HARNESSES_DIR / "trajectory_act" / "presets" / "robolab.yaml"
            ),
            "metadata": {"include_image_resolution": False},
        }
    )
    assert "Camera image resolutions" not in no_res.render_system_prompt(spec)
    no_res_texts = [
        p.text
        for p in no_res.format_observation(obs, spec, turn_index=1).parts
        if isinstance(p, TextPart)
    ]
    assert no_res_texts[:3] == [
        "Left shoulder camera (over_shoulder_left_camera): ",
        "Right shoulder camera (over_shoulder_right_camera): ",
        "Wrist camera (wrist_cam): ",
    ]

    # Preset-specific tuning: cap=35, rot_tol_rad=0.15, 6-step gripper DeviceAction, and short-move note
    move_dir = preset.compile_call(
        "act", {"arm": {"position": [0.46, 0.05, 0.22]}}, spec, state_version=0
    )
    assert isinstance(move_dir.action, MoveAction)
    assert move_dir.action.guard.max_control_steps == 35
    assert move_dir.action.guard.rot_tol_rad == pytest.approx(0.15)
    grip_dir = preset.compile_call(
        "act", {"arm": {"gripper": 0.0}}, spec, state_version=0
    )
    assert isinstance(grip_dir.action, DeviceAction)
    assert grip_dir.action.op == "set_gripper"
    assert grip_dir.action.steps == 6
    assert grip_dir.action.params["opening"] == pytest.approx(0.0)
    validate_robot_action(grip_dir.action, spec)
    short_rcpt = ExecutionReceipt(
        request_id="req_short",
        accepted=True,
        status="short",
        stop_reason="pose_tolerance_not_reached",
        position_error_m={"arm": 0.08},
        rotation_error_rad={"arm": 0.2},
        observation=obs,
    )
    fmt_short = preset.format_observation(obs, spec, receipt=short_rcpt, turn_index=1)
    short_texts = [p.text for p in fmt_short.parts if isinstance(p, TextPart)]
    assert any("stopped early" in t and "pos_err(arm=0.080m)" in t for t in short_texts)


def test_robolab_agent_eef_sota_flange_conversion_bounds_and_chunk_execution() -> None:
    spec, obs = _make_robolab_droid_spec_and_obs()
    harness = load_harness(HARNESSES_DIR / "robolab_agent_eef" / "harness.yaml")
    baseline = load_harness(
        HARNESSES_DIR / "robolab_agent_eef" / "presets" / "baseline.yaml"
    )
    assert harness.name == "robolab_agent_eef"
    assert baseline.name == "robolab_agent_eef_baseline"

    check_compatibility(harness.requirements(), spec)
    check_compatibility(baseline.requirements(), spec)

    sota_prompt = harness.render_system_prompt(spec)
    assert "GRIPPER GEOMETRY" in sota_prompt
    assert "CAMERA CALIBRATION AND TILT" in sota_prompt
    assert "execute_eef_target" in sota_prompt

    base_prompt = baseline.render_system_prompt(spec)
    assert "GRIPPER GEOMETRY" not in base_prompt
    assert "CAMERA CALIBRATION AND TILT" not in base_prompt

    schemas = harness.tool_schemas(spec)
    assert [s["function"]["name"] for s in schemas] == ["execute_eef_target"]
    params = schemas[0]["function"]["parameters"]
    assert set(params["required"]) == {"target", "steps", "reason"}

    formatted = harness.format_observation(obs, spec, turn_index=0)
    image_order = [p.camera_name for p in formatted.parts if isinstance(p, ImagePart)]
    assert image_order == [
        "over_shoulder_left_camera",
        "over_shoulder_right_camera",
        "wrist_cam",
    ]
    payload_text = next(p.text for p in formatted.parts if isinstance(p, TextPart))
    payload = json.loads(payload_text)["policy"]
    assert payload["style"] == "agent-eef"
    assert payload["prompt_family"] == "gripper_camera_geometry_prompt"
    # Verify exact flange inversion back to base_link (0.45, 0.05, 0.35)
    eff = payload["measured_state"]["effectors"]["arm"]
    assert eff["position_m"] == pytest.approx([0.45, 0.05, 0.35], abs=1e-5)
    assert eff["gripper"] == "open"
    geo = payload["measured_state"]["geometry_state"]
    assert geo["ee_pos"] == pytest.approx([0.45, 0.05, 0.35], abs=1e-5)
    assert geo["gripper_pos"] == pytest.approx([0.0], abs=1e-5)

    # Valid bounded target (+0.03 m along +X, close gripper, hold 4 steps) -> ChunkAction
    directive = harness.compile_call(
        "execute_eef_target",
        {
            "target": {
                "position": [0.48, 0.05, 0.35],
                "quaternion_wxyz": geo["ee_quat"],
                "gripper_closed": True,
            },
            "steps": 4,
            "reason": "Move 3 cm forward over banana and close gripper.",
        },
        spec,
        state_version=0,
    )
    assert isinstance(directive.action, ChunkAction)
    assert directive.action.space == "eef_pose"
    assert directive.action.settle_at_end is False
    track = directive.action.arms["arm"]
    assert len(track.steps) == 4
    assert track.grippers == [0.0, 0.0, 0.0, 0.0]
    # Target grasp_site must be shifted by exactly +0.03 m along +X from initial grasp_site
    init_grasp = obs.devices["arm"].grasp_site_pose.position
    assert track.steps[0][:3] == pytest.approx(
        [init_grasp[0] + 0.03, init_grasp[1], init_grasp[2]], abs=1e-5
    )
    validate_robot_action(directive.action, spec)

    # Turn 1 observation after executing 4 steps should omit goal, report interval_observation_count=4,
    # and include official Post-chunk measured tracking feedback.
    obs_turn1 = obs.model_copy(
        update={
            "observation_id": "obs_robolab_1",
            "state_version": 1,
            "native_steps": 4,
            "remaining_steps": 746,
        }
    )
    receipt_turn1 = ExecutionReceipt(
        request_id=directive.action.request_id,
        accepted=True,
        status="reached",
        executed_native_steps=4,
        acknowledged_samples=4,
        observation=obs_turn1,
    )
    fmt1 = harness.format_observation(
        obs_turn1, spec, receipt=receipt_turn1, turn_index=1
    )
    p1 = json.loads(next(p.text for p in fmt1.parts if isinstance(p, TextPart)))[
        "policy"
    ]
    assert "goal" not in p1
    assert p1["input"]["interval_observation_count"] == 4
    assert p1["input"]["control_steps"] == [4]
    assert "Post-chunk measured tracking:" in p1["feedback"]
    tracking_json = json.loads(
        p1["feedback"].split("Post-chunk measured tracking: ", 1)[1]
    )
    assert tracking_json["arm"]["translation_error_m"] == pytest.approx(0.03, abs=1e-5)
    assert tracking_json["arm"]["rotation_error_rad"] == pytest.approx(0.0, abs=1e-5)
    assert tracking_json["arm"]["measured_gripper_closed"] is False
    assert tracking_json["arm"]["commanded_gripper_closed"] is True

    # Out-of-bounds translation (> 0.05 m) and invalid steps must raise ValueError
    with pytest.raises(ValueError, match="exceeds 0.05 m"):
        harness.compile_call(
            "execute_eef_target",
            {
                "target": {
                    "position": [0.60, 0.05, 0.35],
                    "quaternion_wxyz": geo["ee_quat"],
                    "gripper_closed": False,
                },
                "steps": 2,
                "reason": "Too far.",
            },
            spec,
            state_version=0,
        )
    with pytest.raises(ValueError, match="steps must be an integer"):
        harness.compile_call(
            "execute_eef_target",
            {
                "target": {
                    "position": [0.46, 0.05, 0.35],
                    "quaternion_wxyz": geo["ee_quat"],
                    "gripper_closed": False,
                },
                "steps": 6,
                "reason": "Too many steps.",
            },
            spec,
            state_version=0,
        )

    # Cross-embodiment fallback on dual-arm RoboDojo (move-only eef_pose, baseline prompt)
    dojo_spec, dojo_obs = _make_robodojo_dual_arm_spec_and_obs()
    check_compatibility(harness.requirements(), dojo_spec)
    assert "GRIPPER GEOMETRY" not in harness.render_system_prompt(dojo_spec)
    dojo_schemas = harness.tool_schemas(dojo_spec)
    assert set(dojo_schemas[0]["function"]["parameters"]["required"]) == {
        "targets",
        "steps",
        "reason",
    }
    harness.format_observation(dojo_obs, dojo_spec, turn_index=0)
    lp = dojo_obs.devices["left_arm"].grasp_site_pose
    rp = dojo_obs.devices["right_arm"].grasp_site_pose
    dojo_dir = harness.compile_call(
        "execute_eef_target",
        {
            "targets": {
                "left_arm": {
                    "position": [lp.position[0] + 0.02, lp.position[1], lp.position[2]],
                    "quaternion_wxyz": list(lp.quaternion),
                    "gripper_closed": False,
                },
                "right_arm": {
                    "position": list(rp.position),
                    "quaternion_wxyz": list(rp.quaternion),
                    "gripper_closed": True,
                },
            },
            "steps": 3,
            "reason": "Advance left arm 2 cm.",
        },
        dojo_spec,
        state_version=0,
    )
    assert isinstance(dojo_dir.action, MoveAction)
    assert dojo_dir.action.guard.max_control_steps == 3
    validate_robot_action(dojo_dir.action, dojo_spec)


def test_trajectory_act_robolab_resizes_1280x720_to_640x360() -> None:
    import io

    Image = pytest.importorskip("PIL.Image")

    spec, obs = _make_robolab_droid_spec_and_obs()
    buf = io.BytesIO()
    Image.new("RGB", (1280, 720), color=(120, 180, 60)).save(buf, format="PNG")
    raw_png = buf.getvalue()
    cam_images = {cam: raw_png for cam in obs.cameras}

    robolab_h = load_harness(
        HARNESSES_DIR / "trajectory_act" / "presets" / "robolab.yaml"
    )
    fmt_robolab = robolab_h.format_observation(
        obs, spec, camera_images=cam_images, turn_index=0
    )
    robolab_texts = [p.text for p in fmt_robolab.parts if isinstance(p, TextPart)]
    assert robolab_texts[1:4] == [
        "Left shoulder camera (over_shoulder_left_camera, 640x360): ",
        "Right shoulder camera (over_shoulder_right_camera, 640x360): ",
        "Wrist camera (wrist_cam, 640x360): ",
    ]
    img_parts = [p for p in fmt_robolab.parts if isinstance(p, ImagePart)]
    assert len(img_parts) == 3
    for p in img_parts:
        assert p.data is not None and p.mime_type == "image/jpeg"
        with Image.open(io.BytesIO(p.data)) as out_im:
            assert out_im.size == (640, 360)

    # Base trajectory_act (no max_image_dim) keeps native resolution unchanged
    base_h = load_harness(HARNESSES_DIR / "trajectory_act" / "harness.yaml")
    fmt_base = base_h.format_observation(
        obs, spec, camera_images=cam_images, turn_index=0
    )
    base_texts = [p.text for p in fmt_base.parts if isinstance(p, TextPart)]
    assert all("1280x720" in t for t in base_texts[1:4])
    base_parts = [p for p in fmt_base.parts if isinstance(p, ImagePart)]
    assert len(base_parts) == 3
    for p in base_parts:
        assert p.data is not None and p.mime_type == "image/jpeg"
        with Image.open(io.BytesIO(p.data)) as out_im:
            assert out_im.size == (1280, 720)


def _minimal_jpeg_with_size(width: int, height: int) -> bytes:
    """Construct a minimal valid JPEG header (SOI + SOF0 + EOI) without Pillow."""
    import struct

    sof0_payload = (
        struct.pack(">BHHB", 8, height, width, 3)
        + b"\x01\x11\x00\x02\x11\x01\x03\x11\x01"
    )
    sof0 = b"\xff\xc0" + struct.pack(">H", len(sof0_payload) + 2) + sof0_payload
    return b"\xff\xd8" + sof0 + b"\xff\xd9"


def test_jpeg_q85_default_and_passthrough_fast_path() -> None:
    spec, obs = _make_robolab_droid_spec_and_obs()

    small_jpg = _minimal_jpeg_with_size(640, 360)
    small_images = {cam: small_jpg for cam in obs.cameras}

    robolab_h = load_harness(
        HARNESSES_DIR / "trajectory_act" / "presets" / "robolab.yaml"
    )
    assert robolab_h._resolve_jpeg_quality() == 85

    # Already-JPEG within max_image_dim=640 passes through by path with zero re-encoding
    fmt_pass = robolab_h.format_observation(
        obs, spec, camera_images=small_images, turn_index=0
    )
    pass_texts = [p.text for p in fmt_pass.parts if isinstance(p, TextPart)]
    assert pass_texts[1:4] == [
        "Left shoulder camera (over_shoulder_left_camera, 640x360): ",
        "Right shoulder camera (over_shoulder_right_camera, 640x360): ",
        "Wrist camera (wrist_cam, 640x360): ",
    ]
    pass_parts = [p for p in fmt_pass.parts if isinstance(p, ImagePart)]
    assert len(pass_parts) == 3
    for p in pass_parts:
        assert p.data is None
        assert p.path == obs.cameras[p.camera_name].image_path
        assert p.mime_type == "image/jpeg"

    # robolab_agent_eef also passes through already-JPEG within image_size=640
    eef_h = load_harness(HARNESSES_DIR / "robolab_agent_eef" / "harness.yaml")
    fmt_eef = eef_h.format_observation(
        obs, spec, camera_images=small_images, turn_index=0
    )
    eef_parts = [p for p in fmt_eef.parts if isinstance(p, ImagePart)]
    assert len(eef_parts) == 3
    for p in eef_parts:
        assert p.data is None
        assert p.path == obs.cameras[p.camera_name].image_path
        assert p.mime_type == "image/jpeg"

    # Optional Pillow resize verification for oversized 1280x720 JPEG
    try:
        import io

        from PIL import Image
    except ImportError:
        return

    large_buf = io.BytesIO()
    Image.new("RGB", (1280, 720), color=(90, 120, 150)).save(
        large_buf, format="JPEG", quality=85
    )
    large_images = {cam: large_buf.getvalue() for cam in obs.cameras}
    fmt_resize = robolab_h.format_observation(
        obs, spec, camera_images=large_images, turn_index=0
    )
    resize_parts = [p for p in fmt_resize.parts if isinstance(p, ImagePart)]
    assert len(resize_parts) == 3
    for p in resize_parts:
        assert p.data is not None and p.mime_type == "image/jpeg"
        with Image.open(io.BytesIO(p.data)) as out_im:
            assert out_im.size == (640, 360)
