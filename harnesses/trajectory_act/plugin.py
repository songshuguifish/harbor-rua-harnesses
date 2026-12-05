"""RoboDojo dual-arm Trajectory-Act HarnessCompiler plugin for harbor-rua.

Implements the full-history dual-arm RoboDojo ``trajectory_act`` protocol:
- Exact RoboDojo fixed-world-frame system prompt and ``act`` / ``finished`` tool schemas.
- Turn-0 ``### Goal`` header, ordered 3-camera observations (JPEG when Pillow is
  available, PNG fallback otherwise), and compact 3-decimal ``State`` JSON with
  extrinsic XYZ angles divided by pi.
- Partial pose hold: omitted ``position`` or ``orientation`` holds the arm's
  action-start TCP value from the latest observation; omitted ``gripper`` emits
  ``None`` to retain the previous gripper command.
- Native ``robot-1`` validation error recovery: malformed JSON, invalid targets,
  multi-tool calls, or unknown tool names raise ``ValueError`` so ``robot-1``
  feeds back the rejection reason and retries within ``max_consecutive_format_errors``.
"""

from __future__ import annotations

import importlib
import io
import json
import math
import uuid
from collections.abc import Sequence
from typing import Any, Literal

from harbor_rua.codecs.orientation import (
    normalize_quaternion,
    quat_to_rotmat,
    rpy_to_quat,
)
from harbor_rua.contracts.actions import (
    ArmPoseTarget,
    ControlAction,
    MotionGuard,
    PoseAction,
    PoseSE3,
)
from harbor_rua.contracts.embodiment import EmbodimentSpec, QuatWXYZ, Vec3
from harbor_rua.contracts.observation import RobotObservation
from harbor_rua.contracts.receipt import ExecutionReceipt
from harbor_rua.guards.compat import HarnessRequirements
from harbor_rua.harness.protocol import (
    CompiledDirective,
    FormattedObservation,
    ImagePart,
    ObservationPart,
    ParsedInvocation,
    TextPart,
)
from harbor_rua.harness.spec import HarnessConfig, ModelSamplingConfig

SYSTEM_PROMPT = """### Role
Use the user's goal and the observed trajectory to choose the next action. Keep following the same goal.

### Output
Return exactly one act or finished tool call, with no additional text.

### Context
The first user message contains the goal and initial head, left wrist and right wrist images and measured state.
Each tool response contains these images and measured state after the preceding action.
Rejected actions include an error explaining why neither arm moved; use it to correct the next action.
Earlier assistant messages record past actions.
Use the observations to check effects; an earlier action does not prove success.
Goal references to the initial view remain anchored to the initial images.

### Completion
Call finished() with no arguments when the observations support achievement of the goal.

### Pose Convention
Positions are absolute [x,y,z] in meters. Orientations are absolute fixed-axis XYZ angles divided by pi.
Both use the robot's fixed world frame and three decimal places. State reports left and right arms separately;
each ee_pose is [x,y,z,roll/pi,pitch/pi,yaw/pi]. Positions refer to the center between the gripping faces.
Gripper commands and measurements are numeric values in [0,1]: 0 fully closed, 1 fully open,
intermediate values specify intermediate opening targets.
Write gripper commands with two decimal places; measured gripper observations use three decimal places.
Only specify targets that should change. Omitted gripper retains its previous command; a measured
gripper value is an observation, not a command and not evidence by itself of a successful grasp.

### Direction Convention
In the robot's fixed world frame: forward=+Y, backward=-Y, left=-X, right=+X, up=+Z, down=-Z.
The frame does not rotate with the cameras. Clockwise is viewed from above (+Z).
At zero orientation the tool's outward axis points along +X.
Image directions refer to the specified image view, not the fixed-frame directions.

### Motion Guidance
- For long-range moves, lift to safe clearance before translating horizontally, then descend vertically to avoid sweeping nearby objects.
- To grasp an object, move to the grasp pose first and close the gripper in a separate act call; opening the gripper may be combined with arm motion.
- When rotating a held object by a large angle, use smaller incremental rotations to avoid slipping."""

_ARMS: tuple[str, str] = ("left", "right")
_CAMERAS: tuple[tuple[tuple[str, ...], str], ...] = (
    (("head", "cam_head"), "Head camera"),
    (("left_wrist", "cam_left_wrist"), "Left wrist camera"),
    (("right_wrist", "cam_right_wrist"), "Right wrist camera"),
)
_JPEG_QUALITY = 95
# Exact URDF gripping-face center offset along flange +X matching XPolicyLab/agent-rollout.
GRASP_POINT_OFFSET_M = 0.1501
_DEFAULT_ROBODOJO_ADAPTER_TOOL_OFFSET_M = 0.155


def _adapter_tool_offset_m(spec: EmbodimentSpec) -> float:
    raw = spec.metadata.get("tool_offset_m")
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        return float(raw)
    if spec.integration == "robodojo":
        return _DEFAULT_ROBODOJO_ADAPTER_TOOL_OFFSET_M
    return GRASP_POINT_OFFSET_M


def _shift_along_tool_x(position: Vec3, quaternion: QuatWXYZ, delta_m: float) -> Vec3:
    if abs(delta_m) < 1e-12:
        return position
    rot = quat_to_rotmat(quaternion)
    return (
        position[0] + delta_m * rot[0][0],
        position[1] + delta_m * rot[1][0],
        position[2] + delta_m * rot[2][0],
    )


def _measured_tcp_pose(
    fb: Any,
    spec: EmbodimentSpec,
) -> tuple[Vec3, QuatWXYZ]:
    """Return grasp-center TCP at ``GRASP_POINT_OFFSET_M`` (0.1501 m from flange)."""
    flange = fb.metadata.get("flange_pose") if isinstance(fb.metadata, dict) else None
    if isinstance(flange, (list, tuple)) and len(flange) == 7:
        f_pos: Vec3 = (float(flange[0]), float(flange[1]), float(flange[2]))
        f_quat: QuatWXYZ = normalize_quaternion(
            (float(flange[3]), float(flange[4]), float(flange[5]), float(flange[6]))
        )
        return _shift_along_tool_x(f_pos, f_quat, GRASP_POINT_OFFSET_M), f_quat

    pos: Vec3 = fb.grasp_site_pose.position
    quat: QuatWXYZ = fb.grasp_site_pose.quaternion
    delta_m = GRASP_POINT_OFFSET_M - _adapter_tool_offset_m(spec)
    return _shift_along_tool_x(pos, quat, delta_m), quat


def quat_to_extrinsic_xyz_over_pi(q: QuatWXYZ) -> tuple[float, float, float]:
    """Convert canonical ``quat_wxyz`` to normalized extrinsic XYZ angles divided by pi.

    Matches ``scipy.spatial.transform.Rotation.as_euler("xyz") / np.pi`` (Bernardes
    & Viollet 2022) rounded to 3 decimal places and wrapped into ``[-1.0, 1.0)``
    with ``-0.0`` cleared to ``0.0``.
    """
    w, x, y, z = normalize_quaternion(q)
    a = w - y
    b = x + z
    c = w + y
    d = z - x

    norm_ab = math.hypot(a, b)
    norm_cd = math.hypot(c, d)
    pitch = 2.0 * math.atan2(norm_cd, norm_ab) - math.pi * 0.5

    if norm_ab < 1e-7:
        roll = -2.0 * math.atan2(d, c)
        yaw = 0.0
    elif norm_cd < 1e-7:
        roll = 2.0 * math.atan2(b, a)
        yaw = 0.0
    else:
        half_sum = math.atan2(b, a)
        half_diff = math.atan2(d, c)
        roll = half_sum - half_diff
        yaw = half_sum + half_diff

    out: list[float] = []
    for rad in (roll, pitch, yaw):
        val = round(rad / math.pi, 3)
        val = round(((val + 1.0) % 2.0) - 1.0, 3)
        out.append(0.0 if val == 0.0 else val)
    return (out[0], out[1], out[2])


def _encode_jpeg_if_available(raw_bytes: bytes) -> tuple[bytes, str] | None:
    """Convert raw image bytes to JPEG when Pillow is installed."""
    try:
        pil_image: Any = importlib.import_module("PIL.Image")
    except ImportError:
        return None
    with pil_image.open(io.BytesIO(raw_bytes)) as img:
        rgb = img.convert("RGB")
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=_JPEG_QUALITY)
        return buf.getvalue(), "image/jpeg"


def build_tool_schemas() -> list[dict[str, Any]]:
    """Return the exact OpenAI function schemas for ``act`` and ``finished``."""
    vector = {
        "type": "array",
        "items": {"type": "number"},
        "minItems": 3,
        "maxItems": 3,
    }
    arm = {
        "type": "object",
        "additionalProperties": False,
        "minProperties": 1,
        "properties": {
            "position": {
                **vector,
                "description": "Absolute grasp-center [x,y,z], meters.",
            },
            "orientation": {
                **vector,
                "description": "Absolute fixed-axis XYZ [roll/pi,pitch/pi,yaw/pi].",
            },
            "gripper": {
                "type": "number",
                "minimum": 0,
                "maximum": 1,
                "description": (
                    "Absolute normalized opening target: 0 fully closed, 1 fully open; "
                    "intermediate values are allowed."
                ),
            },
        },
    }
    return [
        {
            "type": "function",
            "function": {
                "name": "act",
                "description": (
                    "Set absolute end-effector and/or normalized gripper targets for the selected arms. "
                    "Omitted pose components hold their action-start values; omitted gripper retains "
                    "its previous command. Specified targets start together."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {"left": arm, "right": arm},
                    "additionalProperties": False,
                    "minProperties": 1,
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "finished",
                "description": "End this task when the observations support that the goal is achieved.",
                "parameters": {
                    "type": "object",
                    "properties": {},
                    "additionalProperties": False,
                },
            },
        },
    ]


class TrajectoryActHarness:
    """Strict RoboDojo ``trajectory_act`` HarnessCompiler plugin."""

    def __init__(self, config: HarnessConfig | None = None) -> None:
        self._config = config
        self.name: str = config.name if config is not None else "trajectory_act"
        self.version: str = config.version if config is not None else "0.1.0"
        self.response_mode: Literal["tool_calls", "json_block", "text"] = "tool_calls"
        self.max_image_turns: int | None = None
        self.sampling: ModelSamplingConfig = (
            config.sampling
            if config is not None
            else ModelSamplingConfig(
                parallel_tool_calls=False,
                max_consecutive_format_errors=20,
                format_error_template="Action rejected; neither arm moved. Error: {error}",
            )
        )
        self._system_prompt: str = (
            config.system_prompt
            if config is not None and config.system_prompt.strip()
            else SYSTEM_PROMPT
        )
        self._requirements: HarnessRequirements = (
            config.requirements.to_requirements()
            if config is not None
            else HarnessRequirements(
                required_actions=frozenset({"pose", "control"}),
                min_arms=2,
            )
        )
        self._last_obs: RobotObservation | None = None

    @property
    def config(self) -> HarnessConfig | None:
        return self._config

    def for_task(self, task: str | None) -> TrajectoryActHarness:
        del task
        return self

    def requirements(self) -> HarnessRequirements:
        return self._requirements

    def render_system_prompt(
        self, spec: EmbodimentSpec, *, instruction: str = ""
    ) -> str:
        del spec, instruction
        return self._system_prompt

    def tool_schemas(self, spec: EmbodimentSpec) -> list[dict[str, Any]]:
        del spec
        return build_tool_schemas()

    @staticmethod
    def _resolve_arm_map(arm_names: Sequence[str]) -> dict[str, str]:
        if len(arm_names) < 2:
            raise ValueError(
                f"trajectory_act requires at least 2 arms, got {list(arm_names)!r}"
            )
        left_dev = (
            "left_arm"
            if "left_arm" in arm_names
            else ("left" if "left" in arm_names else arm_names[0])
        )
        right_dev = (
            "right_arm"
            if "right_arm" in arm_names
            else ("right" if "right" in arm_names else arm_names[1])
        )
        return {"left": left_dev, "right": right_dev}

    def format_observation(
        self,
        obs: RobotObservation,
        spec: EmbodimentSpec,
        *,
        camera_images: dict[str, bytes] | None = None,
        receipt: ExecutionReceipt | None = None,
        local_state: dict[str, Any] | None = None,
        instruction: str | None = None,
        turn_index: int = 0,
    ) -> FormattedObservation:
        del receipt, local_state
        self._last_obs = obs

        parts: list[ObservationPart] = []
        if turn_index == 0:
            if (
                obs.detailed_instruction is not None
                and obs.detailed_instruction.strip() != ""
            ):
                goal = obs.detailed_instruction.strip()
            elif obs.instruction.strip() != "":
                goal = obs.instruction.strip()
            else:
                goal = (instruction or "").strip()
            parts.append(TextPart(text=f"### Goal\n{goal}\n\n"))

        raw_images = camera_images or {}
        for candidates, label in _CAMERAS:
            cam_name = next((c for c in candidates if c in obs.cameras), None)
            if cam_name is None:
                continue
            parts.append(TextPart(text=f"{label}: "))
            cam_bytes = raw_images.get(cam_name)
            encoded = (
                _encode_jpeg_if_available(cam_bytes) if cam_bytes is not None else None
            )
            if encoded is not None:
                jpeg_bytes, mime = encoded
                parts.append(
                    ImagePart(
                        data=jpeg_bytes,
                        mime_type=mime,
                        camera_name=cam_name,
                    )
                )
            else:
                parts.append(
                    ImagePart(
                        path=obs.cameras[cam_name].image_path,
                        camera_name=cam_name,
                    )
                )

        arm_names = spec.arm_names() or list(obs.devices.keys())
        arm_map = self._resolve_arm_map(arm_names)
        state_entries: list[str] = []
        for arm in _ARMS:
            fb = obs.devices[arm_map[arm]]
            pos, quat = _measured_tcp_pose(fb, spec)
            angles = quat_to_extrinsic_xyz_over_pi(quat)
            values = ",".join(
                f"{val:.3f}"
                for val in (pos[0], pos[1], pos[2], angles[0], angles[1], angles[2])
            )
            grip = (
                float(fb.gripper_measured) if fb.gripper_measured is not None else 0.0
            )
            state_entries.append(
                f'"{arm}":{{"ee_pose":[{values}],"gripper":{grip:.3f}}}'
            )

        parts.append(TextPart(text="\nState: {" + ",".join(state_entries) + "}"))
        return FormattedObservation(parts=parts)

    def format_tool_result(
        self, invocation: ParsedInvocation, receipts: list[ExecutionReceipt]
    ) -> str:
        del invocation
        for receipt in receipts:
            if not receipt.accepted:
                detail = receipt.stop_reason or "action rejected"
                return f"Action rejected; neither arm moved. Error: {detail}"
        # Empty string lets Responses API fold the next observation directly into
        # function_call_output["output"] with no extra prose.
        return ""

    def prepare_messages(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        # Full image history retained across all turns.
        return messages

    @staticmethod
    def _number(value: Any) -> float:
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
        ):
            raise ValueError("Targets must be finite numbers")
        return float(value)

    @classmethod
    def _parse_targets(cls, arguments: Any) -> dict[str, dict[str, Any]]:
        if (
            not isinstance(arguments, dict)
            or not arguments
            or set(arguments) - set(_ARMS)
        ):
            raise ValueError("act requires left and/or right arm targets")
        parsed: dict[str, dict[str, Any]] = {}
        for arm, target in arguments.items():
            if (
                not isinstance(target, dict)
                or not target
                or set(target) - {"position", "orientation", "gripper"}
            ):
                raise ValueError("Arm targets use position, orientation and/or gripper")
            parsed[arm] = {}
            for key, value in target.items():
                if key == "gripper":
                    num = cls._number(value)
                    if not 0.0 <= num <= 1.0:
                        raise ValueError("gripper must be between 0 and 1")
                    parsed[arm][key] = num
                else:
                    if not isinstance(value, list) or len(value) != 3:
                        raise ValueError("Pose components must contain three numbers")
                    parsed[arm][key] = [cls._number(n) for n in value]
        return parsed

    def parse_response(
        self,
        assistant_text: str,
        tool_calls: list[dict[str, Any]],
        spec: EmbodimentSpec,
        *,
        state_version: int | None = None,
    ) -> list[ParsedInvocation]:
        if not tool_calls:
            return []
        if len(tool_calls) != 1:
            raise ValueError("Expected exactly one act or finished tool call")

        tc = tool_calls[0]
        fn = tc.get("function")
        if not isinstance(fn, dict):
            raise ValueError("Expected exactly one act or finished tool call")

        tool_name = str(fn.get("name") or "")
        call_id = str(tc.get("id") or f"call_{uuid.uuid4().hex[:8]}")
        raw_args = fn.get("arguments")

        try:
            arguments = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        except (TypeError, ValueError) as exc:
            raise ValueError("Tool arguments are not valid JSON") from exc

        if not isinstance(arguments, dict):
            raise ValueError(
                "finished requires an empty argument object"
                if tool_name == "finished"
                else "act requires left and/or right arm targets"
            )

        directive = self.compile_call(
            tool_name,
            arguments,
            spec,
            state_version=state_version,
            result_summary=assistant_text or None,
        )
        return [
            ParsedInvocation(
                call_id=call_id,
                tool_name=tool_name,
                arguments=arguments,
                directive=directive,
            )
        ]

    def compile_call(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        spec: EmbodimentSpec,
        *,
        state_version: int | None = None,
        result_summary: str | None = None,
    ) -> CompiledDirective:
        if tool_name == "finished":
            if arguments != {}:
                raise ValueError("finished requires an empty argument object")
            return CompiledDirective(
                kind="robot_action",
                action=ControlAction(
                    request_id=f"{self.name}_{uuid.uuid4().hex[:10]}",
                    op="finish",
                    result_summary=result_summary,
                ),
            )
        if tool_name != "act":
            raise ValueError("Expected act targets or finished() without arguments")

        targets = self._parse_targets(arguments)
        arm_map = self._resolve_arm_map(spec.arm_names())
        compiled_arms: dict[str, ArmPoseTarget] = {}

        adapter_offset_m = _adapter_tool_offset_m(spec)
        to_adapter_delta_m = adapter_offset_m - GRASP_POINT_OFFSET_M

        for arm, target in targets.items():
            dev_name = arm_map[arm]
            pose_obj: PoseSE3 | None = None

            if "position" in target or "orientation" in target:
                cur_fb = (
                    self._last_obs.devices[dev_name]
                    if self._last_obs is not None and dev_name in self._last_obs.devices
                    else None
                )
                cur_tcp = (
                    _measured_tcp_pose(cur_fb, spec) if cur_fb is not None else None
                )
                if "position" in target:
                    p = target["position"]
                    pos_tcp: Vec3 = (float(p[0]), float(p[1]), float(p[2]))
                else:
                    if cur_tcp is None:
                        raise ValueError(
                            f"Cannot hold omitted position for {arm} before an observation is recorded"
                        )
                    pos_tcp = cur_tcp[0]

                if "orientation" in target:
                    ori = target["orientation"]
                    quat_world: QuatWXYZ = rpy_to_quat(
                        float(ori[0]) * math.pi,
                        float(ori[1]) * math.pi,
                        float(ori[2]) * math.pi,
                    )
                else:
                    if cur_tcp is None:
                        raise ValueError(
                            f"Cannot hold omitted orientation for {arm} before an observation is recorded"
                        )
                    quat_world = cur_tcp[1]

                pos_adapter = _shift_along_tool_x(
                    pos_tcp, quat_world, to_adapter_delta_m
                )
                pose_obj = PoseSE3(position=pos_adapter, quaternion=quat_world)

            compiled_arms[dev_name] = ArmPoseTarget(
                mode="absolute",
                frame="world",
                pose=pose_obj,
                gripper=target.get("gripper"),
            )

        raw_cap = spec.metadata.get("pear_max_control_steps", 100)
        step_cap = max(1, min(500, int(raw_cap)))
        return CompiledDirective(
            kind="robot_action",
            action=PoseAction(
                request_id=f"{self.name}_{uuid.uuid4().hex[:10]}",
                expected_state_version=state_version,
                arms=compiled_arms,
                guard=MotionGuard(profile="standard", max_control_steps=step_cap),
            ),
        )
