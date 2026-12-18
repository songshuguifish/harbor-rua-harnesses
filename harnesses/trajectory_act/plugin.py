"""Embodiment-agnostic Trajectory-Act HarnessCompiler plugin for harbor-rua.

Supports both dual-arm (e.g. RoboDojo ``left``/``right``) and single-arm
(e.g. LIBERO ``arm``) embodiments with one isomorphic ``act`` / ``finished``
protocol:
- Full-history multimodal observations (JPEG when Pillow is available, PNG
  fallback otherwise), Turn-0 ``### Goal`` header, and compact 3-decimal
  ``State`` JSON with extrinsic XYZ angles divided by pi.
- Isomorphic ``act`` targets keyed by arm alias (``{"left": ..., "right": ...}``
  for 2-arm embodiments; ``{"arm": ...}`` for single-arm LIBERO/MockArm).
- Partial pose hold: omitted ``position`` or ``orientation`` holds the arm's
  action-start TCP value from the latest observation; omitted ``gripper`` emits
  ``None`` to retain the previous gripper command.
- Preserves exact RoboDojo dual-arm prompt, camera labels, and X5 URDF TCP
  offset compensation (0.1501 m) while dynamically adapting cameras, prompts,
  and direct grasp-site coordinates for LIBERO and other embodiments.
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
    ArmMoveTarget,
    ControlAction,
    DeviceAction,
    MotionGuard,
    MoveAction,
    MoveWaypoint,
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

_ROBODOJO_DIRECTION_SECTION = """In the robot's fixed world frame: forward=+Y, backward=-Y, left=-X, right=+X, up=+Z, down=-Z.
The frame does not rotate with the cameras. Clockwise is viewed from above (+Z).
At zero orientation the tool's outward axis points along +X.
Image directions refer to the specified image view, not the fixed-frame directions."""

_LIBERO_ENVIRONMENT_NOTES = (
    "- agentview: fixed overhead camera; the robot's base is at the top of its image, "
    "+x points toward the bottom of the image and +y toward its right.\n"
    "- robot0_eye_in_hand: camera mounted on the gripper; with the gripper pointing straight down "
    "at yaw 0, +x points toward the top of its image and +y toward its left.\n"
    "- the episode ends automatically as soon as the task goal is satisfied."
)

_LIBERO_DIRECTION_HEADER = (
    "In the robot's fixed world frame: forward=+X (away from the robot base), "
    "backward=-X, left=+Y, right=-Y, up=+Z, down=-Z.\n"
    "The frame does not rotate with the cameras. Clockwise is viewed from above (+Z).\n"
    "Image directions refer to the specified image view, not the fixed-frame directions."
)

_ROBOLAB_DIRECTION_HEADER = (
    "In the robot's fixed world frame: forward=+X (away from the robot base across the tabletop), "
    "backward=-X, left=+Y, right=-Y, up=+Z, down=-Z.\n"
    "The frame does not rotate with the cameras. Clockwise is viewed from above (+Z).\n"
    "Image directions refer to the specified image view, not the fixed-frame directions."
)

_ROBOLAB_ENVIRONMENT_NOTES = (
    "- over_shoulder_left_camera: fixed external camera over the robot's left shoulder looking across the tabletop.\n"
    "- over_shoulder_right_camera: fixed external camera over the robot's right shoulder looking across the tabletop.\n"
    "- wrist_cam: camera mounted on the Robotiq 2F-85 gripper looking slightly forward and along the approach axis.\n"
    "- Typical reachable tabletop workspace is roughly x in [0.24, 0.72] m, y in [-0.45, 0.45] m, z >= 0.01 m; avoid targets closer than x=0.22 m to the robot base.\n"
    "- the episode ends automatically as soon as the task goal is satisfied."
)

_GENERIC_DIRECTION_HEADER = (
    "The fixed world frame does not rotate with the cameras. Clockwise is viewed from above (+Z).\n"
    "Image directions refer to the specified image view, not the fixed-frame directions."
)

_DEFAULT_MOTION_GUIDANCE = """- For long-range moves, lift to safe clearance before translating horizontally, then descend vertically to avoid sweeping nearby objects.
- To grasp an object, move to the grasp pose first and close the gripper in a separate act call; opening the gripper may be combined with arm motion.
- When rotating a held object by a large angle, use smaller incremental rotations to avoid slipping."""

_LIBERO_MOTION_GUIDANCE = (
    _DEFAULT_MOTION_GUIDANCE
    + "\n- Do not guess distant absolute coordinates from a single view; start with a modest calibration move (~0.10-0.15 m) toward the target to establish image-to-world scale before committing to larger moves."
)

UNIVERSAL_SYSTEM_PROMPT_TEMPLATE = """### Role
Use the user's goal and the observed trajectory to choose the next action. Keep following the same goal.

### Output
Return exactly one act or finished tool call, with no additional text.

### Context
The first user message contains the goal and initial {camera_summary} images and measured state.
{image_resolution_section}Each tool response contains these images and measured state after the preceding action.
Rejected actions include an error explaining why {rejection_subject}; use it to correct the next action.
Earlier assistant messages record past actions.
Use the observations to check effects; an earlier action does not prove success.
Goal references to the initial view remain anchored to the initial images.

### Completion
{completion_section}

### Pose Convention
Positions are absolute [x,y,z] in meters. Orientations are absolute fixed-axis XYZ angles divided by pi.
Both use the robot's fixed world frame and three decimal places. {state_arm_description} Positions refer to the center between the gripping faces.
Gripper commands and measurements are numeric values in [0,1]: 0 fully closed, 1 fully open,
intermediate values specify intermediate opening targets.
Write gripper commands with two decimal places; measured gripper observations use three decimal places.
Only specify targets that should change. Omitted gripper retains its previous command; a measured
gripper value is an observation, not a command and not evidence by itself of a successful grasp.

### Direction Convention
{direction_section}

### Motion Guidance
{motion_guidance}"""

# Exact legacy RoboDojo dual-arm system prompt (preserved for reference & parity).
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

_DUAL_ARMS: tuple[str, str] = ("left", "right")
_ROBODOJO_CAMERAS: tuple[tuple[tuple[str, ...], str], ...] = (
    (("head", "cam_head"), "Head camera"),
    (("left_wrist", "cam_left_wrist"), "Left wrist camera"),
    (("right_wrist", "cam_right_wrist"), "Right wrist camera"),
)
_ROBODOJO_CAMERA_LABEL_BY_NAME: dict[str, str] = {
    alias: label for aliases, label in _ROBODOJO_CAMERAS for alias in aliases
}
_CAMERA_ROLE_PRIORITY: dict[str, int] = {
    "overhead": 0,
    "ego": 0,
    "front": 1,
    "side": 2,
    "external": 2,
    "wrist": 3,
    "eye_in_hand": 3,
}
_JPEG_QUALITY = 85
# Exact URDF gripping-face center offset along flange +X matching XPolicyLab/agent-rollout.
GRASP_POINT_OFFSET_M = 0.1501
_DEFAULT_ROBODOJO_ADAPTER_TOOL_OFFSET_M = 0.155


def _uses_robodojo_x5_tcp_offset(spec: EmbodimentSpec) -> bool:
    return spec.integration == "robodojo"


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
    """Return grasp-center TCP (applying X5 flange +X offset only for RoboDojo)."""
    if _uses_robodojo_x5_tcp_offset(spec):
        flange = (
            fb.metadata.get("flange_pose") if isinstance(fb.metadata, dict) else None
        )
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

    return fb.grasp_site_pose.position, fb.grasp_site_pose.quaternion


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


def _compute_effective_image_size(
    width: int | None,
    height: int | None,
    max_image_dim: int | None,
) -> tuple[int, int] | None:
    """Compute effective (width, height) after optional aspect-preserving thumbnail resize."""
    if width is None or height is None or int(width) <= 0 or int(height) <= 0:
        return None
    w, h = int(width), int(height)
    if max_image_dim is None or max(w, h) <= max_image_dim:
        return (w, h)
    scale = max_image_dim / max(w, h)
    out_w = max(1, min(max_image_dim, round(w * scale)))
    out_h = max(1, min(max_image_dim, round(h * scale)))
    return (out_w, out_h)


def _append_resolution_to_label(label: str, size: tuple[int, int] | None) -> str:
    """Attach pixel resolution ``WxH`` cleanly to a camera label."""
    if size is None or size[0] <= 0 or size[1] <= 0:
        return label
    res = f"{size[0]}x{size[1]}"
    if label.endswith(")") and "(" in label:
        return f"{label[:-1]}, {res})"
    return f"{label} ({res})"


def _inspect_jpeg_size(raw_bytes: bytes) -> tuple[int, int] | None:
    """Parse ``(width, height)`` from JPEG SOF markers with zero external dependencies."""
    if len(raw_bytes) < 4 or not raw_bytes.startswith(b"\xff\xd8"):
        return None
    pos = 2
    n = len(raw_bytes)
    while pos + 1 < n:
        if raw_bytes[pos] != 0xFF:
            return None
        while pos < n and raw_bytes[pos] == 0xFF:
            pos += 1
        if pos >= n:
            return None
        marker = raw_bytes[pos]
        pos += 1
        if marker in (0xD8, 0xD9, 0x01) or (0xD0 <= marker <= 0xD7):
            continue
        if pos + 2 > n:
            return None
        seg_len = (raw_bytes[pos] << 8) | raw_bytes[pos + 1]
        if seg_len < 2 or pos + seg_len > n:
            return None
        if marker in (
            0xC0,
            0xC1,
            0xC2,
            0xC3,
            0xC5,
            0xC6,
            0xC7,
            0xC9,
            0xCA,
            0xCB,
            0xCD,
            0xCE,
            0xCF,
        ):
            if seg_len < 7:
                return None
            h = (raw_bytes[pos + 3] << 8) | raw_bytes[pos + 4]
            w = (raw_bytes[pos + 5] << 8) | raw_bytes[pos + 6]
            return (w, h) if w > 0 and h > 0 else None
        pos += seg_len
    return None


def _encode_jpeg_if_available(
    raw_bytes: bytes,
    *,
    max_image_dim: int | None = None,
    jpeg_quality: int = _JPEG_QUALITY,
) -> tuple[bytes, str, tuple[int, int]] | None:
    """Convert raw image bytes to JPEG (with optional aspect-preserving resize) when Pillow is installed."""
    try:
        pil_image: Any = importlib.import_module("PIL.Image")
    except ImportError:
        return None
    q = max(1, min(100, int(jpeg_quality)))
    with pil_image.open(io.BytesIO(raw_bytes)) as img:
        rgb = img.convert("RGB")
        if max_image_dim is not None and max_image_dim > 0:
            resampling = getattr(pil_image, "Resampling", pil_image)
            rgb.thumbnail((int(max_image_dim), int(max_image_dim)), resampling.BILINEAR)
        out_size = (int(rgb.width), int(rgb.height))
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=q)
        return buf.getvalue(), "image/jpeg", out_size


def _act_target_error(allowed_arms: Sequence[str]) -> str:
    if tuple(allowed_arms) == _DUAL_ARMS:
        return "act requires left and/or right arm targets"
    if len(allowed_arms) == 1:
        return f"act requires {allowed_arms[0]} target"
    joined = ", ".join(allowed_arms)
    return f"act requires targets for one or more of: {joined}"


def _format_camera_label(
    cam_name: str,
    role: str | None,
    custom_labels: dict[str, str],
) -> str:
    if cam_name in custom_labels:
        return custom_labels[cam_name]
    if cam_name in _ROBODOJO_CAMERA_LABEL_BY_NAME:
        return _ROBODOJO_CAMERA_LABEL_BY_NAME[cam_name]
    if role:
        clean_role = role.strip().lower()
        if cam_name.lower() == clean_role:
            return f"{clean_role.capitalize()} camera"
        if clean_role in ("overhead", "wrist", "front", "side", "ego"):
            return f"{clean_role.capitalize()} camera ({cam_name})"
    return f"{cam_name} camera"


def _summarize_camera_labels(labels: Sequence[str]) -> str:
    if not labels:
        return "camera"
    cleaned: list[str] = []
    for label in labels:
        short = label.replace(" camera", "").replace(" Camera", "").strip()
        if short:
            short = short[0].lower() + short[1:]
        cleaned.append(short or label)
    if len(cleaned) == 1:
        return cleaned[0]
    return f"{', '.join(cleaned[:-1])} and {cleaned[-1]}"


def _replace_known_placeholders(template: str, values: dict[str, str]) -> str:
    rendered = template
    for key, val in values.items():
        rendered = rendered.replace("{" + key + "}", val)
    return rendered


def build_tool_schemas(
    arm_aliases: Sequence[str] = _DUAL_ARMS,
) -> list[dict[str, Any]]:
    """Return the OpenAI function schemas for ``act`` and ``finished``."""
    aliases = tuple(arm_aliases) if arm_aliases else _DUAL_ARMS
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
    if len(aliases) == 1:
        act_description = (
            "Set absolute end-effector and/or normalized gripper targets for the arm. "
            "Omitted pose components hold their action-start values; omitted gripper retains "
            "its previous command."
        )
    else:
        act_description = (
            "Set absolute end-effector and/or normalized gripper targets for the selected arms. "
            "Omitted pose components hold their action-start values; omitted gripper retains "
            "its previous command. Specified targets start together."
        )
    return [
        {
            "type": "function",
            "function": {
                "name": "act",
                "description": act_description,
                "parameters": {
                    "type": "object",
                    "properties": {alias: arm for alias in aliases},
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
    """Embodiment-agnostic ``trajectory_act`` HarnessCompiler plugin."""

    def __init__(self, config: HarnessConfig | None = None) -> None:
        self._config = config
        self.name: str = config.name if config is not None else "trajectory_act"
        self.version: str = config.version if config is not None else "0.2.1"
        self.response_mode: Literal["tool_calls", "json_block", "text"] = "tool_calls"
        self.max_image_turns: int | None = (
            config.context.max_image_turns if config is not None else None
        )
        self.sampling: ModelSamplingConfig = (
            config.sampling
            if config is not None
            else ModelSamplingConfig(
                parallel_tool_calls=False,
                max_consecutive_format_errors=20,
                format_error_template="Action rejected; no arm moved. Error: {error}",
            )
        )
        self._system_prompt: str = (
            config.system_prompt
            if config is not None and config.system_prompt.strip()
            else UNIVERSAL_SYSTEM_PROMPT_TEMPLATE
        )
        self._requirements: HarnessRequirements = (
            config.requirements.to_requirements()
            if config is not None
            else HarnessRequirements(
                required_actions=frozenset({"move", "control"}),
                required_move_spaces=frozenset({"eef_pose"}),
                min_arms=1,
            )
        )
        self._metadata: dict[str, Any] = (
            dict(config.metadata)
            if config is not None and isinstance(config.metadata, dict)
            else {}
        )
        raw_labels = self._metadata.get("camera_labels")
        self._camera_labels: dict[str, str] = (
            {str(k): str(v) for k, v in raw_labels.items()}
            if isinstance(raw_labels, dict)
            else {}
        )
        self._camera_order: list[str] | None = (
            list(config.observation.camera_order)
            if config is not None and config.observation.camera_order
            else None
        )
        self._last_obs: RobotObservation | None = None
        self._last_arm_count: int | None = None

    @property
    def config(self) -> HarnessConfig | None:
        return self._config

    def for_task(self, task: str | None) -> TrajectoryActHarness:
        del task
        return self

    def requirements(self) -> HarnessRequirements:
        return self._requirements

    @staticmethod
    def _resolve_arm_map(arm_names: Sequence[str]) -> dict[str, str]:
        names = [str(n) for n in arm_names if str(n).strip()]
        if not names:
            raise ValueError("trajectory_act requires at least 1 arm, got []")
        if len(names) == 1:
            return {names[0]: names[0]}
        if len(names) == 2:
            left_dev = (
                "left_arm"
                if "left_arm" in names
                else ("left" if "left" in names else names[0])
            )
            right_dev = (
                "right_arm"
                if "right_arm" in names
                else ("right" if "right" in names else names[1])
            )
            if left_dev == right_dev:
                right_dev = next(n for n in names if n != left_dev)
            return {"left": left_dev, "right": right_dev}
        return {name: name for name in names}

    def _resolve_camera_entries(
        self,
        available_names: Sequence[str],
        spec: EmbodimentSpec,
    ) -> list[tuple[str, str]]:
        available = list(dict.fromkeys(available_names))
        available_set = set(available)
        role_by_name = {c.name: c.role for c in spec.cameras}
        ordered: list[str] = []

        if self._camera_order:
            for name in self._camera_order:
                if name in available_set and name not in ordered:
                    ordered.append(name)

        if not ordered:
            # Prefer canonical RoboDojo ordering when any RoboDojo camera names match.
            robodojo_matches: list[str] = []
            for candidates, _ in _ROBODOJO_CAMERAS:
                match = next((c for c in candidates if c in available_set), None)
                if match is not None and match not in robodojo_matches:
                    robodojo_matches.append(match)
            if robodojo_matches:
                ordered.extend(robodojo_matches)
            else:
                spec_cams = [c for c in spec.cameras if c.name in available_set]
                spec_cams.sort(
                    key=lambda c: _CAMERA_ROLE_PRIORITY.get(
                        (c.role or "").strip().lower(), 2
                    )
                )
                ordered.extend(c.name for c in spec_cams)

        for name in available:
            if name not in ordered:
                ordered.append(name)

        return [
            (
                cam_name,
                _format_camera_label(
                    cam_name,
                    role_by_name.get(cam_name),
                    self._camera_labels,
                ),
            )
            for cam_name in ordered
        ]

    @staticmethod
    def _is_robodojo_dual_arm(spec: EmbodimentSpec, arm_map: dict[str, str]) -> bool:
        return spec.integration == "robodojo" and tuple(arm_map) == _DUAL_ARMS

    def _rejection_subject(self, arm_count: int | None) -> str:
        if arm_count == 2:
            return "neither arm moved"
        if arm_count == 1:
            return "the arm did not move"
        return "no arm moved"

    def _rejection_prefix(self, arm_count: int | None) -> str:
        if arm_count == 2:
            return "Action rejected; neither arm moved."
        if arm_count == 1:
            return "Action rejected; arm did not move."
        return "Action rejected; no arm moved."

    def render_system_prompt(
        self, spec: EmbodimentSpec, *, instruction: str = ""
    ) -> str:
        del instruction
        arm_map = self._resolve_arm_map(spec.arm_names())
        self._last_arm_count = len(arm_map)
        aliases = tuple(arm_map)
        preset = str(self._metadata.get("embodiment_preset") or "").strip().lower()
        is_robodojo = preset == "robodojo" or self._is_robodojo_dual_arm(spec, arm_map)
        is_libero = preset == "libero" or spec.integration == "libero"
        is_robolab = preset == "robolab" or spec.integration == "robolab"

        cam_entries = self._resolve_camera_entries(
            [c.name for c in spec.cameras],
            spec,
        )
        camera_summary = _summarize_camera_labels([label for _, label in cam_entries])
        max_image_dim = self._resolve_max_image_dim()
        image_resolution_section = ""
        if self._include_image_resolution():
            spec_cam_by_name = {c.name: c for c in spec.cameras}
            res_entries: list[str] = []
            for cam_name, label in cam_entries:
                cam_spec = spec_cam_by_name.get(cam_name)
                if cam_spec is None:
                    continue
                eff_size = _compute_effective_image_size(
                    cam_spec.width, cam_spec.height, max_image_dim
                )
                if eff_size is not None:
                    res_entries.append(f"{label} {eff_size[0]}x{eff_size[1]}")
            if res_entries:
                image_resolution_section = (
                    "Camera image resolutions (width x height, pixels): "
                    + ", ".join(res_entries)
                    + ".\n"
                )

        env_prompt_raw = spec.metadata.get("environment_prompt")
        env_prompt = (
            env_prompt_raw.strip()
            if isinstance(env_prompt_raw, str) and env_prompt_raw.strip()
            else ""
        )

        if is_robodojo:
            direction_section = _ROBODOJO_DIRECTION_SECTION
            completion_section = (
                "Call finished() with no arguments when the observations support "
                "achievement of the goal."
            )
        elif is_libero:
            notes = env_prompt or _LIBERO_ENVIRONMENT_NOTES
            direction_section = f"{_LIBERO_DIRECTION_HEADER}\n{notes}"
            completion_section = (
                "Call finished() with no arguments when the observations support "
                "achievement of the goal.\n"
                "The episode ends automatically as soon as the task goal is satisfied; "
                "avoid calling finished() prematurely while observations keep coming."
            )
        elif is_robolab:
            notes = (
                f"{env_prompt}\n{_ROBOLAB_ENVIRONMENT_NOTES}"
                if env_prompt and "over_shoulder_left_camera" not in env_prompt
                else (env_prompt or _ROBOLAB_ENVIRONMENT_NOTES)
            )
            direction_section = f"{_ROBOLAB_DIRECTION_HEADER}\n{notes}"
            completion_section = (
                "Call finished() with no arguments when the observations support "
                "achievement of the goal.\n"
                "The episode ends automatically as soon as the task goal is satisfied; "
                "avoid calling finished() prematurely while observations keep coming."
            )
        else:
            direction_section = (
                f"{_GENERIC_DIRECTION_HEADER}\n{env_prompt}"
                if env_prompt
                else _GENERIC_DIRECTION_HEADER
            )
            auto_end = (
                "ends automatically" in env_prompt.lower()
                or "ends by itself" in env_prompt.lower()
            )
            if auto_end:
                completion_section = (
                    "Call finished() with no arguments when the observations support "
                    "achievement of the goal.\n"
                    "The episode ends automatically as soon as the task goal is satisfied; "
                    "avoid calling finished() prematurely while observations keep coming."
                )
            else:
                completion_section = (
                    "Call finished() with no arguments when the observations support "
                    "achievement of the goal."
                )

        if aliases == _DUAL_ARMS:
            state_arm_description = (
                "State reports left and right arms separately;\n"
                "each ee_pose is [x,y,z,roll/pi,pitch/pi,yaw/pi]."
            )
        elif len(aliases) == 1:
            state_arm_description = (
                f'State reports the arm under "{aliases[0]}";\n'
                "ee_pose is [x,y,z,roll/pi,pitch/pi,yaw/pi]."
            )
        else:
            listed = ", ".join(f'"{a}"' for a in aliases)
            state_arm_description = (
                f"State reports each arm separately ({listed});\n"
                "each ee_pose is [x,y,z,roll/pi,pitch/pi,yaw/pi]."
            )

        motion_guidance = (
            _LIBERO_MOTION_GUIDANCE
            if is_libero and not is_robodojo
            else _DEFAULT_MOTION_GUIDANCE
        )

        return _replace_known_placeholders(
            self._system_prompt,
            {
                "camera_summary": camera_summary,
                "image_resolution_section": image_resolution_section,
                "rejection_subject": self._rejection_subject(len(aliases)),
                "completion_section": completion_section,
                "state_arm_description": state_arm_description,
                "direction_section": direction_section,
                "motion_guidance": motion_guidance,
                "environment_prompt": env_prompt,
            },
        )

    def _resolve_max_image_dim(self) -> int | None:
        raw_max_dim = self._metadata.get("max_image_dim")
        if raw_max_dim is None:
            return None
        max_image_dim = int(raw_max_dim)
        if max_image_dim <= 0:
            raise ValueError(f"max_image_dim must be positive, got {raw_max_dim!r}")
        return max_image_dim

    def _resolve_jpeg_quality(self) -> int:
        raw_q = self._metadata.get("jpeg_quality", _JPEG_QUALITY)
        return max(1, min(100, int(raw_q)))

    def _include_image_resolution(self) -> bool:
        val = self._metadata.get("include_image_resolution", True)
        return bool(val)

    def tool_schemas(self, spec: EmbodimentSpec) -> list[dict[str, Any]]:
        arm_map = self._resolve_arm_map(spec.arm_names())
        self._last_arm_count = len(arm_map)
        return build_tool_schemas(tuple(arm_map))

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
        del local_state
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

        max_image_dim = self._resolve_max_image_dim()
        jpeg_quality = self._resolve_jpeg_quality()
        include_res = self._include_image_resolution()
        spec_cam_by_name = {c.name: c for c in spec.cameras}

        raw_images = camera_images or {}
        cam_entries = self._resolve_camera_entries(list(obs.cameras.keys()), spec)
        for cam_name, label in cam_entries:
            obs_cam = obs.cameras[cam_name]
            cam_bytes = raw_images.get(cam_name)
            passthrough_size = (
                _inspect_jpeg_size(cam_bytes)
                if cam_bytes is not None and obs_cam.image_path
                else None
            )
            if passthrough_size is not None and (
                max_image_dim is None or max(passthrough_size) <= max_image_dim
            ):
                display_label = (
                    _append_resolution_to_label(label, passthrough_size)
                    if include_res
                    else label
                )
                parts.append(TextPart(text=f"{display_label}: "))
                parts.append(
                    ImagePart(
                        path=obs_cam.image_path,
                        mime_type="image/jpeg",
                        camera_name=cam_name,
                    )
                )
                continue

            encoded = (
                _encode_jpeg_if_available(
                    cam_bytes,
                    max_image_dim=max_image_dim,
                    jpeg_quality=jpeg_quality,
                )
                if cam_bytes is not None
                else None
            )
            if encoded is not None:
                jpeg_bytes, mime, sent_size = encoded
                display_label = (
                    _append_resolution_to_label(label, sent_size)
                    if include_res
                    else label
                )
                parts.append(TextPart(text=f"{display_label}: "))
                parts.append(
                    ImagePart(
                        data=jpeg_bytes,
                        mime_type=mime,
                        camera_name=cam_name,
                    )
                )
            else:
                spec_cam = spec_cam_by_name.get(cam_name)
                fallback_w = obs_cam.width or (spec_cam.width if spec_cam else None)
                fallback_h = obs_cam.height or (spec_cam.height if spec_cam else None)
                fallback_size = _compute_effective_image_size(
                    fallback_w, fallback_h, max_image_dim
                )
                display_label = (
                    _append_resolution_to_label(label, fallback_size)
                    if include_res
                    else label
                )
                parts.append(TextPart(text=f"{display_label}: "))
                parts.append(
                    ImagePart(
                        path=obs_cam.image_path,
                        camera_name=cam_name,
                    )
                )

        arm_names = spec.arm_names() or list(obs.devices.keys())
        arm_map = self._resolve_arm_map(arm_names)
        self._last_arm_count = len(arm_map)
        state_entries: list[str] = []
        for alias, dev_name in arm_map.items():
            fb = obs.devices[dev_name]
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
                f'"{alias}":{{"ee_pose":[{values}],"gripper":{grip:.3f}}}'
            )

        state_text = "\nState: {" + ",".join(state_entries) + "}"
        if (
            self._metadata.get("report_short_moves")
            and receipt is not None
            and receipt.accepted
            and receipt.status == "short"
        ):
            detail_bits: list[str] = []
            if receipt.stop_reason:
                detail_bits.append(str(receipt.stop_reason))
            if receipt.position_error_m:
                pos_str = ",".join(
                    f"{k}={float(v):.3f}m" for k, v in receipt.position_error_m.items()
                )
                detail_bits.append(f"pos_err({pos_str})")
            if receipt.rotation_error_rad:
                rot_str = ",".join(
                    f"{k}={float(v):.2f}rad"
                    for k, v in receipt.rotation_error_rad.items()
                )
                detail_bits.append(f"rot_err({rot_str})")
            summary = "; ".join(detail_bits) if detail_bits else "step limit reached"
            state_text += (
                f"\nNote: previous move stopped early ({summary}). "
                "Check the updated view and measured state before continuing."
            )
        parts.append(TextPart(text=state_text))
        return FormattedObservation(parts=parts)

    def format_tool_result(
        self, invocation: ParsedInvocation, receipts: list[ExecutionReceipt]
    ) -> str:
        del invocation
        for receipt in receipts:
            if not receipt.accepted:
                detail = receipt.stop_reason or "action rejected"
                prefix = self._rejection_prefix(self._last_arm_count)
                return f"{prefix} Error: {detail}"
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
    def _parse_targets(
        cls,
        arguments: Any,
        *,
        allowed_arms: Sequence[str] = _DUAL_ARMS,
    ) -> dict[str, dict[str, Any]]:
        allowed_set = set(allowed_arms)
        if (
            not isinstance(arguments, dict)
            or not arguments
            or set(arguments) - allowed_set
        ):
            raise ValueError(_act_target_error(allowed_arms))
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
            arm_map = self._resolve_arm_map(spec.arm_names())
            raise ValueError(
                "finished requires an empty argument object"
                if tool_name == "finished"
                else _act_target_error(tuple(arm_map))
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

        arm_map = self._resolve_arm_map(spec.arm_names())
        self._last_arm_count = len(arm_map)
        targets = self._parse_targets(arguments, allowed_arms=tuple(arm_map))

        raw_grip_steps = self._metadata.get("gripper_hold_steps")
        if (
            raw_grip_steps is not None
            and "device" in spec.capabilities.supported_actions
            and len(targets) == 1
        ):
            only_alias, only_target = next(iter(targets.items()))
            if set(only_target) == {"gripper"}:
                grip_steps = max(1, min(200, int(raw_grip_steps)))
                return CompiledDirective(
                    kind="robot_action",
                    action=DeviceAction(
                        request_id=f"{self.name}_{uuid.uuid4().hex[:10]}",
                        expected_state_version=state_version,
                        device=arm_map[only_alias],
                        op="set_gripper",
                        params={"opening": float(only_target["gripper"])},
                        steps=grip_steps,
                    ),
                )

        compiled_arms: dict[str, ArmMoveTarget] = {}

        to_adapter_delta_m = (
            _adapter_tool_offset_m(spec) - GRASP_POINT_OFFSET_M
            if _uses_robodojo_x5_tcp_offset(spec)
            else 0.0
        )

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

            compiled_arms[dev_name] = ArmMoveTarget(
                mode="absolute",
                frame="world",
                waypoints=[
                    MoveWaypoint(
                        pose=pose_obj,
                        gripper=target.get("gripper"),
                    )
                ],
            )

        raw_cap = self._metadata.get(
            "max_control_steps",
            spec.metadata.get("pear_max_control_steps", 100),
        )
        step_cap = max(1, min(500, int(raw_cap)))
        guard_kwargs: dict[str, Any] = {
            "profile": "standard",
            "max_control_steps": step_cap,
        }
        if self._metadata.get("pos_tol_m") is not None:
            guard_kwargs["pos_tol_m"] = float(self._metadata["pos_tol_m"])
        if self._metadata.get("rot_tol_rad") is not None:
            guard_kwargs["rot_tol_rad"] = float(self._metadata["rot_tol_rad"])
        if self._metadata.get("settle") is not None:
            guard_kwargs["settle"] = bool(self._metadata["settle"])
        return CompiledDirective(
            kind="robot_action",
            action=MoveAction(
                request_id=f"{self.name}_{uuid.uuid4().hex[:10]}",
                expected_state_version=state_version,
                space="eef_pose",
                arms=compiled_arms,
                guard=MotionGuard(**guard_kwargs),
            ),
        )
