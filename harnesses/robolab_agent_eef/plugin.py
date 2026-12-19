"""NVIDIA RoboLab Astranomy Agent-EEF HarnessCompiler plugin for harbor-rua.

Faithful Harbor RUA port of NVIDIA SRL's official SOTA direct-robot-control harness
from NVlabs/RoboLab (``policies/ai_native/common/agent_eef.py``,
``policies/ai_native/common/prompts.py``, and ``policies/ai_native/agentic/session.py``,
Apache-2.0):

- Single bounded tool ``execute_eef_target(target|targets, steps, reason)`` applying
  one complete absolute EEF target for 1..5 control steps at 15 Hz (no trajectory
  interpolation; executed via ``ChunkAction(space="eef_pose")`` when supported, with
  ``MoveAction`` fallback).
- Exact Robotiq ``base_link`` flange <-> RUA fingertip ``grasp_site_pose`` conversion
  using ``spec.devices[i].metadata`` (``grasp_site_offset_in_eef_m`` and
  ``eef_offset_rot_wxyz``), so ``gripper_camera_geometry_prompt`` coordinates match
  DROID's native ``ee_pos`` / ``ee_quat`` to floating-point precision.
- Strict pre-step validation of step bounds (1..5), translation (<= 0.05 m), rotation
  (<= 0.35 rad), finite values, nonzero quaternions, and boolean gripper targets;
  violations raise ``ValueError`` so ``robot-1`` returns corrective feedback without
  advancing simulation.
- Persistent multi-turn observation formatting with 640 px JPEG-85 camera frames and
  exact ``agent-eef`` JSON policy payload (no privileged ground-truth / subtask leakage).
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
    angular_distance_rad,
    normalize_quaternion,
    quat_conjugate,
    quat_multiply,
    quat_rotate_vec,
)
from harbor_rua.contracts.actions import (
    ArmChunkTrack,
    ArmMoveTarget,
    ChunkAction,
    MotionGuard,
    MoveAction,
    MoveWaypoint,
    PoseSE3,
)
from harbor_rua.contracts.embodiment import (
    DeviceSpec,
    EmbodimentSpec,
    QuatWXYZ,
    Vec3,
)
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

# ---------------------------------------------------------------------------
# Verbatim official NVIDIA RoboLab Astranomy prompt blocks (Apache-2.0)
# Source: NVlabs/RoboLab policies/ai_native/common/prompts.py & agent_eef.py
# ---------------------------------------------------------------------------

RPY_CONVENTION = "extrinsic xyz fixed-axis roll/pitch/yaw, degrees"

DROID_ROBOT_PROMPT = (
    "You control a simulated DROID robot, which is a Franka Panda arm with a "
    "Robotiq 2F-85 gripper."
)

DROID_EEF_FRAME_PROMPT = (
    "DROID uses a fixed robot-root Cartesian frame: +x points forward from the robot base across the "
    "tabletop, +y points to the robot's left, and +z points upward away from the tabletop. EEF position "
    "coordinates and Cartesian motion targets use these fixed axes; they do not rotate with the gripper. "
    "The ee_pos/ee_quat fields and EEF action poses describe the Robotiq base_link at the gripper mount "
    "flange, not the fingertip center. The eef_pos/eef_quat fields describe a separate rotated compatibility "
    "frame and are not the EEF action-pose convention. Quaternions describe the orientation of the local "
    "base_link axes in the robot-root frame. Positive roll, pitch, and yaw follow the right-hand rule about "
    "the fixed robot-root +x, +y, and +z axes."
)

GENERIC_EEF_FRAME_PROMPT = (
    "EEF position coordinates and Cartesian motion targets use each end effector's named fixed root-frame "
    "axes; they are not local translations along axes that rotate with the gripper. Positive roll, pitch, "
    "and yaw follow the right-hand rule about the fixed root-frame +x, +y, and +z axes."
)

DROID_GRIPPER_GEOMETRY_PROMPT = """GRIPPER GEOMETRY
The action pose and ee_pos/ee_quat locate the Robotiq base_link mounting flange.
The finger pads extend along flange-local +X. The two opposing pads are
separated along flange-local Y; closing reduces this separation. These local
directions rotate with ee_quat, while action x/y/z remain robot-root axes.

The following approximate linkage geometry gives the midpoint between the
pad centers, t_pad=[d,0,0] metres in the flange frame, and the inner-face gap.
g is measured gripper_pos[0], normalized closure (0=open, 1=fully closed).
It is different from the binary gripper action requesting open or closed.
g       d (metres)    inner-face gap (metres)
0.00    0.13010       0.0850
0.25    0.13651       0.0666
0.50    0.14101       0.0461
0.75    0.14343       0.0242
1.00    0.14366       0.0018
Interpolate for intermediate openings. Contact can deflect the linkage; these
are geometric reference values, not exact contact locations or a grasp detector.

Use p_pad = p_flange + R(ee_quat) * t_pad, and choose a flange target with
p_flange_target = desired_pad_position - R(target_quaternion) * t_pad.
For the downward wxyz quaternion [0.7071,0,0.7071,0], local +X points downward
and local Y points along robot-root +Y. With open fingers, the pads are about
0.13010 m below the flange and have essentially the same robot-root x/y.
For example, an illustrative desired pad midpoint [0.40,0.10,0.05] m requires
a flange target near [0.40,0.10,0.18010] m at that orientation and opening.
At identity quaternion [1,0,0,0], the same local offset points along robot-root
+X instead: the flange target for that illustrative pad position is
[0.26990,0.10,0.05] m. Use the rotation for other orientations.
These examples describe coordinate conversion, not the current object's pose."""

DROID_CAMERA_GEOMETRY_PROMPT = """CAMERA CALIBRATION AND TILT
These are the nominal fixed DROID RGB camera extrinsics. p_parent = t + R(q)*p_camera;
each t is in metres, and each q is wxyz (normalize before computing R).
OpenGL camera coordinates have +X image-right, +Y image-up, and -Z viewing-forward.
Do not treat camera/image axes as robot-root action axes.

Camera                       Parent      t                       q (wxyz)
wrist_cam                    flange      [0.011,-0.031,-0.074]    [-0.420,0.570,0.576,-0.409]
over_shoulder_left_camera     robot_root  [0.05,0.57,0.66]         [-0.393,-0.195,0.399,0.805]
over_shoulder_right_camera    robot_root  [0.05,-0.57,0.66]        [0.805,0.399,-0.195,-0.393]

For wrist_cam: p_camera_root = ee_pos + R(ee_quat)*t;
R_camera_root = R(ee_quat)*R(q). Its pose relative to the flange stays fixed.
The shoulder cameras stay fixed in robot-root space, so their flange-relative
extrinsics change with the arm: t_camera_flange = R(ee_quat)^T*(t_camera_root-ee_pos),
R_camera_flange = R(ee_quat)^T*R(q_camera_root). Use the pose from the same image's
observation, not a newer pose when interpreting a historical image.

The wrist viewing direction in flange coordinates is approximately
[0.94976,-0.00763,0.31288]: 18.24 degrees away from the gripper's local +X approach
axis. At the downward gripper quaternion [0.7071,0,0.7071,0], this viewing direction
is approximately [0.31288,-0.00763,-0.94976] in robot-root coordinates. It looks
forward as well as down; the camera also has a lateral mounting offset.

Projection uses normalized image coordinates u=0 at left, v=0 at top; the optical
center is (0.5,0.5). For a point [X,Y,Z] in OpenGL camera coordinates with Z<0:
u = 0.5 + fx_norm*X/(-Z); v = 0.5 - fy_norm*Y/(-Z).
wrist_cam: fx_norm=0.520833333, fy_norm=0.925925926.
Both shoulder cameras: fx_norm=0.390625, fy_norm=0.694444444.
These normalized intrinsics apply to the full uncropped RGB images at any
aspect-preserving resize. They use each individual camera image, not the video mosaic.

For the wrist image, project the pad midpoint with
p_pad_camera = R(q_wrist)^T*([d,0,0]-t_wrist), using d from the gripper table.
With open fingers this projects near (u,v)=(0.625,0.721), not image center;
at full closure it is near (0.614,0.676). These are approximate projections of
the pad midpoint, not universal object-center targets or a contact detector.
The selected contact region may differ from the object's visible top/centroid.

An object centered at (0.5,0.5) is not necessarily between the pads.
The relation between image coordinates and robot-root coordinates depends on
depth and orientation. A pixel alone gives a ray, not a unique 3D position."""

_CAMERA_ROLE_PRIORITY: dict[str, int] = {
    "overhead": 0,
    "ego": 0,
    "front": 1,
    "side": 2,
    "external": 2,
    "wrist": 3,
    "eye_in_hand": 3,
}

_DROID_DEFAULT_CAMERA_ORDER: tuple[str, ...] = (
    "over_shoulder_left_camera",
    "over_shoulder_right_camera",
    "wrist_cam",
)


def _is_droid_spec(spec: EmbodimentSpec) -> bool:
    return (
        spec.integration == "robolab" or "droid" in (spec.embodiment_id or "").lower()
    )


def _device_flange_transform(
    dev_spec: DeviceSpec | None,
) -> tuple[Vec3, QuatWXYZ] | None:
    """Extract (grasp_offset_in_eef_m, eef_offset_rot_wxyz) when exposed by RoboLab."""
    if dev_spec is None or not isinstance(dev_spec.metadata, dict):
        return None
    raw_offset = dev_spec.metadata.get("grasp_site_offset_in_eef_m")
    raw_rot = dev_spec.metadata.get("eef_offset_rot_wxyz")
    if (
        isinstance(raw_offset, (list, tuple))
        and len(raw_offset) == 3
        and isinstance(raw_rot, (list, tuple))
        and len(raw_rot) == 4
    ):
        offset: Vec3 = (
            float(raw_offset[0]),
            float(raw_offset[1]),
            float(raw_offset[2]),
        )
        rot: QuatWXYZ = normalize_quaternion(
            (float(raw_rot[0]), float(raw_rot[1]), float(raw_rot[2]), float(raw_rot[3]))
        )
        return offset, rot
    return None


def grasp_to_flange_pose(
    grasp_pose: PoseSE3,
    dev_spec: DeviceSpec | None,
) -> tuple[Vec3, QuatWXYZ]:
    """Invert ``grasp_site_pose`` back to Robotiq ``base_link`` flange pose (ee_pos, ee_quat)."""
    tfm = _device_flange_transform(dev_spec)
    if tfm is None:
        return grasp_pose.position, normalize_quaternion(grasp_pose.quaternion)
    grasp_offset_in_eef, eef_offset_rot = tfm
    eef_quat = normalize_quaternion(grasp_pose.quaternion)
    offset_world = quat_rotate_vec(eef_quat, grasp_offset_in_eef)
    flange_pos: Vec3 = (
        grasp_pose.position[0] - offset_world[0],
        grasp_pose.position[1] - offset_world[1],
        grasp_pose.position[2] - offset_world[2],
    )
    flange_quat = normalize_quaternion(
        quat_multiply(eef_quat, quat_conjugate(eef_offset_rot))
    )
    return flange_pos, flange_quat


def flange_to_grasp_pose(
    flange_pos: Vec3,
    flange_quat: QuatWXYZ,
    dev_spec: DeviceSpec | None,
) -> PoseSE3:
    """Map Robotiq ``base_link`` flange target into canonical RUA ``grasp_site_pose``."""
    q_flange = normalize_quaternion(flange_quat)
    tfm = _device_flange_transform(dev_spec)
    if tfm is None:
        return PoseSE3(position=flange_pos, quaternion=q_flange)
    grasp_offset_in_eef, eef_offset_rot = tfm
    eef_quat = normalize_quaternion(quat_multiply(q_flange, eef_offset_rot))
    offset_world = quat_rotate_vec(eef_quat, grasp_offset_in_eef)
    grasp_pos: Vec3 = (
        flange_pos[0] + offset_world[0],
        flange_pos[1] + offset_world[1],
        flange_pos[2] + offset_world[2],
    )
    return PoseSE3(position=grasp_pos, quaternion=eef_quat)


def quat_to_extrinsic_xyz_deg(q: QuatWXYZ) -> tuple[float, float, float]:
    """Convert ``quat_wxyz`` to extrinsic XYZ roll/pitch/yaw in degrees, ``(-180, 180]``."""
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
        deg = (math.degrees(rad) + 180.0) % 360.0 - 180.0
        deg = 180.0 if deg == -180.0 else deg
        val = round(deg, 4)
        out.append(0.0 if val == 0.0 else val)
    return (out[0], out[1], out[2])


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


def _resize_jpeg_if_available(
    raw_bytes: bytes,
    *,
    image_size: int,
    jpeg_quality: int,
) -> tuple[bytes, str] | None:
    """Match official Agent-EEF image encoding (aspect-preserving thumbnail + JPEG)."""
    try:
        pil_image: Any = importlib.import_module("PIL.Image")
    except ImportError:
        return None
    with pil_image.open(io.BytesIO(raw_bytes)) as img:
        rgb = img.convert("RGB")
        resampling = getattr(pil_image, "Resampling", pil_image)
        rgb.thumbnail((image_size, image_size), resampling.BILINEAR)
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=jpeg_quality)
        return buf.getvalue(), "image/jpeg"


def _eef_target_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "position": {
                "type": "array",
                "items": {"type": "number"},
                "minItems": 3,
                "maxItems": 3,
                "description": (
                    "Absolute EEF position [x, y, z] in metres in its fixed robot-root frame."
                ),
            },
            "quaternion_wxyz": {
                "type": "array",
                "items": {"type": "number"},
                "minItems": 4,
                "maxItems": 4,
                "description": "Absolute unit EEF orientation quaternion [w, x, y, z].",
            },
            "gripper_closed": {"type": "boolean"},
        },
        "required": ["position", "quaternion_wxyz", "gripper_closed"],
        "additionalProperties": False,
    }


def build_agent_eef_tool_schemas(
    arm_names: Sequence[str],
    *,
    max_target_steps: int = 5,
) -> list[dict[str, Any]]:
    """Build the official ``execute_eef_target`` OpenAI tool schema."""
    names = [str(n) for n in arm_names if str(n).strip()]
    if not names:
        raise ValueError("robolab_agent_eef requires at least 1 arm")
    if len(names) == 1:
        target_property: dict[str, Any] = _eef_target_schema()
        target_key = "target"
        target_desc = f"Complete absolute target for {names[0]}."
    else:
        target_property = {
            "type": "object",
            "properties": {name: _eef_target_schema() for name in names},
            "required": list(names),
            "additionalProperties": False,
        }
        target_key = "targets"
        target_desc = "Complete absolute target for every named end effector."
    target_property = dict(target_property)
    target_property["description"] = target_desc
    return [
        {
            "type": "function",
            "function": {
                "name": "execute_eef_target",
                "description": (
                    f"Apply one fixed absolute EEF target for 1 to {max_target_steps} "
                    "simulator control steps. The host replans local IK from measured "
                    "robot state before every step."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        target_key: target_property,
                        "steps": {
                            "type": "integer",
                            "minimum": 1,
                            "maximum": max_target_steps,
                        },
                        "reason": {
                            "type": "string",
                            "description": "Concise visible evidence and purpose of this target.",
                        },
                    },
                    "required": [target_key, "steps", "reason"],
                    "additionalProperties": False,
                },
            },
        }
    ]


class RobolabAgentEEFHarness:
    """Official NVIDIA RoboLab Astranomy Agent-EEF HarnessCompiler plugin."""

    def __init__(self, config: HarnessConfig | None = None) -> None:
        self._config = config
        self.name: str = config.name if config is not None else "robolab_agent_eef"
        self.version: str = config.version if config is not None else "0.1.1"
        self.response_mode: Literal["tool_calls", "json_block", "text"] = "tool_calls"
        self.max_image_turns: int | None = (
            config.context.max_image_turns if config is not None else None
        )
        self.sampling: ModelSamplingConfig = (
            config.sampling
            if config is not None
            else ModelSamplingConfig(
                parallel_tool_calls=False,
                preserve_reasoning_in_history=True,
                max_consecutive_format_errors=20,
                format_error_template=(
                    "Action rejected; simulator was not stepped. Error: {error}"
                ),
            )
        )
        self._requirements: HarnessRequirements = (
            config.requirements.to_requirements()
            if config is not None
            else HarnessRequirements(
                required_actions=frozenset({"move"}),
                required_move_spaces=frozenset({"eef_pose"}),
                min_arms=1,
            )
        )
        meta: dict[str, Any] = (
            dict(config.metadata)
            if config is not None and isinstance(config.metadata, dict)
            else {}
        )
        self._metadata = meta
        self._prompt_family: str = str(
            meta.get("prompt_family") or "gripper_camera_geometry_prompt"
        ).strip()
        if self._prompt_family not in ("baseline", "gripper_camera_geometry_prompt"):
            raise ValueError(
                f"Unknown Agent-EEF prompt_family: {self._prompt_family!r}"
            )
        self._control_hz_override: float | None = (
            float(meta["control_hz"]) if meta.get("control_hz") is not None else None
        )
        self._max_target_steps: int = max(
            1, min(5, int(meta.get("max_target_steps", 5)))
        )
        self._max_translation_m: float = float(meta.get("max_translation_m", 0.05))
        self._max_rotation_rad: float = float(meta.get("max_rotation_rad", 0.35))
        self._image_size: int = max(128, min(2048, int(meta.get("image_size", 640))))
        self._jpeg_quality: int = max(1, min(100, int(meta.get("jpeg_quality", 85))))
        self._check_workspace_bounds: bool = bool(
            meta.get("check_workspace_bounds", False)
        )
        self._motion_feedback: bool = bool(meta.get("motion_feedback", True))
        self._camera_order: list[str] | None = (
            list(config.observation.camera_order)
            if config is not None and config.observation.camera_order
            else None
        )
        self._last_obs: RobotObservation | None = None
        self._last_feedback: str | None = None
        self._last_goal: str = ""
        self._last_native_steps: int | None = None
        self._last_commanded_flange: dict[str, tuple[Vec3, QuatWXYZ, bool]] | None = (
            None
        )

    @property
    def config(self) -> HarnessConfig | None:
        return self._config

    def for_task(self, task: str | None) -> RobolabAgentEEFHarness:
        del task
        return self

    def requirements(self) -> HarnessRequirements:
        return self._requirements

    def _effective_prompt_family(self, spec: EmbodimentSpec) -> str:
        if self._prompt_family == "gripper_camera_geometry_prompt" and _is_droid_spec(
            spec
        ):
            return "gripper_camera_geometry_prompt"
        return "baseline"

    def _effective_control_hz(self, spec: EmbodimentSpec) -> float:
        if spec.control_frequency_hz and spec.control_frequency_hz > 0:
            return float(spec.control_frequency_hz)
        return self._control_hz_override or 15.0

    def _device_map(self, spec: EmbodimentSpec) -> dict[str, DeviceSpec]:
        return {dev.name: dev for dev in spec.devices}

    def _resolve_camera_names(
        self,
        available_names: Sequence[str],
        spec: EmbodimentSpec,
    ) -> list[str]:
        available = list(dict.fromkeys(available_names))
        available_set = set(available)
        ordered: list[str] = []

        if self._camera_order:
            for name in self._camera_order:
                if name in available_set and name not in ordered:
                    ordered.append(name)

        if not ordered and _is_droid_spec(spec):
            for name in _DROID_DEFAULT_CAMERA_ORDER:
                if name in available_set and name not in ordered:
                    ordered.append(name)

        if not ordered:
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
        return ordered

    def render_system_prompt(
        self, spec: EmbodimentSpec, *, instruction: str = ""
    ) -> str:
        del instruction
        is_droid = _is_droid_spec(spec)
        prompt_family = self._effective_prompt_family(spec)
        control_hz = self._effective_control_hz(spec)
        arm_names = spec.arm_names()
        names = ", ".join(arm_names)
        dev_map = self._device_map(spec)

        bounds_parts: list[str] = []
        if self._check_workspace_bounds:
            for arm_name in arm_names:
                dev = dev_map.get(arm_name)
                if (
                    dev is not None
                    and dev.workspace_min_m is not None
                    and dev.workspace_max_m is not None
                ):
                    lo = dev.workspace_min_m
                    hi = dev.workspace_max_m
                    bounds_parts.append(
                        f"{arm_name}: x [{lo[0]}, {hi[0]}], y [{lo[1]}, {hi[1]}], "
                        f"z [{lo[2]}, {hi[2]}]"
                    )
        bounds_prompt = (
            f"Position bounds are {'; '.join(bounds_parts)}. " if bounds_parts else ""
        )

        intro = (
            f"{DROID_ROBOT_PROMPT} Control it one motion at a time"
            if is_droid
            else "Control the robot one motion at a time"
        )
        frame_prompt = DROID_EEF_FRAME_PROMPT if is_droid else GENERIC_EEF_FRAME_PROMPT

        prompt = (
            f"{intro} using the supplied RGB views and measured end-effector state. "
            f"The named end effectors are: {names}. Call exactly one tool per turn, then you will see the result. "
            "Each end effector has its own fixed root frame, so the same world direction can have different signs. "
            f"{frame_prompt} "
            "Positions are metres and orientations are unit quaternions in wxyz order. Grippers are explicit booleans. "
            f"{bounds_prompt}Call execute_eef_target with one COMPLETE absolute target and 1 to "
            f"{self._max_target_steps} control steps at {control_hz:g} Hz. The fixed target is reused for every selected step; "
            "you do not provide a trajectory and the host does not interpolate. The target must be within "
            f"{self._max_translation_m:g} m translation and {self._max_rotation_rad:g} rad rotation of the latest measured EEF pose. "
            "After the short segment you will receive fresh RGB views and measured state. "
            "Use shorter segments near contact. A gripper command or valid IK result is not proof "
            f"of grasp or task success. Only {'RoboLab' if is_droid else 'the simulator'} decides termination; "
            "there is no model-controlled done action."
        )

        capabilities = (
            "Only the supplied sampled observations and current feedback are available; "
            "no episode archive or notes tools. Built-in shell/code and image-inspection tools "
            "are disabled. Web, MCP, delegation and planning tools are disabled. "
            "Use the robot-action tool to move."
        )

        if prompt_family == "baseline":
            return f"{prompt} {capabilities}"

        prompt = prompt.replace("Use shorter segments near contact. ", "")
        timing = (
            "EXECUTION TIMING\n"
            f"Each selected control step advances simulation by {1.0 / control_hz:.9g} seconds. "
            "The simulator is paused during model inference. execute_eef_target holds the same "
            "absolute target for the selected number of steps; it does not wait until the pose is reached. "
            "At each step the host recomputes local damped least-squares IK from measured state, "
            "limiting the position error used by IK to 0.02 m, the rotation error to 0.1 rad, "
            "and the joint-position increment to 0.05 rad per joint. Actual movement may be smaller. "
            "The requested gripper command is applied at every selected step even if the arm has "
            "not reached the target. Use fresh measured state to assess arrival.\n\n"
            "The geometry_state object in measured_state supplies measured ee_pos, ee_quat (wxyz), "
            "and gripper_pos for the current observation; any measured_state_history entries supply "
            "the corresponding values for their own images. These are robot proprioception, "
            "not object ground-truth poses."
        )
        policy_text = "\n\n".join(
            (
                prompt,
                timing,
                DROID_GRIPPER_GEOMETRY_PROMPT,
                DROID_CAMERA_GEOMETRY_PROMPT,
            )
        )
        return f"{policy_text} {capabilities}"

    def tool_schemas(self, spec: EmbodimentSpec) -> list[dict[str, Any]]:
        return build_agent_eef_tool_schemas(
            spec.arm_names(),
            max_target_steps=self._max_target_steps,
        )

    def _build_measured_state(
        self,
        obs: RobotObservation,
        spec: EmbodimentSpec,
        *,
        prompt_family: str,
    ) -> dict[str, Any]:
        is_droid = _is_droid_spec(spec)
        arm_names = spec.arm_names() or list(obs.devices.keys())
        dev_map = self._device_map(spec)
        effectors: dict[str, Any] = {}
        first_flange: tuple[Vec3, QuatWXYZ, float] | None = None

        for arm_name in arm_names:
            fb = obs.devices[arm_name]
            dev = dev_map.get(arm_name)
            flange_pos, flange_quat = grasp_to_flange_pose(fb.grasp_site_pose, dev)
            rpy_deg = quat_to_extrinsic_xyz_deg(flange_quat)
            # RUA gripper_measured: 1.0=open, 0.0=closed -> RoboLab closure: 0.0=open, 1.0=closed
            rua_open = (
                float(fb.gripper_measured) if fb.gripper_measured is not None else 1.0
            )
            robolab_closure = max(0.0, min(1.0, 1.0 - rua_open))
            gripper_closed = robolab_closure >= 0.5
            if first_flange is None:
                first_flange = (flange_pos, flange_quat, robolab_closure)

            entry: dict[str, Any] = {
                "root_frame": "DROID robot root" if is_droid else spec.world_frame,
                "position_m": [round(v, 6) for v in flange_pos],
                "roll_pitch_yaw_deg": list(rpy_deg),
                "gripper": "closed" if gripper_closed else "open",
            }
            if (
                self._check_workspace_bounds
                and dev is not None
                and dev.workspace_min_m is not None
                and dev.workspace_max_m is not None
            ):
                entry["workspace_min_m"] = list(dev.workspace_min_m)
                entry["workspace_max_m"] = list(dev.workspace_max_m)
            effectors[arm_name] = entry

        measured_state: dict[str, Any] = {
            "embodiment": "droid" if is_droid else spec.embodiment_id,
            "orientation_convention": RPY_CONVENTION,
            "effectors": effectors,
        }
        if (
            prompt_family == "gripper_camera_geometry_prompt"
            and first_flange is not None
        ):
            f_pos, f_quat, closure = first_flange
            measured_state["geometry_state"] = {
                "ee_pos": [float(v) for v in f_pos],
                "ee_quat": [float(v) for v in f_quat],
                "gripper_pos": [float(closure)],
            }
        return measured_state

    def _compute_post_chunk_tracking(
        self,
        obs: RobotObservation,
        spec: EmbodimentSpec,
        commanded: dict[str, tuple[Vec3, QuatWXYZ, bool]],
    ) -> dict[str, dict[str, Any]]:
        """Compute official Agent-EEF ``Post-chunk measured tracking`` metrics."""
        dev_map = self._device_map(spec)
        tracking: dict[str, dict[str, Any]] = {}
        for arm_name, (target_pos, target_quat, target_closed) in commanded.items():
            fb = obs.devices.get(arm_name)
            if fb is None:
                continue
            actual_pos, actual_quat = grasp_to_flange_pose(
                fb.grasp_site_pose, dev_map.get(arm_name)
            )
            trans_err = math.sqrt(
                (target_pos[0] - actual_pos[0]) ** 2
                + (target_pos[1] - actual_pos[1]) ** 2
                + (target_pos[2] - actual_pos[2]) ** 2
            )
            rot_err = angular_distance_rad(target_quat, actual_quat)
            rua_open = (
                float(fb.gripper_measured) if fb.gripper_measured is not None else 1.0
            )
            actual_closed = max(0.0, min(1.0, 1.0 - rua_open)) >= 0.5
            tracking[arm_name] = {
                "translation_error_m": float(trans_err),
                "rotation_error_rad": float(rot_err),
                "measured_gripper_closed": actual_closed,
                "commanded_gripper_closed": target_closed,
            }
        return tracking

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

        if turn_index == 0:
            self._last_native_steps = None
            self._last_commanded_flange = None
            self._last_feedback = None

        if turn_index == 0 or not self._last_goal:
            if obs.instruction.strip():
                self._last_goal = obs.instruction.strip()
            elif obs.detailed_instruction and obs.detailed_instruction.strip():
                self._last_goal = obs.detailed_instruction.strip()
            else:
                self._last_goal = (instruction or "").strip()

        prompt_family = self._effective_prompt_family(spec)
        control_hz = self._effective_control_hz(spec)
        cam_names = self._resolve_camera_names(list(obs.cameras.keys()), spec)
        measured_state = self._build_measured_state(
            obs, spec, prompt_family=prompt_family
        )

        cur_steps = int(obs.native_steps)
        if receipt is not None and receipt.accepted and receipt.executed_native_steps:
            interval_count = max(1, int(receipt.executed_native_steps))
        elif (
            self._last_native_steps is not None and cur_steps > self._last_native_steps
        ):
            interval_count = cur_steps - self._last_native_steps
        else:
            interval_count = 1
        self._last_native_steps = cur_steps

        commanded_prev = self._last_commanded_flange
        self._last_commanded_flange = None

        feedback: str | None = None
        if receipt is not None:
            if not receipt.accepted:
                detail = receipt.stop_reason or "action rejected"
                feedback = (
                    f"Action rejected; simulator was not stepped. Error: {detail}"
                )
            elif self._motion_feedback:
                n_steps = int(receipt.executed_native_steps or 0)
                if n_steps > 0:
                    base_fb = (
                        f"Executed fixed EEF target for {n_steps} control "
                        f"step{'s' if n_steps != 1 else ''}; inspect the fresh "
                        "measured pose and RGB views before the next target."
                    )
                    if commanded_prev:
                        tracking = self._compute_post_chunk_tracking(
                            obs, spec, commanded_prev
                        )
                        if tracking:
                            base_fb += " Post-chunk measured tracking: " + json.dumps(
                                tracking,
                                allow_nan=False,
                                separators=(",", ":"),
                            )
                    feedback = base_fb
        elif self._last_feedback and self._motion_feedback:
            base_fb = self._last_feedback
            if commanded_prev:
                tracking = self._compute_post_chunk_tracking(obs, spec, commanded_prev)
                if tracking:
                    base_fb += " Post-chunk measured tracking: " + json.dumps(
                        tracking, allow_nan=False, separators=(",", ":")
                    )
            feedback = base_fb
        self._last_feedback = None

        policy_payload: dict[str, Any] = {
            "style": "agent-eef",
        }
        if turn_index == 0 and self._last_goal:
            policy_payload["goal"] = self._last_goal
        policy_payload.update(
            {
                "input": {
                    "history_length": 1,
                    "camera_names": cam_names,
                    "observation_count": 1,
                    "interval_observation_count": interval_count,
                    "control_steps": [cur_steps],
                    "order": "oldest_first",
                },
                "measured_state": measured_state,
                "control": {
                    "control_hz": control_hz,
                    "max_target_steps": self._max_target_steps,
                    "max_translation_m": self._max_translation_m,
                    "max_rotation_rad": self._max_rotation_rad,
                },
            }
        )
        if prompt_family != "baseline":
            policy_payload["prompt_family"] = prompt_family
        if feedback is not None:
            policy_payload["feedback"] = feedback

        parts: list[ObservationPart] = [
            TextPart(
                text=json.dumps(
                    {"policy": policy_payload},
                    ensure_ascii=False,
                    allow_nan=False,
                )
            )
        ]

        raw_images = camera_images or {}
        for cam_name in cam_names:
            parts.append(
                TextPart(
                    text=(
                        f"Observation 1/1, control step {int(obs.native_steps)}; "
                        f"Camera: {cam_name}"
                    )
                )
            )
            obs_cam = obs.cameras[cam_name]
            cam_bytes = raw_images.get(cam_name)
            passthrough_size = (
                _inspect_jpeg_size(cam_bytes)
                if cam_bytes is not None and obs_cam.image_path
                else None
            )
            if (
                passthrough_size is not None
                and max(passthrough_size) <= self._image_size
            ):
                parts.append(
                    ImagePart(
                        path=obs_cam.image_path,
                        mime_type="image/jpeg",
                        camera_name=cam_name,
                    )
                )
                continue
            encoded = (
                _resize_jpeg_if_available(
                    cam_bytes,
                    image_size=self._image_size,
                    jpeg_quality=self._jpeg_quality,
                )
                if cam_bytes is not None
                else None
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
                        path=obs_cam.image_path,
                        camera_name=cam_name,
                    )
                )

        return FormattedObservation(parts=parts)

    def format_tool_result(
        self, invocation: ParsedInvocation, receipts: list[ExecutionReceipt]
    ) -> str:
        del invocation
        for receipt in receipts:
            if not receipt.accepted:
                detail = receipt.stop_reason or "action rejected"
                return f"Action rejected; simulator was not stepped. Error: {detail}"
        return ""

    def prepare_messages(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return messages

    @staticmethod
    def _finite_vec(value: Any, size: int, name: str) -> tuple[float, ...]:
        if not isinstance(value, (list, tuple)) or len(value) != size:
            raise ValueError(f"{name} must contain {size} finite numbers")
        out: list[float] = []
        for elem in value:
            if (
                isinstance(elem, bool)
                or not isinstance(elem, (int, float))
                or not math.isfinite(float(elem))
            ):
                raise ValueError(f"{name} must contain {size} finite numbers")
            out.append(float(elem))
        return tuple(out)

    @classmethod
    def _unit_quat(cls, value: Any, name: str) -> QuatWXYZ:
        vec = cls._finite_vec(value, 4, name)
        norm = math.sqrt(sum(v * v for v in vec))
        if norm <= 1e-12:
            raise ValueError(f"{name} must be a nonzero quaternion")
        return (vec[0] / norm, vec[1] / norm, vec[2] / norm, vec[3] / norm)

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
            raise ValueError("Expected exactly one execute_eef_target tool call")

        tc = tool_calls[0]
        fn = tc.get("function")
        if not isinstance(fn, dict):
            raise ValueError("Expected exactly one execute_eef_target tool call")

        tool_name = str(fn.get("name") or "")
        call_id = str(tc.get("id") or f"call_{uuid.uuid4().hex[:8]}")
        raw_args = fn.get("arguments")
        try:
            arguments = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        except (TypeError, ValueError) as exc:
            raise ValueError("Tool arguments are not valid JSON") from exc

        if not isinstance(arguments, dict):
            raise ValueError("Tool arguments must be a JSON object")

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
        del result_summary
        if tool_name != "execute_eef_target":
            raise ValueError(f"unexpected agent-eef tool: {tool_name!r}")
        if not isinstance(arguments, dict):
            raise ValueError("tool arguments must be an object")

        arm_names = spec.arm_names()
        if not arm_names:
            raise ValueError("robolab_agent_eef requires at least 1 arm")
        target_key = "target" if len(arm_names) == 1 else "targets"
        if set(arguments) != {target_key, "steps", "reason"}:
            raise ValueError(
                f"execute_eef_target requires exactly {target_key}, steps, and reason"
            )

        steps = arguments["steps"]
        if type(steps) is not int or not 1 <= steps <= self._max_target_steps:
            raise ValueError(
                f"steps must be an integer in [1, {self._max_target_steps}]"
            )
        reason = arguments["reason"]
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("reason must be a nonempty string")

        raw_targets = (
            {arm_names[0]: arguments[target_key]}
            if len(arm_names) == 1
            else arguments[target_key]
        )
        if not isinstance(raw_targets, dict) or set(raw_targets) != set(arm_names):
            raise ValueError(
                "targets must contain every configured end effector exactly once"
            )

        dev_map = self._device_map(spec)
        compiled_grasp_targets: dict[str, tuple[PoseSE3, float]] = {}
        commanded_flange: dict[str, tuple[Vec3, QuatWXYZ, bool]] = {}

        for arm_name in arm_names:
            raw = raw_targets[arm_name]
            if not isinstance(raw, dict) or set(raw) != {
                "position",
                "quaternion_wxyz",
                "gripper_closed",
            }:
                raise ValueError(
                    f"{arm_name} target requires exactly position, quaternion_wxyz, and gripper_closed"
                )
            pos_t = self._finite_vec(raw["position"], 3, f"{arm_name}.position")
            pos_vec: Vec3 = (pos_t[0], pos_t[1], pos_t[2])
            quat_wxyz = self._unit_quat(
                raw["quaternion_wxyz"], f"{arm_name}.quaternion_wxyz"
            )
            gripper_closed = raw["gripper_closed"]
            if type(gripper_closed) is not bool:
                raise ValueError(f"{arm_name}.gripper_closed must be boolean")

            dev = dev_map.get(arm_name)
            if (
                self._check_workspace_bounds
                and dev is not None
                and dev.workspace_min_m is not None
                and dev.workspace_max_m is not None
            ):
                lo = dev.workspace_min_m
                hi = dev.workspace_max_m
                if any(pos_vec[i] < lo[i] or pos_vec[i] > hi[i] for i in range(3)):
                    raise ValueError(
                        f"{arm_name} target lies outside the configured workspace"
                    )

            # Enforce official Agent-EEF per-call displacement bounds against latest measured flange pose.
            if self._last_obs is not None and arm_name in self._last_obs.devices:
                measured_fb = self._last_obs.devices[arm_name]
                meas_pos, meas_quat = grasp_to_flange_pose(
                    measured_fb.grasp_site_pose, dev
                )
                trans_m = math.sqrt(
                    (pos_vec[0] - meas_pos[0]) ** 2
                    + (pos_vec[1] - meas_pos[1]) ** 2
                    + (pos_vec[2] - meas_pos[2]) ** 2
                )
                rot_rad = angular_distance_rad(quat_wxyz, meas_quat)
                if trans_m > self._max_translation_m + 1e-12:
                    raise ValueError(
                        f"{arm_name} target translation {trans_m:.6g} m exceeds "
                        f"{self._max_translation_m:g} m"
                    )
                if rot_rad > self._max_rotation_rad + 1e-12:
                    raise ValueError(
                        f"{arm_name} target rotation {rot_rad:.6g} rad exceeds "
                        f"{self._max_rotation_rad:g} rad"
                    )

            grasp_pose = flange_to_grasp_pose(pos_vec, quat_wxyz, dev)
            # RUA gripper: 0.0=closed, 1.0=open
            rua_gripper = 0.0 if gripper_closed else 1.0
            compiled_grasp_targets[arm_name] = (grasp_pose, rua_gripper)
            commanded_flange[arm_name] = (pos_vec, quat_wxyz, gripper_closed)

        self._last_commanded_flange = commanded_flange
        self._last_feedback = (
            f"Executed fixed EEF target for {steps} control "
            f"step{'s' if steps != 1 else ''}; inspect the fresh measured pose "
            "and RGB views before the next target."
        )

        # Prefer ChunkAction(space="eef_pose") so the fixed target is held for exact
        # `steps` (1..5) control ticks with zero interpolation and zero extra settle steps
        # — matching official Astranomy agent_eef execution semantics bit-for-bit.
        supports_eef_chunk = (
            "chunk" in spec.capabilities.supported_actions
            and "eef_pose" in spec.capabilities.chunk_spaces
        )
        if supports_eef_chunk:
            chunk_arms: dict[str, ArmChunkTrack] = {}
            for arm_name, (pose, rua_grip) in compiled_grasp_targets.items():
                row = [
                    pose.position[0],
                    pose.position[1],
                    pose.position[2],
                    pose.quaternion[0],
                    pose.quaternion[1],
                    pose.quaternion[2],
                    pose.quaternion[3],
                ]
                chunk_arms[arm_name] = ArmChunkTrack(
                    mode="absolute",
                    frame="world",
                    steps=[list(row) for _ in range(steps)],
                    grippers=[rua_grip for _ in range(steps)],
                )
            return CompiledDirective(
                kind="robot_action",
                action=ChunkAction(
                    request_id=f"{self.name}_{uuid.uuid4().hex[:10]}",
                    expected_state_version=state_version,
                    space="eef_pose",
                    pose_encoding="pos_quat_wxyz",
                    settle_at_end=False,
                    arms=chunk_arms,
                ),
            )

        move_arms: dict[str, ArmMoveTarget] = {
            arm_name: ArmMoveTarget(
                mode="absolute",
                frame="world",
                waypoints=[MoveWaypoint(pose=pose, gripper=rua_grip)],
            )
            for arm_name, (pose, rua_grip) in compiled_grasp_targets.items()
        }
        return CompiledDirective(
            kind="robot_action",
            action=MoveAction(
                request_id=f"{self.name}_{uuid.uuid4().hex[:10]}",
                expected_state_version=state_version,
                space="eef_pose",
                arms=move_arms,
                guard=MotionGuard(
                    profile="standard",
                    max_control_steps=steps,
                    settle=False,
                ),
            ),
        )
