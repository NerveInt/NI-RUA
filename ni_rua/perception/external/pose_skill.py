"""features.pose_skill (off by default): a read-only pose-planning tool, pose_plan, for the actor.

The tool exists for an embodiment with one of two grasp conventions (``convention()``), and its results are the
inputs that robot's ``robot_action`` move accepts:

* ``grasp_angles`` (RoboProbe angles_deg, ARX-X5 / LIBERO Panda / RoboTwin): jaw yaws are angles_deg yaws; yaw and
  yaw + 180 close along the same line with symmetric jaws, so they are equivalent and the nearer one is chosen.
* ``jaw_grasp_centre`` (one fixed and one moving jaw, SO-101): jaw yaws are ``fixed_jaw_yaw_deg`` values (the side of
  the grasp centre the fixed jaw stands on, straight-down approach); yaw and yaw + 180 close along the same line with
  the jaws swapped, so they are not equivalent (the arm may reach only one): both are returned, the one nearer the
  arm's measured yaw first, and robot_action mode='reach' answers which the arm reaches. Heights are grasp-centre
  heights, the opening check is ``object_table.jaw_opening_check`` against ``gripper.jaw_grasp``, and posture
  transitions return quaternion_xyzw (the ``tool_basis`` angles_deg of the profile, converted).

On a robot with neither it is absent from the catalogue and the developer instructions whatever the switch says
(enabled()).

The tool computes geometry; it never moves the robot, never edits an action and never stores anything the
model does not see. With the switch off the tool is absent from the catalogue and the developer instructions
are unchanged.

Kinds (request.kind):

* targets: the actor reports, after reading the task's success criteria, whether final object orientation
  matters and, if it does, the absolute end rotation of every object it will move (long-axis yaw in world
  degrees, upright/lying, optional pitch/roll). The tool validates and normalises the values, records them,
  and returns one attention line for task_plan so the decision-boundary reminder carries it. Positions are not
  part of this kind.
* grasp: from one object-table row (by id from the table attached to the latest observation, or copied
  values) the tool returns geometry facts only: the row values, jaws closing across the long axis
  (angles_deg yaw = object yaw +/- 90, the candidate nearer the arm's measured yaw), the opening check against
  the gripper's full opening (EmbodimentProfile.gripper.full_open_aperture_m), the pad height reference (centre z,
  raised only when the fingertips would reach the support) and a one-line self_prompt. The grasp point is left to the actor (a tool's handle, not its centre);
  an optional grasp_point_m + reason is placed relative to the long axis and footprint and logged. The reply
  is an ordinary tool output, so it stays in the following requests (appended, prefix unchanged).
* place: converts an object end yaw into the gripper yaw at release, from either the object's current table
  yaw (held object visible) or its yaw at grasp plus the gripper yaw at grasp.

Angle conventions (ni_rua/robot/model/roboprobe_pose.py): angles_deg = [pitch, roll, yaw]; [0, 0, 0] is top-down with
the jaws opening and closing along world x, and yaw rotates that closing line about world +z, so the closing
line of a top-down grasp lies at yaw (mod 180). object_table yaw_deg is the long-axis yaw in [-90, 90) from
world +x, so closing across the long axis is yaw_deg +/- 90.

Events (internal): pose_skill.targets, pose_skill.grasp, pose_skill.place.
"""
from __future__ import annotations

import json
import math

from ...core.episode_state import StateSlot, slot_get, slot_peek, slot_set
from ...core.pose_math import (
    axis_difference_deg as axis_difference,
    closure_yaws_deg as closure_yaws,
    nearest_yaw_deg as nearest,
    posture_transition_angles_deg as _posture_transition_angles,
    wrap90,
    wrap180,
)
from ...robot.model.grasp_contact import CONTACT_DEPTH_PRESETS_M as _X5_CONTACT_DEPTHS
from . import embodiment_of
from .object_table import ELONGATED_RATIO
from .obs3d import attached_table

POSE_SKILL_GRASPS_SLOT: StateSlot[dict] = StateSlot("pose_skill_grasps", dict, scope="episode")

TOOL_NAME = "pose_plan"
# ARX-X5 value (m), half the 15 mm gripping face: fingertips reach this far below pad_center. The code reads
# profile.gripper.fingertip_beyond_reference_m; the name stays for callers of the default robot.
FINGERTIP_BELOW_PAD_M = -_X5_CONTACT_DEPTHS["fingertip"]
SUPPORT_CLEARANCE_M = 0.002     # m kept between the fingertips and the support when the pad reference is raised
TABLE_COLUMNS = ("id", "centre_m", "top_z", "bottom_z", "length", "width", "yaw_deg", "tilt_deg", "support",
                 "quality")
POSTURES = ("lying", "upright", "any")
EVENT_TARGETS, EVENT_GRASP, EVENT_PLACE = "pose_skill.targets", "pose_skill.grasp", "pose_skill.place"


GRASP_ANGLES, JAW_GRASP_CENTRE = "grasp_angles", "jaw_grasp_centre"


def convention(profile):
    """The grasp convention pose_plan speaks for ``profile``: ``"grasp_angles"`` (preferred when both are accepted),
    ``"jaw_grasp_centre"``, or None (pose_plan unavailable)."""
    inputs = profile.pose_inputs
    if GRASP_ANGLES in inputs:
        return GRASP_ANGLES
    return JAW_GRASP_CENTRE if JAW_GRASP_CENTRE in inputs else None


def enabled(runtime) -> bool:
    """features.pose_skill of the runtime's config on an embodiment with a pose_plan grasp convention
    (``convention()``); False without a config or on any other robot."""
    cfg = getattr(runtime, "config", runtime)
    features = getattr(cfg, "features", cfg)
    return bool(getattr(features, "pose_skill", False)) and convention(embodiment_of(runtime)) is not None


def _mm(value_m):
    """Millimetres as %g (0.088 -> '88', 0.0075 -> '7.5')."""
    return "%g" % round(float(value_m) * 1000.0, 3)


# ------------------------------------------------------------------ public text
_DESCRIPTION = (
    "Read-only pose planning from the object table; no motion, no action edits. kind='targets': record whether final "
    "object orientation matters for this task and, if so, each moved object's absolute end rotation (long-axis yaw "
    "in world degrees, upright or lying, optional pitch/roll); returns attention_text to keep in task_plan attention. "
    "kind='grasp': for one object-table row (object id from the table attached to the latest observation, or copied "
    "row values) returns its geometry facts (centre, top, bottom, length, width, yaw, tilt), angles_deg with the jaws "
    "closing across the long axis (object yaw +/- 90 deg, the candidate nearer the arm's measured yaw), the width "
    "check against the {opening_mm} mm maximum opening, the pad height reference (centre z) and a one-line self_prompt; the "
    "grasp point itself is your choice (an optional grasp_point_m + reason is placed relative to the footprint). "
    "kind='place': converts an object end yaw into "
    "the gripper yaw at release. All values derive from VGGT estimates (not measurements); check them against "
    "current RGB. Angles use robot_action's angles_deg=[pitch,roll,yaw] convention: [0,0,0] is top-down with the "
    "jaws closing along world x; yaw rotates that line about world +z.")

_DESCRIPTION_JAW_CENTRE = (
    "Read-only pose planning from the object table; no motion, no action edits. kind='targets': record whether final "
    "object orientation matters for this task and, if so, each moved object's absolute end rotation (long-axis yaw "
    "in world degrees, upright or lying, optional pitch/roll); returns attention_text to keep in task_plan attention. "
    "kind='grasp': for one object-table row (object id from the table attached to the latest observation, or copied "
    "row values) returns its geometry facts (centre, top, bottom, length, width, yaw, tilt) and the robot_action "
    "grasp_centre_m inputs of the jaw line across the long axis: fixed_jaw_yaw_deg (the side the fixed jaw stands on, "
    "the one nearer the arm's measured yaw), swapped_fixed_jaw_yaw_deg (same line with the jaws swapped; not "
    "equivalent, the arm may reach only one: mode='reach' answers both in one call) and object_width_m (the row "
    "width along that line, m); the opening check against the {max_gap_mm} mm widest jaw gap ({tcp_plane_mm} mm at "
    "grasp_depth_m 0), the grasp-centre height reference (centre z, raised only when the fingertips would reach the "
    "support) and a one-line self_prompt; the grasp point itself is your choice (an optional grasp_point_m + reason is "
    "placed relative to the footprint). kind='place': converts an object end yaw into the fixed_jaw_yaw_deg at "
    "release, and for lying <-> upright into release quaternion_xyzw. All values derive from VGGT estimates (not "
    "measurements); check them against current RGB. fixed_jaw_yaw_deg is degrees about frame +z from +x with the "
    "approach straight down (0: fixed jaw toward +x of the centre).")

_NUMBER3 = dict(type="array", items=dict(type="number"), minItems=3, maxItems=3)
ROW_SCHEMA = dict(type="object", additionalProperties=False,
    description="Copied object-table values when no attached-table id applies (e.g. an on-demand geometry_query table).",
    properties=dict(centre_m=dict(_NUMBER3), top_z=dict(type="number"), bottom_z=dict(type="number"),
                    length=dict(type="number", minimum=0), width=dict(type="number", minimum=0),
                    yaw_deg=dict(type="number"), tilt_deg=dict(type=["number", "null"])),
    required=["centre_m", "length", "width", "yaw_deg"])
TARGET_SCHEMA = dict(type="object", additionalProperties=False,
    properties=dict(
        object=dict(type="string", description="Object-table id at planning time and/or a short visible label."),
        destination=dict(type="string", description="Short description of where it goes (no coordinates needed)."),
        yaw_deg=dict(type=["number", "null"], description="Required end yaw of the object's long axis in world "
                     "degrees (any value; normalised to [-90, 90) because the long axis is symmetric); null when "
                     "yaw does not matter."),
        posture=dict(type="string", enum=list(POSTURES), description="lying = long axis horizontal (tilt ~90 deg "
                     "from vertical), upright = long axis vertical, any = not constrained."),
        pitch_deg=dict(type="number"), roll_deg=dict(type="number"),
        tolerance_deg=dict(type="number", minimum=0, maximum=90, description="Allowed yaw deviation; default 10."),
        basis=dict(type="string", description="Evidence: success criterion, fixture orientation, table row.")),
    required=["object", "posture"])
_REQUEST_SCHEMA = dict(type="object", additionalProperties=False, required=["kind"], properties=dict(
    kind=dict(type="string", enum=["targets", "grasp", "place"]),
    needed=dict(type="boolean", description="targets: whether the success criteria constrain final orientation."),
    reason=dict(type="string", description="targets: one-line reason for the needed decision; grasp: why this "
                "grasp point (e.g. handle, rim, centre)."),
    grasp_point_m=dict(type="array", items=dict(type="number"), minItems=2, maxItems=3,
                       description="grasp: optional grasp point you chose (xy or xyz, {frame_id} m); the reply places it "
                       "relative to the object's long axis and footprint."),
    targets=dict(type="array", maxItems=12, items=TARGET_SCHEMA, description="targets: one entry per moved object."),
    object=dict(type="string", description="grasp: object-table id (oN) of the table attached to observation_id; "
                "place: id or label used in targets."),
    observation_id=dict(type="string", description="grasp: observation whose attached table holds object; default "
                        "the latest observation."),
    row=ROW_SCHEMA,
    arm=dict(type="string", enum=["left", "right"], description="grasp/place: arm whose measured yaw selects the "
             "nearer of the two equivalent jaw yaws."),
    target_yaw_deg=dict(type="number", description="place: required object long-axis end yaw (world deg); optional when target_posture='upright'."),
    source_posture=dict(type="string", enum=["lying", "upright"],
                        description="place: object posture at grasp ('lying' horizontal or 'upright' vertical); pair with target_posture for 3D release_angles_deg."),
    target_posture=dict(type="string", enum=["lying", "upright"],
                        description="place: required object posture at release ('lying' or 'upright'); lying <-> upright computes full 3D release_angles_deg=[pitch,roll,yaw] via a 90 deg rotation about the jaw closing line."),
    object_yaw_now_deg=dict(type="number", description="place: held object's long-axis yaw in the latest table."),
    object_yaw_at_grasp_deg=dict(type="number", description="place: object long-axis yaw when it was grasped."),
    gripper_yaw_at_grasp_deg=dict(type="number", description="place: angles_deg yaw used for that grasp; default "
                                  "the yaw of the last pose_plan grasp for this object.")))


def description(profile=None):
    """pose_plan description for ``profile`` (None = the default ARX-X5 robot): with ``grasp_angles`` the opening is
    ``gripper.full_open_aperture_m`` in mm; with ``jaw_grasp_centre`` the gaps are ``gripper.jaw_grasp.max_gap_m`` and
    ``tcp_plane_gap_m`` in mm."""
    profile = profile if profile is not None else embodiment_of(None)
    if convention(profile) == JAW_GRASP_CENTRE:
        jaw_grasp = profile.gripper.jaw_grasp
        return _DESCRIPTION_JAW_CENTRE.format(max_gap_mm=_mm(jaw_grasp.max_gap_m),
                                              tcp_plane_mm=_mm(jaw_grasp.tcp_plane_gap_m))
    return _DESCRIPTION.format(opening_mm=_mm(profile.gripper.full_open_aperture_m))


_JAW_CENTRE_FIELD_HELP = dict(
    arm="grasp/place: arm whose measured fixed-jaw yaw (yaw of its TCP orientation in the fixed_jaw_yaw_deg "
        "convention) orders the two fixed_jaw_yaw_deg candidates, nearer first.",
    source_posture="place: object posture at grasp ('lying' horizontal or 'upright' vertical); pair with "
                   "target_posture for the release quaternion_xyzw.",
    target_posture="place: required object posture at release ('lying' or 'upright'); lying <-> upright returns "
                   "release_quaternion_xyzw and alternative_quaternion_xyzw, a +/-90 deg rotation about the jaw line "
                   "from the straight-down release, with the approach axis each gives (frame unit vector).",
    gripper_yaw_at_grasp_deg="place: fixed_jaw_yaw_deg used for that grasp; default the fixed_jaw_yaw_deg of the "
                             "last pose_plan grasp for this object.")


def request_schema(profile=None):
    """The pose_plan request schema with the frame of grasp_point_m (``profile.frame_id``), the arm ids
    (``profile.arms``) and, with ``jaw_grasp_centre``, the fixed-jaw field help; None = the default ARX-X5 robot."""
    from copy import deepcopy
    profile = profile if profile is not None else embodiment_of(None)
    schema = deepcopy(_REQUEST_SCHEMA)
    point = schema["properties"]["grasp_point_m"]
    point["description"] = point["description"].format(frame_id=profile.frame_id)
    schema["properties"]["arm"]["enum"] = list(profile.arms)
    if convention(profile) == JAW_GRASP_CENTRE:
        for field, text in _JAW_CENTRE_FIELD_HELP.items():
            schema["properties"][field]["description"] = text
    return schema


def __getattr__(name):
    """Default-robot (ARX-X5 profile) renderings under their historical names, built on first access:
    ``DESCRIPTION``, ``REQUEST_SCHEMA`` and ``MAX_OPENING_M`` (m; the profile's single full opening, design 13 V-D)."""
    if name == "DESCRIPTION":
        return description()
    if name == "REQUEST_SCHEMA":
        return request_schema()
    if name == "MAX_OPENING_M":
        return embodiment_of(None).gripper.full_open_aperture_m
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def definition(profile=None):
    """Public tool definition of pose_plan for ``profile`` (None = the default ARX-X5 robot; the input field guide
    is added by tools.definitions)."""
    return dict(type="function", name=TOOL_NAME, description=description(profile),
                inputSchema=dict(type="object", additionalProperties=False, required=["request"],
                                 properties=dict(request=request_schema(profile))))


INSTRUCTIONS = """
## Pose planning (pose_plan)
Read the task's success criteria to check whether the final orientation of moved objects matters (insertion,
hanging, placing onto a fixture or slot, aligning, standing upright or lying flat). When final orientation matters,
estimate each moved object's end rotation (long-axis yaw in world degrees, upright or lying, pitch/roll) from the
attached object table and destination fixture; you may record them with
pose_plan(request={kind:'targets', needed:true, targets:[...]}) and keep the returned attention_text in a task_plan
attention entry so the final waypoint reaches this rotation (for pure transport where orientation is free, either
skip pose_plan or call kind:'targets' with needed:false).
Notice that the attached object_table already provides inline `grasp_hints` (`across_yaw_deg = yaw_deg +/- 90`,
`pad_z_m`, `opening_check`) for every object with zero extra tool turns, and `robot_action(mode='preview')`
automatically audits jaw-to-long-axis alignment, grasp Z height, and grip_guard width in `grasp_3d_review`.
You can use `grasp_hints` directly in `robot_action`, or call pose_plan(request={kind:'grasp', object:'oN', arm,
grasp_point_m, reason}) on demand when you want to verify a specific off-centre grasp point (such as a tool's
handle or rim) or select the candidate nearer the arm's measured yaw. Jaws closing along the long axis of an
elongated object rarely lift it. Before releasing an object that requires a target yaw or a 3D posture transition
(such as standing a lying tube/pen upright via source_posture:'lying', target_posture:'upright'), call
pose_plan(request={kind:'place', ...}) for the release yaw and full 3D release_angles_deg=[pitch,roll,yaw], and
lower close to the support before opening.
"""

INSTRUCTIONS_JAW_CENTRE = """
## Pose planning (pose_plan)
Read the task's success criteria to check whether the final orientation of moved objects matters (insertion,
hanging, placing onto a fixture or slot, aligning, standing upright or lying flat). When final orientation matters,
estimate each moved object's end rotation (long-axis yaw in world degrees, upright or lying, pitch/roll) from the
attached object table and destination fixture; you may record them with
pose_plan(request={kind:'targets', needed:true, targets:[...]}) and keep the returned attention_text in a task_plan
attention entry so the final waypoint reaches this rotation (for pure transport where orientation is free, either
skip pose_plan or call kind:'targets' with needed:false).
The attached object_table already gives every graspable row `jaw_lines` (two fixed_jaw_yaw_deg per line and the
object_width_m along it) and `grasp_centre_z_m` with zero extra tool turns. Call pose_plan(request={kind:'grasp',
object:'oN', arm, grasp_point_m, reason}) on demand to place an off-centre grasp point (a tool's handle or rim) or to
order the two fixed_jaw_yaw_deg of the line across the long axis by the arm's measured yaw. The two yaws of a line
swap the jaws and the arm may reach only one. Before releasing an object that requires a target yaw or a posture
transition (lying -> upright via source_posture:'lying', target_posture:'upright'), call
pose_plan(request={kind:'place', ...}) for the release fixed_jaw_yaw_deg or quaternion_xyzw, and lower close to the
support before opening.
"""


def instructions(features, profile=None) -> str:
    """The developer instructions of the profile's convention (``INSTRUCTIONS`` for ``grasp_angles``,
    ``INSTRUCTIONS_JAW_CENTRE`` for ``jaw_grasp_centre``) when features.pose_skill is on; '' otherwise or on a robot
    without either convention (the tool is then absent too, see enabled()). ``profile`` None = the default ARX-X5."""
    profile = profile if profile is not None else embodiment_of(None)
    if not bool(getattr(features, "pose_skill", False)):
        return ""
    return {GRASP_ANGLES: INSTRUCTIONS, JAW_GRASP_CENTRE: INSTRUCTIONS_JAW_CENTRE}.get(convention(profile), "")


# ------------------------------------------------------------------ geometry
def _num(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def row_from_table(table, object_id):
    """Dict of one row of an attached table (columns as in object_table.COLUMNS); None when absent."""
    if not isinstance(table, dict):
        return None
    columns = list(table.get("columns") or [])
    for row in table.get("rows") or []:
        if isinstance(row, (list, tuple)) and row and row[0] == object_id:
            return dict(zip(columns, row))
    return None


def grasp_facts(
    row,
    *,
    measured_yaw=None,
    support_z=None,
    object_id=None,
    grasp_point=None,
    reason=None,
    profile=None,
    tool_basis=None,
):
    """Geometry facts for a grasp of one table row; the grasp point stays the caller's choice. Pure function.

    ``profile``: the run's EmbodimentProfile (None = default robot); its ``convention()`` names the fields:

    * ``grasp_angles``: the opening check uses ``gripper.full_open_aperture_m`` (m; ``tight`` within
      object_table.OPENING_TIGHT_MARGIN_M), reported as ``max_opening_m``; ``jaws.angles_deg`` is the candidate
      nearer ``measured_yaw`` and ``jaws.equivalent_yaw_deg`` the other; the height is ``pad_z_reference_m``.
    * ``jaw_grasp_centre``: the opening check is ``object_table.jaw_opening_check`` (``ok`` | ``tight`` |
      ``beyond_parallel_range`` | ``too_wide``) against ``gripper.jaw_grasp``, reported as ``max_gap_m``;
      ``jaws.fixed_jaw_yaw_deg`` is the candidate nearer ``measured_yaw`` and ``jaws.swapped_fixed_jaw_yaw_deg`` the
      other (jaws swapped, not equivalent), with ``jaws.object_width_m`` (the row width, m, along that line); the
      height is ``grasp_centre_z_reference_m`` (the grasp centre at ``grasp_depth_m`` 0).

    The raised height reference keeps the fingertips (``gripper.fingertip_beyond_reference_m`` beyond the reference)
    ``SUPPORT_CLEARANCE_M`` above the support. Optional ``tool_basis`` (``ToolFrameBasis``) supplies the exact
    ``grasp_angles`` TCP quaternion."""
    from .object_table import OPENING_TIGHT_MARGIN_M, jaw_opening_check
    from ._embodiment_adapter import tool_basis_from_profile_or_spec

    profile = profile if profile is not None else embodiment_of(None)
    jaw_centre = convention(profile) == JAW_GRASP_CENTRE
    jaw_grasp = profile.gripper.jaw_grasp if jaw_centre else None
    max_opening = jaw_grasp.max_gap_m if jaw_centre else profile.gripper.full_open_aperture_m
    fingertip_m = profile.gripper.fingertip_beyond_reference_m
    opening_mm = _mm(max_opening)
    height_name = "grasp centre" if jaw_centre else "pad"
    reference_text = "beyond the TCP origin plane" if jaw_centre else "below pad_center"
    centre = [float(v) for v in row["centre_m"]]
    length, width, yaw = float(row["length"]), float(row["width"]), float(row["yaw_deg"])
    top, bottom, tilt = row.get("top_z"), row.get("bottom_z"), row.get("tilt_deg")
    ratio = length / width if width > 0 else None
    elongated = ratio is not None and ratio >= ELONGATED_RATIO
    upright = _num(tilt) and tilt < 30.0
    candidates = closure_yaws(yaw)
    chosen = nearest(candidates, measured_yaw)
    other = [c for c in candidates if c != chosen][0]
    support = bottom if _num(bottom) else support_z
    pad_z = centre[2]
    floor = float(support) + fingertip_m + SUPPORT_CLEARANCE_M if _num(support) else None
    z_raised = floor is not None and pad_z < floor
    if z_raised:
        pad_z = floor
    notes = []
    if width > max_opening:  # length >= width, so no top-down closing direction spans the whole footprint
        fit = "too_wide"
        notes.append("visible width %.0f mm exceeds the %s mm %s; only a narrower part (rim, handle, edge) "
                     "fits between the jaws" % (width * 1000, opening_mm,
                                                "widest jaw gap" if jaw_centre else "opening"))
    elif jaw_centre and jaw_opening_check(width, jaw_grasp) == "beyond_parallel_range":
        fit = "beyond_parallel_range"
        notes.append("visible width %.0f mm is wider than the %s mm the moving fingertip spans at the TCP origin "
                     "plane; it meets the object behind a centre at grasp_depth_m 0, so give a positive "
                     "grasp_depth_m" % (width * 1000, _mm(jaw_grasp.tcp_plane_gap_m)))
    elif jaw_centre and jaw_opening_check(width, jaw_grasp) == "tight":
        fit = "tight"
        notes.append("visible width %.0f mm leaves under %s mm of the %s mm gap at the TCP origin plane"
                     % (width * 1000, _mm(OPENING_TIGHT_MARGIN_M), _mm(jaw_grasp.tcp_plane_gap_m)))
    elif not jaw_centre and width > max_opening - OPENING_TIGHT_MARGIN_M:
        fit = "tight"
        notes.append("visible width %.0f mm leaves under %s mm of the %s mm opening"
                     % (width * 1000, _mm(OPENING_TIGHT_MARGIN_M), opening_mm))
    else:
        fit = "ok"
    if not elongated:
        notes.append("compact footprint (length/width %s): closing direction matters little" %
                     ("%.2f" % ratio if ratio else "unknown"))
    if upright:
        notes.append("principal axis near vertical (tilt %.0f deg): yaw describes the cross-section only" % tilt)
    if _num(top) and top - centre[2] > 0:
        notes.append("centre z is %.0f mm below the visible top (VGGT tops of small curved objects read 1-3.5 cm "
                     "low; centre z is the better %s reference)" % ((top - centre[2]) * 1000, height_name))
    if z_raised:
        notes.append("%s reference raised to %.3f so the fingertips (%s mm %s) stay %.0f mm above the support"
                     % (height_name, pad_z, _mm(fingertip_m), reference_text, SUPPORT_CLEARANCE_M * 1000))
    quality = row.get("quality")
    if isinstance(quality, str) and quality.startswith("low"):
        notes.append("table quality %s: verify position in RGB first" % quality)
    facts = dict(centre_m=[round(v, 4) for v in centre], top_z=round(float(top), 4) if _num(top) else None,
                 bottom_z=round(float(bottom), 4) if _num(bottom) else None, length=length, width=width,
                 yaw_deg=yaw, tilt_deg=tilt if _num(tilt) else None, quality=quality)
    if jaw_centre:
        jaws = dict(
            fixed_jaw_yaw_deg=chosen,
            swapped_fixed_jaw_yaw_deg=other,
            object_width_m=round(width, 4),
            closing_to_long_axis_deg=round(axis_difference(chosen, yaw), 1),
        )
    else:
        basis = tool_basis if tool_basis is not None else tool_basis_from_profile_or_spec(profile)
        jaws = dict(
            angles_deg=[0.0, 0.0, chosen],
            equivalent_yaw_deg=other,
            closure_yaw_candidates_deg=candidates,
            closing_to_long_axis_deg=round(axis_difference(chosen, yaw), 1),
            tcp_quaternion_wxyz=[round(float(v), 6) for v in basis.angles_deg_to_quat_wxyz(0.0, 0.0, chosen)],
        )
    point = None
    if grasp_point is not None:
        gx, gy = float(grasp_point[0]), float(grasp_point[1])
        ux, uy = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        dx, dy = gx - centre[0], gy - centre[1]
        along, across = dx * ux + dy * uy, -dx * uy + dy * ux
        point = dict(grasp_point_m=[round(float(v), 4) for v in grasp_point], reason=reason,
                     along_long_axis_m=round(along, 4), across_long_axis_m=round(across, 4),
                     within_footprint=abs(along) <= length / 2 + 0.005 and abs(across) <= width / 2 + 0.005)
    label = object_id or "object"
    tilt_text = (", tilt %.0f deg" % tilt) if _num(tilt) else ""
    fit_text = ("width fits the %s mm %s" % (opening_mm, "widest jaw gap" if jaw_centre else "opening")
                if fit == "ok" else notes[0])
    if jaw_centre:
        jaw_text = ("fixed_jaw_yaw_deg %s with object_width_m %.3f closes across the long axis (swapped %s: same line, "
                    "jaws swapped, the arm may reach only one); %s. Grasp centre height reference: centre z %.3f"
                    % (chosen, width, other, fit_text, pad_z))
    else:
        jaw_text = ("angles_deg %s closes across the long axis (equivalent yaw %s); %s. Pad height reference: "
                    "centre z %.3f" % (json.dumps(jaws["angles_deg"]), other, fit_text, pad_z))
    prompt = ("Grasp %s facts: centre %s, top %s, bottom %s, length %.3f, width %.3f m, yaw %.0f deg%s. Jaws: %s. The "
              "grasp point is yours to choose from the image and these numbers (for example a tool's handle rather "
              "than its geometric centre); state it and the reason."
              % (label, json.dumps(facts["centre_m"]), facts["top_z"], facts["bottom_z"], length, width, yaw, tilt_text,
                 jaw_text))
    sizes = dict(max_gap_m=max_opening) if jaw_centre else dict(max_opening_m=max_opening)
    height = {"grasp_centre_z_reference_m" if jaw_centre else "pad_z_reference_m": round(pad_z, 4)}
    return dict(object=object_id, facts=facts, jaws=jaws, **sizes, opening_check=fit, **height,
                length_width_ratio=round(ratio, 2) if ratio else None,
                elongated=elongated, chosen_point=point, notes=notes, self_prompt=prompt,
                basis="object table (VGGT estimate), not a measurement; grasp point chosen by the actor")


def place_conversion(target_yaw, *, gripper_yaw_now=None, object_yaw_now=None, object_yaw_at_grasp=None,
                     gripper_yaw_at_grasp=None, source_posture=None, target_posture=None, tool_basis=None):
    """Gripper yaw (and optional 3D angles_deg for lying<->upright) at release. Pure function.

    The yaws are of one convention (angles_deg yaw, or fixed_jaw_yaw_deg for a ``jaw_grasp_centre`` robot); the
    object's long axis is symmetric, so ``release_yaw_deg`` and ``alternative_yaw_deg`` (+180) give the object the
    same end yaw. ``tool_basis`` (``ToolFrameBasis``, None = the RoboProbe default axes) defines the jaw line of the
    posture transition and the angles_deg it returns."""
    if object_yaw_now is not None and gripper_yaw_now is not None:
        delta = wrap90(float(target_yaw) - float(object_yaw_now))
        base, source = float(gripper_yaw_now), "current gripper yaw + (target - current object yaw)"
    elif object_yaw_at_grasp is not None and gripper_yaw_at_grasp is not None:
        delta = wrap90(float(target_yaw) - float(object_yaw_at_grasp))
        base, source = float(gripper_yaw_at_grasp), "gripper yaw at grasp + (target - object yaw at grasp)"
    else:
        raise ValueError("pose_plan_place_needs_object_yaw_now_with_arm_or_yaws_at_grasp")
    release = wrap180(base + delta)
    alternative = wrap180(release + 180.0)
    reference = gripper_yaw_now if gripper_yaw_now is not None else base
    chosen = nearest([round(release, 1), round(alternative, 1)], reference)
    out = dict(release_yaw_deg=chosen, alternative_yaw_deg=round(alternative if chosen == round(release, 1)
               else release, 1), rotation_from_current_deg=(round(wrap180(chosen - gripper_yaw_now), 1)
               if gripper_yaw_now is not None else None), method=source)
    if source_posture is not None or target_posture is not None:
        out.update(_posture_transition_angles(chosen, source_posture, target_posture, tool_basis=tool_basis))
    return out


def _fixed_jaw_place(conversion, basis):
    """``place_conversion`` output in the ``jaw_grasp_centre`` names: fixed_jaw_yaw_deg yaws, and the two posture
    angles_deg (``basis`` convention) as quaternion_xyzw, each with the frame direction of the approach axis it gives
    (``<name>_approach_axis``, unit vector); which of the two the arm reaches is robot_action mode='reach''s answer."""
    from ...core.pose_math import quat_wxyz_to_matrix, quat_wxyz_to_xyzw

    out = dict(release_fixed_jaw_yaw_deg=conversion["release_yaw_deg"],
               swapped_fixed_jaw_yaw_deg=conversion["alternative_yaw_deg"],
               rotation_from_current_deg=conversion["rotation_from_current_deg"], method=conversion["method"])
    if "posture_transition" in conversion:
        out["posture_transition"] = conversion["posture_transition"]
        approach_local = [float(v) for v in basis.approach_axis_local]
        for name in ("release", "alternative"):
            pitch, roll, yaw = conversion["%s_angles_deg" % name]
            quat_wxyz = basis.angles_deg_to_quat_wxyz(pitch, roll, yaw)
            out["%s_quaternion_xyzw" % name] = [round(float(v), 6) + 0.0 for v in quat_wxyz_to_xyzw(quat_wxyz)]
            axis = quat_wxyz_to_matrix(quat_wxyz) @ approach_local
            out["%s_approach_axis" % name] = [round(float(v), 3) + 0.0 for v in axis]
    return out


# ------------------------------------------------------------------ runtime access (never raises)
def _latest_observation_id(runtime):
    latest = getattr(runtime, "latest", None)
    return latest.get("observation_id") if isinstance(latest, dict) else None


def measured_yaw(runtime, arm, *, tool_basis=None):
    """Yaw of the arm's measured TCP pose in the latest observation in the profile's convention (``ToolFrameBasis``
    angles_deg yaw: the angles_deg yaw for ``grasp_angles``, the fixed_jaw_yaw_deg for ``jaw_grasp_centre``, exact for
    a straight-down TCP); None when unavailable (an arm the embodiment does not have, or no pose_plan convention)."""
    from ._embodiment_adapter import tool_basis_from_profile_or_spec

    profile = embodiment_of(runtime)
    if arm not in profile.arms or convention(profile) is None:
        return None
    try:
        basis = tool_basis if tool_basis is not None else tool_basis_from_profile_or_spec(runtime, arm=arm)
        latest = runtime.latest
        _, data = runtime.store.resolve_artifact(latest["robot_state_ref"], allowed_scopes=("actor",))
        pose = json.loads(data)["arms"][arm]["ee_pose"]
        x, y, z, w = pose["quaternion_xyzw"]
        _, _, yaw_deg = basis.quat_wxyz_to_angles_deg((float(w), float(x), float(y), float(z)))
        return round(float(yaw_deg), 1)
    except Exception:
        return None


def _event(runtime, name, payload, correlation):
    try:
        runtime.store.event(name, payload, correlation, world_kind="internal")
    except Exception:
        pass


def _grasp_memory(runtime, *, create=True):
    if not create:
        memory = slot_peek(runtime, POSE_SKILL_GRASPS_SLOT, legacy_attr="_pose_skill_grasps")
        return memory if isinstance(memory, dict) else {}
    memory = slot_get(runtime, POSE_SKILL_GRASPS_SLOT, legacy_attr="_pose_skill_grasps")
    if not isinstance(memory, dict):
        memory = {}
        try:
            slot_set(runtime, POSE_SKILL_GRASPS_SLOT, memory, legacy_attr="_pose_skill_grasps")
        except Exception:
            pass
    return memory


# ------------------------------------------------------------------ handler
def _targets(runtime, request, correlation):
    needed = request.get("needed")
    if not isinstance(needed, bool):
        raise ValueError("pose_plan_targets_requires_needed_boolean")
    items = request.get("targets") or []
    if needed and not items:
        raise ValueError("pose_plan_targets_needed_without_targets")
    normalised, lines = [], []
    for item in items:
        yaw = item.get("yaw_deg")
        entry = dict(object=item["object"], posture=item["posture"],
                     yaw_deg=round(wrap90(yaw), 1) if _num(yaw) else None,
                     tolerance_deg=float(item.get("tolerance_deg", 10.0)))
        for key in ("destination", "pitch_deg", "roll_deg", "basis"):
            if key in item:
                entry[key] = item[key]
        normalised.append(entry)
        parts = []
        if entry["yaw_deg"] is not None:
            parts.append("long axis yaw %.0f+/-%.0f deg" % (entry["yaw_deg"], entry["tolerance_deg"]))
        if entry["posture"] != "any":
            parts.append(entry["posture"])
        for key in ("pitch_deg", "roll_deg"):
            if _num(entry.get(key)):
                parts.append("%s %.0f" % (key[:-4], entry[key]))
        lines.append("%s%s: %s" % (entry["object"], (" -> " + entry["destination"]) if entry.get("destination") else "",
                                   ", ".join(parts) or "orientation free"))
    attention = ("End rotations (absolute, world): " + "; ".join(lines) +
                 ". The final waypoint of each transport must reach its rotation; before release use pose_plan "
                 "kind='place' for the gripper yaw.") if needed else None
    if attention and len(attention) > 1600:
        attention = attention[:1597] + "..."
    result = dict(kind="targets", needed=needed, reason=request.get("reason"), targets=normalised,
                  attention_text=attention,
                  note=("Keep attention_text in task_plan attention." if needed else
                        "Orientation not constrained; grasp suggestions remain available."))
    _event(runtime, EVENT_TARGETS, dict(needed=needed, reason=request.get("reason"), targets=normalised,
                                        observation_id=_latest_observation_id(runtime)), correlation)
    return result


def _grasp(runtime, request, correlation):
    latest = _latest_observation_id(runtime)
    observation_id = request.get("observation_id") or latest
    object_id = request.get("object")
    row, source = request.get("row"), "copied_row"
    if row is None:
        if not object_id:
            raise ValueError("pose_plan_grasp_requires_object_or_row")
        table = attached_table(runtime, observation_id)
        if table is None:
            raise ValueError("pose_plan_no_attached_table_for_observation: use the latest observation's id or copy "
                             "the row values into request.row")
        row = row_from_table(table, object_id)
        if row is None:
            raise ValueError("pose_plan_object_not_in_attached_table:" + str(object_id))
        source, support_z = "attached_table", table.get("table_z")
    else:
        support_z = None
    if not _num(row.get("yaw_deg")) or not _num(row.get("length")) or not _num(row.get("width")):
        raise ValueError("pose_plan_row_needs_numeric_length_width_yaw")
    arm = request.get("arm")
    yaw_now = measured_yaw(runtime, arm)
    point = request.get("grasp_point_m")
    if point is not None and (not isinstance(point, list) or len(point) not in (2, 3) or not all(map(_num, point))):
        raise ValueError("pose_plan_grasp_point_m_needs_2_or_3_numbers")
    result = grasp_facts(row, measured_yaw=yaw_now, support_z=support_z, object_id=object_id, grasp_point=point,
                         reason=request.get("reason"), profile=embodiment_of(runtime))
    result.update(kind="grasp", observation_id=observation_id if source == "attached_table" else None,
                  row_source=source, arm=arm, measured_arm_yaw_deg=yaw_now)
    jaws = result["jaws"]
    memory_entry = dict(
        object_yaw_deg=result["facts"]["yaw_deg"],
        gripper_yaw_deg=jaws["fixed_jaw_yaw_deg"] if "fixed_jaw_yaw_deg" in jaws else jaws["angles_deg"][2],
        arm=arm,
    )
    lock = getattr(runtime, "lock", None)
    if lock is not None:
        with lock:
            _grasp_memory(runtime)[str(object_id or "")] = memory_entry
    else:
        _grasp_memory(runtime)[str(object_id or "")] = memory_entry
    height_key = "grasp_centre_z_reference_m" if "grasp_centre_z_reference_m" in result else "pad_z_reference_m"
    _event(runtime, EVENT_GRASP, dict(object=object_id, observation_id=result["observation_id"], row_source=source,
                                      row=row, arm=arm, measured_arm_yaw_deg=yaw_now, jaws=jaws,
                                      **{height_key: result[height_key]},
                                      opening_check=result["opening_check"], chosen_point=result["chosen_point"],
                                      latest_observation_id=latest), correlation)
    return result


def _place(runtime, request, correlation):
    arm = request.get("arm")
    yaw_now = measured_yaw(runtime, arm)
    remembered = _grasp_memory(runtime, create=False).get(str(request.get("object") or ""), {})
    gripper_at_grasp = request.get("gripper_yaw_at_grasp_deg", remembered.get("gripper_yaw_deg"))
    object_at_grasp = request.get("object_yaw_at_grasp_deg", remembered.get("object_yaw_deg"))
    target_yaw = request.get("target_yaw_deg")
    if not _num(target_yaw):
        if request.get("target_posture") == "upright":
            target_yaw = object_at_grasp if _num(object_at_grasp) else (
                request.get("object_yaw_now_deg") if _num(request.get("object_yaw_now_deg")) else 0.0
            )
        else:
            raise ValueError("pose_plan_place_requires_target_yaw_deg")
    jaw_centre = convention(embodiment_of(runtime)) == JAW_GRASP_CENTRE
    basis = None
    if jaw_centre:
        from ._embodiment_adapter import tool_basis_from_profile_or_spec
        basis = tool_basis_from_profile_or_spec(runtime, arm=arm)
    conversion = place_conversion(target_yaw, gripper_yaw_now=yaw_now,
                                  object_yaw_now=request.get("object_yaw_now_deg") if yaw_now is not None else None,
                                  object_yaw_at_grasp=object_at_grasp, gripper_yaw_at_grasp=gripper_at_grasp,
                                  source_posture=request.get("source_posture"),
                                  target_posture=request.get("target_posture"), tool_basis=basis)
    if jaw_centre:
        conversion = _fixed_jaw_place(conversion, basis)
        note = ("The swapped yaw gives the object the same end yaw with the jaws swapped; the arm may reach only one "
                "(mode='reach' answers both). Keep the grasp's tilt unless the end posture changes; lying -> upright "
                "needs a 90 deg rotation about the jaw line. Lower the object close to the support before opening.")
    else:
        note = ("Keep the grasp's pitch/roll unless the end posture changes; lying -> upright needs a 90 deg rotation "
                "about the jaw closing line. Lower the object close to the support before opening.")
    result = dict(kind="place", object=request.get("object"), arm=arm, target_yaw_deg=round(wrap90(
        target_yaw), 1), measured_arm_yaw_deg=yaw_now, **conversion, note=note)
    _event(runtime, EVENT_PLACE, dict(request=request, result=result, observation_id=_latest_observation_id(runtime)),
           correlation)
    return result


def handle(runtime, args, correlation):
    """Tool handler: dispatch request.kind; invalid requests raise ValueError like the other read tools."""
    from ...core.tool_output import ToolOutput
    request = args.get("request")
    if not isinstance(request, dict):
        raise ValueError("pose_plan_requires_request_object")
    kind = request.get("kind")
    if kind == "targets":
        result = _targets(runtime, request, correlation)
    elif kind == "grasp":
        result = _grasp(runtime, request, correlation)
    elif kind == "place":
        result = _place(runtime, request, correlation)
    else:
        raise ValueError("pose_plan_unknown_kind")
    return ToolOutput(result).response()
