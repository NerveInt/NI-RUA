# Wrist Camera Viewpoint Solver (`robotic_view`)

`robotic_view` converts a caller-specified camera optical center, look-at target point, and image-up direction into the corresponding robotic arm `link6` target pose, eliminating the need to manually chain camera mount transforms. It is a purely read-only geometric solver: it does not detect occlusion, pick an idle arm or viewpoint automatically, or invoke motion preview, physical execution, or camera capture.

## Enabling the Tool

Set `features.robotic_view=true` in configuration or pass `--robotic-view` to the Gateway CLI (`--no-robotic-view` explicitly disables it). It defaults to `false` and is independent of `stereo_guide`. Benchmark queue manifest cases accept a boolean `robotic_view` field and inherit from the unified configuration when omitted. Session resume and replay honor the archived flag (treating older archives without the field as disabled); see the [Configuration Guide](configuration.md) for full precedence rules.

When disabled, the plugin is neither imported nor wired, no `robotic_view` tool is registered for actor or program callers, and no tool instructions are added to the prompt. Even when enabled, the tool can still be suppressed via `features.disabled_tools` or `--disabled-tools robotic_view`. Usage instructions are delivered exclusively through the tool's own `ToolSpec` without adding task-specific prompts or modifying Task Notes.

## Inputs and Outputs

All five input parameters are required:

| Field | Description |
| --- | --- |
| `observation_id` | Formal observation ID captured while the robot is idle; historical observations or observations taken mid-action are rejected. |
| `camera_id` | Calibrated wrist camera from that observation connected to `link6` through a public fixed-joint chain; fixed head cameras are not supported. |
| `eye_position_m` | Desired `[x, y, z]` camera optical center in meters in the observation's calibrated reference frame (`env_origin` natively)—this is the camera optical center, not the `link6` origin. |
| `target_position_m` | `[x, y, z]` point in meters that the camera optical axis should point toward, in the same reference frame. This is a hypothesis or estimate supplied by the caller from permitted evidence, not an object position measured by the tool. |
| `up_vector` | 3D direction vector in the same reference frame that should align with the top of the image; only its direction is used (magnitude is ignored, and there is no default). |

All three 3D vectors must contain finite numbers. `eye_position_m` and `target_position_m` must be separated by at least `1e-6 m`, `up_vector` must be non-zero, and the sine of the angle between `up_vector` and the viewing direction must exceed `1e-6`. The camera optical frame follows the standard `+x` right, `+y` down, `+z` forward convention.

On success, the tool returns a typed response with `kind="robotic_view"` and `data.status="calculated"`. `data.robot_action_preview` provides a ready-to-call template with `tool="robot_action"` and `arguments` pre-populated for `mode="preview"` containing a single `move` stage with the target arm's `link6` `position_m` and `quaternion_xyzw`, preserving `frame_id` and `tcp_config_id` conventions.

In the returned `checks` block, `checks.ik` and `checks.collision` are marked `not_checked`, while `checks.visibility` and `checks.retention` are marked `unknown`. A status of `calculated` indicates only that the rigid-body coordinate transformation succeeded; it does not prove that the pose is kinematically reachable, that the path is collision-free, that the target will be visible unoccluded, or that a held object will remain stable.

## Arms With Fewer Than Six Joints (SO-101)

On an embodiment whose arms have fewer than `FULL_POSE_ARM_DOF = 6` joints (the 5-joint SO-101), an arbitrary camera pose is generally unreachable, so the closed-form conversion above would return a TCP pose the arm cannot take. There the tool solves the view in joint space over the formal robot model of the observation instead:

- **Unknowns and bounds**: the arm joints (rad) within the robot model's joint `limits`, starting from the measured joints of the observation.
- **Residual** (least squares, all terms in metres at the requested eye–target distance `d`): optical centre minus `eye_position_m`; the point `d` along the optical axis minus `target_position_m`; and `IMAGE_ROLL_RESIDUAL_WEIGHT = 0.01` times `d` times the camera `+y` minus the requested one. The small weight ranks image roll below eye position and aim: it only turns the camera within the poses that keep both (a wrist camera looking along the roll axis can turn freely).
- **Starts**: the residual has local minima, so it also starts from the joint-range midpoint and from every combination of the quarter points of the inner joints' ranges with the first (base yaw) joint turned toward the eye (10 starts for 5 joints; about 0.2 s in total on an Apple-silicon development host).
- **Result**: the stage carries the reached TCP pose (`position_m`, `quaternion_xyzw` from FK of the solution, so `robot_action` can reach it), and `checks.ik` is an object instead of `not_checked`:

| Field | Meaning |
| --- | --- |
| `status` | `solved` when `eye_position_error_m <= tolerances.eye_position_m` and `optical_axis_error_deg <= tolerances.optical_axis_deg`; otherwise `unsolved` with the closest view found (no error is raised, so the residuals stay visible). |
| `eye_position_error_m` | Distance (m) between the reached optical centre and `eye_position_m`. |
| `optical_axis_error_deg` | Angle (deg) between the reached optical axis and the reached-eye-to-target direction; `null` if the camera sits on the target. |
| `image_roll_error_deg` | Signed angle (deg, about the optical axis) from `up_vector` projected into the image to the reached image-up direction; `null` if `up_vector` lies along the reached optical axis. |
| `tolerances` | `eye_position_m` and `optical_axis_deg`: the embodiment's default move tolerance (`default_tolerance`: SO-101 `0.01 m`, `0.15 rad` = `8.59 deg`). |

`checks.collision`, `checks.visibility` and `checks.retention` keep their meaning. On arms with six or more joints (ARX-X5, LIBERO Panda, RoboTwin) the description, schemas and output are unchanged.

The camera mount is composed through the nearest link that both the calibrated camera link and the TCP link reach through fixed joints only: on SO-101 the camera is calibrated on `gripper_link`, the parent of the TCP link `gripper_frame_link`. A chain that needs a movable joint is still refused (`robotic_view_mount_chain_is_movable`).

## Calling the Tool and Chaining with `robot_action`

Inside `program_run`, callers can compute a wrist camera pose from the current formal observation and immediately request a motion preview without moving the robot:

```python
from ni_rua_client import NiRuaClient

client = NiRuaClient()

def preview_view(observation_id, camera_id, eye, target, up):
    result = client.call("robotic_view", {
        "observation_id": observation_id,
        "camera_id": camera_id,
        "eye_position_m": eye,
        "target_position_m": target,
        "up_vector": up,
    })
    assert result["kind"] == "robotic_view"
    assert result["data"]["status"] == "calculated"
    return client.call("robot_action", result["data"]["robot_action_preview"]["arguments"])
```

The primary actor model can also invoke `robotic_view` directly with the exact same arguments. After inspecting the previewed trajectory, step cost, and advisories, the caller can execute the motion by calling `robot_action(mode="execute", plan_id=...)` with the `plan_id` returned by the preview (or via `NiRuaClient.call("robot_action", {"mode": "execute", "plan_id": ...})` inside a program, subject to standard action approval and step budgets; see [Unified Actions and Program Approval](unified-actions.md)). Execution outcomes must always be read from the typed `kind` and `data.receipt` fields rather than inferred from `stdout`.

Callers should prefer an idle wrist camera that offers a complementary viewpoint and verify its swept path. Moving an arm that is currently holding an object simultaneously changes the held object's pose—the tool never treats a wrist-mounted camera as a free-flying sensor. Moving to a new viewpoint consumes normal native step budget. After any subsequent action executes, callers must recompute viewpoint poses from the latest observation and inspect the newly captured image to verify whether the desired visual evidence was actually obtained.

## Implementation and Validation Boundaries

The plugin is implemented in [`ni_rua/runtime/tools/plugins/robotic_view.py`](../../ni_rua/runtime/tools/plugins/robotic_view.py). Because a wrist camera's calibrated parent `link_name` need not be `link6` directly, the solver chains fixed-joint transforms from the public robot model to compute the rigid transform between the camera optical frame and `link6`, then inverts that mount transform to map the desired camera pose to the `link6` target pose. The Gateway injects a narrow read callback via `make_robotic_view_tool(read)` without exposing raw Store paths or worker control to the plugin.

Both before and after computing the transform, the tool verifies formal observation identity, freshness, and current idle status, reading only permitted camera calibration, the public robot model, and proprioceptive state. Calling `robotic_view` never clears an `unknown` or `stopped` execution gate, and any subsequent physical motion still routes through `robot_action` and the single `Harness.execute` entrypoint.

The reduced-joint solve and the fixed-ancestor mount are covered on the SO-101 fixture by `RoboticViewReducedDofTests` in [`tests/runtime/tools/test_robotic_view.py`](../../tests/runtime/tools/test_robotic_view.py) (a reachable view recovers the generating pose and the backend `mode=reach` accepts it; an unreachable view reports `unsolved` residuals). Feature-gate, archive-compatibility, and tool-catalog checks live in [`tests/core/config/test_config.py`](../../tests/core/config/test_config.py) and [`tests/runtime/tools/test_tool_registry.py`](../../tests/runtime/tools/test_tool_registry.py). Verified geometric math does not guarantee that a chosen viewpoint will be informative in practice or improve task success rates, which must be evaluated under frozen benchmark conditions with the official native evaluator.
