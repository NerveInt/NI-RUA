# `obs3d`: Zero-Turn 3D Scene Information Attached to Default Observations

Two configuration switches—both enabled by default under `features.external_perception`—automatically attach the 3D scene representations of `geometry_query` (`object_table` and `scene3d`) to every full model-facing observation reply. Delivering this 3D context inline eliminates extra tool-call turns and ensures that benchmark ablations measure the value of the 3D information itself rather than whether the model chooses to invoke an on-demand query tool.

- **Implementation**: `ni_rua/perception/external/obs3d.py`, `ni_rua/cortex/context/startup_grounding.py`
- **Tests**: `tests/test_obs3d.py`, `tests/unit/test_startup_inline_grounding.py`

## Configuration Switches

| Configuration Key | Default | Effect |
|---|---|---|
| `features.startup_inline_grounding` | `true` | Embeds initial `obs_1` measured robot state, `cam_head` overview RGB, and `obs3d` (`object_table` + `scene3d` handle) directly into the opening turn |
| `features.object_table_observe` | `true` | Attaches the head-camera `object_table` JSON to every full observation reply (plus an ID overlay image on explicit `robot_observe` calls) |
| `features.scene3d_observe` | `true` | Attaches a lightweight lazy `scene3d` handle alongside `object_table_observe` (fetching `/points` and saving the `scene3d_points` NPZ artifact only on demand when 3D point-cloud data is actually read; eager when standalone, `multiview_scene3d=true`, or invoked inside `program_run`) |
| `features.persistent_object_tracking` | `false` | Opt-in bounded sliding-window SAM 3.1 streaming video tracks (`track_meta.persistent_ids=true`) across observations and exposes `geometry_query(kind="reanchor_tracks")` |
| `features.multiview_scene3d` | `false` | Opt-in calibrated wrist-camera fusion (`multiview_cluster.py`) into `scene3d_observe` when active wrist cameras have near-field tabletop frustum coverage (within `0.42 m`), sharing `MULTIVIEW_CACHE` with on-demand `scene3d` |
| `features.obs3d_timeout_s` | `60` | Per-request HTTP timeout (seconds) for the VGGT service attachment calls |
| `features.obs3d_max_objects` | `10` | Maximum object rows included in the inline attached table (default `10`; on-demand `geometry_query(kind="object_table")` keeps `object_table_max_objects = 20`; when candidates exceed the limit, `truncated_count` is reported in the table and `spatial_meta` so the model can query specific targets with `object_labels`) |
| `features.obs3d_action_overlay` | `false` | Experimental: also attaches the visual ID overlay image to `robot_action` and `robot_wait` replies |

The on-demand tool switches (`features.object_table` and `features.scene3d`) remain independent: when enabled, the model can still call `geometry_query(kind="object_table")` (for custom text labels, point prompts, wrist-camera projections, or, on an embodiment with the `cross_view` support tag such as the SO-101, the [cross-view check](object_table.md#cross-view-check) of the rows against a second camera) and `geometry_query(kind="scene3d")` (for custom voxel resolutions or wrist-camera point clouds). Whenever either `scene3d` or `scene3d_observe` is enabled, `scene3d_helpers.py` is automatically provisioned into every `program_run` workspace.

## Which Tool Replies Receive `obs3d` Attachments

Attachments are added **only to primary actor model replies** (never to internal program tool calls) and **only when the reply carries a full observation that includes `cam_head`**:

| Tool Reply Type | Inline JSON Text Part | Visual ID Overlay Image |
|---|---|---|
| Startup initial turn (`obs_1`, when `startup_inline_grounding=true`) | Yes (`object_table` + `scene3d`) | No (`cam_head` RGB is embedded once; ID overlay remains on explicit `robot_observe`) |
| `robot_observe` without `camera_id` / `focus_3d` (full observation) | Yes | Yes |
| `robot_observe` with `camera_id`, `roi`, `scale`, `focus_3d`, or `image_delivery="none"` | No | No |
| `robot_action` with a terminal observation (`execute`, `execute_if_clean`, or `direct`; delivers updated camera views under default `images.action_feedback_policy="all"`, or `0` sensor images on clean completion when set to `"on_anomaly"`) | Yes | Only when `obs3d_action_overlay=true` |
| `robot_wait` (attached to the terminal observation; intermediate temporal frames receive nothing) | Yes | Only when `obs3d_action_overlay=true` |
| `robot_action` `preview` / `preflight` / `inspect`, `robot_policy_step`, legacy execution tools, or program callers | No | No |

This split reflects empirical usage patterns: in recorded `insert_tubes` episodes, the actor called `robot_observe` 1.2 times per episode on average, whereas 8.6 `robot_action` / `robot_wait` replies per episode carried a terminal observation. Attaching the compact JSON table to every terminal action observation gives the model continuous 3D state updates, while restricting the `640 × 480` ID overlay image to explicit `robot_observe` calls avoids bloating image counts on every motion step.

For each new observation under default `object_table_observe=true` + `scene3d_observe=true` (`multiview_scene3d=false`), the Harness sends only `/object_table` during attachment and records a lightweight lazy `scene3d` handle (`status="lazy"`); `/points` is fetched on demand (reusing the cached VGGT reconstruction on the server via `image_sha256` and `VGGT_CACHE=128`) and persisted locally only when a caller actually reads dense point-cloud data (e.g. `geometry_query(kind="scene3d")` with point-cloud ops or without queries to materialize an `artifact` ref, or `compute_placement_candidates`). Standalone `scene3d_observe`, `multiview_scene3d=true`, and `program_run` `robot_observe` calls continue to hydrate `/points` eagerly. The most recent result is cached in memory by `observation_id`: if the model subsequently calls `robot_observe` at the same paused state covered by the preceding action reply, the cached rows and `scene3d` handle are reused immediately (appending the cached ID overlay image without re-querying the GPU service).

## Attached Reply Format

Immediately after the standard observation JSON and camera images, the response builder appends one JSON text item and (on `robot_observe`) one overlay image:

- **With `object_table_observe=true`**:
  ```json
  {
    "observation_id": "obs-...",
    "object_table": {
      "columns": ["id", "centre_m", "top_z", "bottom_z", "length", "width", "yaw_deg", "tilt_deg", "support", "quality"],
      "rows": [...],
      "table_z": 0.765,
      "note": "...",
      "grasp_hints": {...},
      "omitted": 0,
      "held": {...},
      "generic": {"phrase": "object", "threshold": 0.4, "n_instances": 0, "max_score": 0.273}
    },
    "object_labels": []
  }
  ```
  On an embodiment with the `robot_occlusion` tag (SO-101) the table also carries `robot_occlusion` (the share of the table the arm's silhouette covers in this camera and the earlier rows now under it; [object_table](object_table.md#arm-occlusion-robot_occlusion)), and with the `cross_view_attach` tag (SO-101 deployment `perception.attach_cross_view`, default off) `cross_view` against the wrist camera, at one more `/object_table` call per observation.
  `columns` (retained on every frame so each observation's positional rows stay self-describing) and `rows` follow the standard `object_table` schema (IDs `o1..oN`, 3D center, top/bottom $z$, horizontal length/width/yaw, 3D tilt, support, and quality flags, with no hidden object names or simulator truth). `note` reflects both overlay delivery and ID scope: per-observation tables state `ids are per observation`, whereas when `track_meta.persistent_ids=true` is active it dynamically states `ids are persistent episode tracks (see track_meta)`. `grasp_hints` maps each object ID to precomputed grasp reference geometry (`pad_z_m` set to the object's center $z$ and adjusted for thin tabletop or stacked objects, `fingertip_support_clearance_m`, `opening_check` against the `88.8 mm` jaw opening, `elongated`, principal-branch `across_yaw_deg = yaw_deg ± 90°` for horizontally elongated objects, and `stand_upright_angles_deg` for lying elongated objects). `held` is populated by `features.held_perception` when an arm is holding an object. On `robot_observe`, an overlay image of `cam_head` with object contours and `o1..oN` labels is appended using the active image transport encoding.
  `generic` (SAM 3.1 backend) states the class-agnostic prompt, its score `threshold`, the candidates at or above it (`n_instances`, before the geometric filters) and the best candidate score `max_score` (also below the threshold; `null` when nothing was scored), so a near-empty table with a low `max_score` reads as low detector confidence rather than an empty scene. `object_labels` echoes the model-named phrases this table was segmented with (see [below](#model-named-labels-object_labels)); with a non-empty list the table also carries the `label` column and `labels` (per phrase `status` `ok` / `no_match` / `filtered` and matched `ids`). When SAM 3.1 returns zero objects on an explicit observation (`robot_observe`, startup grounding, or on-demand `geometry_query(kind="object_table")`), `/object_table` runs with `allow_geom_fallback=true` to fall back to 3D foreground geometry (`quality="geom_3d_fallback"`, omitting verbose `grasp_hints` and excluded from default `grasp_3d_review` transport/swept collision warnings); post-action `robot_action` / `robot_wait` attachments pass `allow_geom_fallback=false` to avoid transient arm-occlusion blobs.
- **With `scene3d_observe=true`**:
  - Under default `object_table_observe=true` + `scene3d_observe=true` (`multiview_scene3d=false`), a lightweight lazy handle is attached without eagerly calling `/points`:
    ```json
    {
      "observation_id": "obs-...",
      "scene3d": {
        "status": "lazy",
        "observation_id": "obs-...",
        "camera_id": "cam_head",
        "table_z": 0.765,
        "use": "lazy on-demand 3D point cloud: geometry_query(kind='scene3d', queries=[{'op':...}]) or program_run s3.load(scene3d) / s3.top_z(...) auto-fetches from cache (s3.API)"
      }
    }
    ```
  - When already hydrated (or when `scene3d_observe=true` runs standalone, with `multiview_scene3d=true`, or inside `program_run`), the materialized artifact handle is attached directly:
    ```json
    {
      "observation_id": "obs-...",
      "scene3d": {
        "artifact": "artifact:ref_7",
        "points": 14820,
        "table_z": 0.765,
        "use": "geometry_query(kind='scene3d', queries=[{'op':...}]) (<5ms in-process), or program_run: import scene3d_helpers as s3; s3.load(artifact) (s3.API)"
      }
    }
    ```
  To keep inline token overhead minimal, the full bounding boxes and helper docstrings returned by on-demand `geometry_query(kind="scene3d")` are omitted here and remain accessible via `scene3d_helpers.API`. Within the same actor model-context epoch, the static `scene3d.use` hint is delivered once and omitted on subsequent actor replies (automatically re-delivered after any context reset, under `context_delivery="full"`, and always retained for `program_run` callers and archived `perception` state).
- **With both switches enabled**: A single JSON text item containing both `"object_table"` and `"scene3d"` keys, followed by the overlay image (on `robot_observe` only).
- **Graceful degradation on service error or timeout**: If the VGGT service is unreachable, times out, or returns an error, the corresponding key is set to `"unavailable: <reason>"` (`service_down`, `timeout`, or the service error code) and the observation and action receipt are delivered normally. Any unexpected exception during action-reply attachment is caught and logged so a completed physical action never fails due to an auxiliary perception error.

Neither the internal `ObservationBundle` nor the typed action receipt is mutated. Each attachment logs an internal `geometry.obs3d_attached` event (recording reply type, latencies, row count, artifact ID, service timing, and `reused`), and any delivered overlay image is logged as `geometry.overlay_delivered` with `source_kind="obs3d_object_table_overlay"`.

### Model-named labels (`object_labels`)

The automatic table finds objects with one fixed class-agnostic prompt (`"object"`, threshold `0.4`). That prompt depends on the image domain: on the SO-101 top-down frames of 2026-12-04 its best score was `0.24-0.43`, so 21 of 22 attached tables were empty, while the specific nouns `power strip`, `cable` and `charger` scored `0.96`, `0.93` and `0.75` on the same frames. The model, which sees the RGB images and knows the task, names the objects instead; the harness never invents labels.

With `object_table_observe=true`, `robot_observe` publishes the optional input field `object_labels` (array of 0-16 unique noun phrases, 1-80 characters each; surrounding whitespace is stripped):

```json
{"object_labels": ["phone charger", "power strip"]}
```

- **Sticky per episode**: the list applies to this call's attached table and to every later attached table of the episode (`robot_observe`, and the final observation of `robot_action` / `robot_wait`, including `program_run` callers) until replaced. `[]` clears it; omitting the field keeps the current list. Views that attach no table (`camera_id`, `focus_3d`, `image_delivery="none"`) still set the list for the next table.
- **Echoed**: every attached table reply carries the effective `object_labels`, so the model always sees which phrases produced the table; the generic `"object"` prompt keeps running alongside the labels (`generic` reports it).
- **Fresh start**: the list lives in the episode state (`obs3d_object_labels`); a new episode and a resumed session start with `[]`.
- **Validation**: a non-list value, an empty or over-long phrase, more than 16 phrases (`invalid_object_labels`) or two phrases equal after stripping (`duplicate_object_labels`) are refused before the observation is captured and leave the list unchanged; with `object_table_observe=false` the field is not published and the handler refuses it (`object_labels_requires_object_table_observe`).
- **Reuse**: a table already computed for the same observation is reused only when it was computed with the same labels; changing the list recomputes the table of that observation.
- **Record**: each change logs an internal `geometry.object_labels_set` event (`object_labels`, `previous`), and the archived `perception` record of each attached table stores its `object_labels`.

The field is only on `robot_observe`, which keeps this perception setting out of the `robot_action` motion contract (whose request digest keys idempotent replay); the sticky list still applies to action and wait replies.

## Context Management and Prompt Cache Behavior

Because the `obs3d` items are regular parts inside the tool output, `lean_projection` handles them seamlessly: inside the open block and on anchor steps they are sent in full, while in closed blocks the JSON text is condensed to a single-line summary and the overlay image becomes a standard placeholder:

```text
[summary <tool>] {"obs3d_of": "<observation_id>", "object_rows": N | "unavailable", "scene3d": "stored" | "unavailable"}
```

This summary consumes just `20 / 21 / 26` `o200k_base` tokens (for table-only / cloud-only / both).

When enabled, `obs3d.developer_instructions` adds a concise paragraph to the startup developer instructions describing the attached `object_table`, `grasp_hints`, and `scene3d` fields and explaining how to invoke on-demand `geometry_query` for custom text labels or wrist-camera projections (with the `cross_view` tag it also says that table rows are single-view estimates and that `target_camera_ids` returns the cross-view comparison). With `object_table_observe` it also explains `generic`, `object_labels` and `labels`. In the tool catalog, the `robot_observe` schema gains the documented `object_labels` field (with `object_table_observe` only) and a single sentence is appended to its description:

> Head-camera observations here and in robot_action / robot_wait replies also carry the frame's VGGT-estimated object table (ids o1..oN: centre, top/bottom z, footprint, tilt, support, quality); robot_observe adds an id overlay image.

The sentence adds 233 characters to the tool catalog for `object_table_observe`, 198 for `scene3d_observe`, and 288 for both (and 0 characters when both switches are `false`). With `object_table_observe` the `object_labels` entry of the `robot_observe` field guide adds 542 more characters (its 396-character description plus the rendered constraints).

## Token, Latency, and Storage Overhead

Measured across 10 recorded `insert_tubes` episodes (98 full observations: 86 action/wait replies and 12 `robot_observe` replies) against the live VGGT service using the `lean_v1` payload profile (the default at the time):

| Active Switches | Action Replies ($n=86$): Added Tokens (min / p50 / mean / p90 / max) | Extra Images (Actions) | `robot_observe` Replies ($n=12$): Added Tokens (p50 / max) & Overlays | Service Latency p50 (max) per Action |
|---|---|---|---|---|
| `object_table_observe` only | 91 / 182 / 172 / 275 / 291 | 0 | 258 / 287 tokens, 12 overlays | 0.40 s (0.56 s) |
| `scene3d_observe` only | 62 / 62 / 62 / 62 / 62 | 0 | 62 / 62 tokens, 0 overlays | 0.36 s (0.48 s) |
| Both enabled (default) | 144 / 235 / 225 / 328 / 344 | 0 | 311 / 340 tokens, 12 overlays | 0.58 s (0.71 s) |

Because a standard `robot_action` reply with an observation already carries ~5,847 text tokens (median) plus camera images, the inline JSON adds only **~3%** (table), **~1%** (cloud), or **~4%** (both) to the text of an action reply (scaling by ~45 tokens per detected object row).

### Cumulative Context Growth Across an Episode

An inline text item of $t$ tokens appended at step $i$ of an $N$-step episode is re-sent in every subsequent request (mostly served from the upstream prompt cache), adding $t \times N$ tokens to the final context and $t \times N(N-1)/2$ cumulative input tokens across the episode:

| Variant | Worst Case (60 Steps, Every Call Carries an Observation): Final / Cumulative | Empirical Rate (60 Steps, 19.8% of Calls Carry an Observation): Final / Cumulative | Measured 10 Episodes (32–73 Calls, Mean 49.5): Mean Cumulative Input |
|---|---|---|---|
| `object_table_observe` | +10.3k / +305k | +2.0k / +60k | +46.5k (actions alone: +33.9k) |
| `scene3d_observe` | +3.7k / +110k | +0.7k / +22k | +14.8k |
| Both enabled | +13.5k / +399k | +2.7k / +79k | +59.1k |

Each `scene3d_observe` attachment archives one compressed `scene3d_points` NPZ artifact (`0.26–0.42 MB`, median `0.28 MB`, totaling ~`2.4 MB` per episode at 8.6 action observations).

## Service Architecture and Concurrency

Both switches query the local VGGT service at `features.vggt_endpoint` (default `http://127.0.0.1:8331`, running `object-table-v5-hp1` with the SAM 3.1 sidecar on `127.0.0.1:8333` and `scene3d-points-v1`; see [`services/vggt_height/README.md`](../services/vggt_height/README.md)). When both switches are enabled, the client dispatches `/object_table` first and `/points` a few milliseconds later from a background thread; because the service processes requests FIFO on a single GPU worker, `/points` hits the in-memory VGGT reconstruction cache populated by `/object_table`.

## Offline Ground-Truth Scoring

When `analysis.scene_truth_log` is enabled, `ni_rua/perception/external/obs3d.py` logs an internal `analysis.obs3d_object_table` event for each attached table (containing only model-visible estimates, never entering model replies). `scripts/score_geometry_truth.py` scores these attached tables under `kind="object_table_obs"` (`plane_source="object_table_obs"`), counting one table per unique observation and matching each row to the nearest ground-truth task object in XY to report center XY error, center Z error, top-Z error, and `table_top - truth_top_z` alongside on-demand `geometry_query` calls.

## Operator visualization and saved replay

The original SO-101 console (`/console`) includes **Model-visible observation → VGGT / SAM perception results**. The trajectory workspace (`/index.html`, or the archived run URL) includes **Single observation evidence → 3D spatial perception**. Both mount the same read-only `web/perception-view.js` component and share its camera binding, async state, formatting and styles. It reads saved observations without taking a writer lease or starting another terminal, inference request or robot observation. These panels provide raw RGB, SAM/VGGT overlay and side-by-side views. Hovering an object row highlights its original-image bounding box and segmentation contour. The table shows estimated centres (`m`, `env_origin` frame), dimensions (`mm` in the UI), yaw/tilt (`deg`), support and quality. Missing tilt, geometry, service health and displacement remain unknown; they are never filled with zero or a successful status. VGGT is monocular geometry scaled to the support plane, not independent metric depth or automatic visual servoing.

`GET /v1/observations/{observation_id}/perception` is an operator-only, no-store read endpoint. The library exposes the same path under `/runs/{catalog_id}` for live proxying and immutable archive replay. It does not run inference. It returns a saved `perception` state, or the matching `geometry.obs3d_attached` event from older archives; missing data returns 404. Old archives cannot reconstruct object rows or overlays that were never saved.

| Field | Meaning and units |
| --- | --- |
| `observation_id`, `camera_id` | Exact observation and source camera; both must match before drawing pixels. |
| `reply`, `overlay_ref` | Original attachment context (`observe` or `action`) and saved overlay artifact, or null. Saving an overlay does not deliver another image to the actor. |
| `table`, `objects` | Existing named table columns and optional per-object operator detail: centres/dimensions/heights in `m`, angles in `deg`, boxes/contours/label positions in original RGB `px`. Empty/missing data is interpreted with component status. |
| `scene3d` | Saved point-cloud artifact, point count and support-plane `table_z` in `m`; null if unavailable/disabled. |
| `delta` | Action comparison. `moved[].delta_m` is `[dx,dy,dz]` in `m`, with before/after row IDs. When the FK report overlaps an unmatched before row, `unmatched_under_arm[]` gives its `before_id` and projected `covered` fraction (0–1). Its motion is unknown. `vacated` lists remaining unmatched before rows, `appeared` lists unmatched after rows and `unchanged_count` counts matched rows below the movement threshold. IDs are local unless both tables report persistent tracks. |
| `backend`, `service_version`, `service_timing` | Reported inference backend/version and per-component times in `s`; missing telemetry is not fabricated. |
| `scale`, `support_fit` | Reported VGGT scale and support-fit diagnostics; not independent accuracy validation. |
| `diagnostics`, `latency_s` | Per-component status/reason and elapsed seconds. A disabled or failed component does not hide the other component's result. |

The record is separate from `ObservationBundle` and `Store.observation_view`. Operator diagnostics stay out of actor/program geometry projections; formal estimates, assumptions and failure status remain available. Action replies retain their configured image-delivery policy. The UI rechecks the current observation so results saved after its initial publication appear without a new robot action, and ignores stale responses after selection changes.

The header service panel uses `/v1/remote/status`. Saved remote snapshots are explicitly historical. A healthy VGGT endpoint can report the SAM backend/version; this is not an independent SAM health check. Neither this panel nor archive replay starts or stops services.

Regression coverage: `tests/test_obs3d.py`, `tests/test_gateway_remote.py`, `tests/test_perception_replay.py`, `web/perception-model.test.mjs`, synthetic `web/check-perception.mjs`, and `web/check-workspace.mjs` (the synthetic calibration gateway). Build with `node web/build.mjs --outdir /tmp/ni-rua-perception-assets`, then set `NI_RUA_PREVIEW_ASSETS=/tmp/ni-rua-perception-assets` and run `node web/check-perception.mjs` with an installed Playwright module/browser. The browser fixture intercepts all requests and rejects mutations; it never needs a gateway or robot.
