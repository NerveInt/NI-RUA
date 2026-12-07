"""
- test_collision_witness_artifacts.py: CPU fixtures exercise native witness capture, real worker IPC and actor reads.
- test_explicit_resume_and_program_guard.py: 暂停恢复校验合一、显式选择阶段续跑与 NiRuaClient 完成断言回归测试。
"""
from copy import deepcopy
import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch
import numpy as np
from ni_rua.robot.motion.motion_failure import archive_collision_witnesses, solver_snapshot
from ni_rua.runtime.programs.runner import ProgramRunner
from ni_rua.robot.backends.robodojo.robodojo import RobotBackend
from ni_rua.robot.backends.robodojo.robot_process import RobotProcess
from support.motion_fixtures import motion_action, replan_adapter
from runtime.harness.test_motion_failure import native_result
from support.motion_fixtures import native_fk_fixture
import runtime.actions.test_unified_actions as unified_fixture
import threading
from ni_rua.runtime.programs.ni_rua_client import ActionIncompleteError
from ni_rua.runtime.actions.unified_actions import compile_request, dispatch as typed_dispatch
from support.motion_fixtures import DualArmHarnessBase
from support.motion_fixtures import batch, move
from support.motion_fixtures import preview_adapter

NI_RUA_TEST_TIER = "component"


# --- Folded from tests/test_collision_witness_artifacts.py ---

def native_failure():
    """Keep eight FK samples from the native adapter's selected failed candidate."""
    adapter, robot, _, _ = replan_adapter(enabled=False)
    result = native_result("trajopt")
    result.js_solution.position = np.repeat(result.js_solution.position, 4, axis=2) / 4
    diagnostics = [dict(stage="trajopt", waypoint_index=0, **solver_snapshot(result, "trajopt"))]
    with native_fk_fixture(robot.arm_joints_name) as (planner, calls):
        adapter.robot.planner[robot.robot_name] = planner
        feedback = adapter._failure_feedback(motion_action(), "left", 0, diagnostics)
    assert calls["scene_reads"] == 0
    return dict(status="failed", reason="path_infeasible", failed_stage_id="reach", failure_feedback=feedback)


class WitnessWorker:
    """Transport fixture: the real worker dispatcher owns the native capture."""
    def __init__(self, arguments):
        pass

    def capabilities(self):
        return dict(ready=True)

    def preview_batch(self, action):
        return native_failure()

    def close(self, progress):
        pass


class CollisionWitnessArtifactTests(unittest.TestCase):
    setUp = unified_fixture.UnifiedActionTests.setUp
    request = unified_fixture.UnifiedActionTests.request
    preview = unified_fixture.UnifiedActionTests.preview
    native_execution = unified_fixture.UnifiedActionTests.native_execution

    def actor_call(self, arguments, call="witness"):
        self.h.thread_id = "thread"
        return self.h.handle_tool(dict(threadId="thread", turnId="turn", callId=call,
                                      tool="robot_action", arguments=arguments))

    def payload(self, reply):
        # the delivered reply read back: compact tables decoded, same_as pointers expanded
        from support.reply_defaults import reply_values
        return reply_values(reply["contentItems"])[0]

    def witness(self, result):
        return result["failure_feedback"]["candidates"][0]["constraint_witness"]

    def test_worker_preview_full_witnesses_are_readable_by_actor_program(self):
        # Use the actual backend operation method, JSONL dispatcher and reader.
        backend = RobotBackend.__new__(RobotBackend)
        RobotProcess.__init__(backend, self.store.root / "worker")
        self.addCleanup(backend.close)
        source = ("import json\nfrom ni_rua.robot.backends.robodojo.worker_protocol import serve_worker, WIRE_PREFIX\n"
                  "from runtime.programs.test_program_guards_and_witness import WitnessWorker\n"
                  "serve_worker(WitnessWorker, None, lambda value: "
                  "print(WIRE_PREFIX + json.dumps(value, allow_nan=False), flush=True))\n")
        from support.paths import REPO_ROOT, TESTS_ROOT
        root = REPO_ROOT
        environment = dict(os.environ, PYTHONPATH=os.pathsep.join((str(root), str(TESTS_ROOT))))
        backend.start_process([sys.executable, "-c", source], cwd=root, environment=environment)
        self.robot.preview_batch = backend.preview_batch
        reply = self.actor_call(self.request())
        result = self.payload(reply)
        self.assertEqual((result["status"], result["reason"]), ("failed", "path_infeasible"))
        witness = self.witness(result)
        self.assertEqual(len(witness["collision_model_witnesses"]), 8)
        self.assertEqual(witness["collision_model_witness_count"], 8)
        self.assertEqual(witness["omitted_witness_count"], 0)
        self.assertNotIn("_full_collision_model_witnesses", json.dumps(reply))
        reference = witness["collision_model_witnesses_ref"]
        self.assertTrue(reference.startswith("artifact:ref_"), reference)
        runner = ProgramRunner(self.h.program_services())
        self.h.programs = runner
        self.addCleanup(runner.close)
        source = ("import json\nfrom ni_rua_client import NiRuaClient\n"
                  f"details = json.loads(NiRuaClient().artifact({reference!r}))\n"
                  "assert details['candidate_only'] and details['sampled_only']\n"
                  "assert details['frame_id'] == 'planner_base'\n"
                  "assert details['arm'] == 'left' and details['failed_stage_id'] == 'reach'\n"
                  "hits = details['collision_model_witnesses']\n"
                  "assert len(hits) == 8\n"
                  "assert sorted(hit['trajectory_sample_index'] for hit in hits) == list(range(8))\n"
                  "assert all(hit['kind'] == 'self_collision' for hit in hits)\n"
                  "print('read all eight collision witnesses')\n")
        job = runner.run(dict(source=source, timeout_s=60),
                         dict(thread_id="thread", turn_id="turn", tool_call_id="read-witnesses"))
        self.assertEqual(job["status"], "succeeded", job.get("stderr_text"))
        self.assertIn("read all eight collision witnesses", job["stdout_text"])
        self.assertEqual(self.robot.executions, 0)

    def test_optional_archive_failure_keeps_preview_and_execution_results(self):
        original_put = self.store.put_artifact
        def fail_witness(data, kind, *args, **kwargs):
            if kind == "planner_collision_witnesses":
                raise OSError("private filesystem path must not enter actor context")
            return original_put(data, kind, *args, **kwargs)

        self.robot.preview_batch = Mock(side_effect=lambda _: native_failure())
        with patch.object(self.store, "put_artifact", side_effect=fail_witness):
            reply = self.actor_call(self.request(), "failed-preview")
        self.assert_unavailable(self.payload(reply))
        plan = self.preview()
        self.native_execution()
        self.robot.execute.return_value.update(native_failure())
        args = dict(mode="execute", plan_id=plan["plan_id"], action_id="failed-execution")
        with patch.object(self.store, "put_artifact", side_effect=fail_witness):
            reply = self.actor_call(args, "failed-execution")
        self.assert_unavailable(self.payload(reply)["receipt"])
        persisted = self.store.read("action_receipt", "failed-execution")
        self.assert_unavailable(persisted)
        self.assertEqual(persisted["completed_native_steps"], 2)
        self.assertEqual(self.actor_call(args, "failed-execution"), reply)
        self.assertEqual(self.robot.execute.call_count, 1)

    def assert_unavailable(self, result):
        self.assertEqual((result["status"], result["reason"]), ("failed", "path_infeasible"))
        witness = self.witness(result)
        self.assertEqual(len(witness["collision_model_witnesses"]), 8)
        self.assertEqual(witness["collision_model_witness_count"], 8)
        self.assertEqual(witness["collision_model_witnesses_unavailable"],
                         dict(reason="full_witness_archive_failed", error_type="OSError"))
        self.assertNotIn("collision_model_witnesses_ref", witness)
        self.assertNotIn("_full_collision_model_witnesses", json.dumps(result))
        self.assertNotIn("private filesystem", json.dumps(result))

    def test_privileged_complete_witness_is_not_archived_or_exposed(self):
        result = native_failure()
        # Only the optional full evidence is tainted, not the bounded public summary.
        self.witness(result)["_full_collision_model_witnesses"][-1]["object_poses"] = {"hidden": [1, 2, 3]}
        with patch.object(self.store, "put_artifact", wraps=self.store.put_artifact) as put:
            archive_collision_witnesses(self.store, result, self.h.observation_profile)
        put.assert_not_called()
        self.assertEqual(result["status"], "failed")
        witness = self.witness(result)
        self.assertEqual(witness["collision_model_witnesses_unavailable"]["error_type"], "ValueError")
        self.assertNotIn("object_poses", json.dumps(result))
        self.assertNotIn("_full_collision_model_witnesses", json.dumps(result))

    def test_tainted_short_and_full_witnesses_do_not_leak_through_preview(self):
        result = native_failure()
        witness = self.witness(result)
        witness['_full_collision_model_witnesses'][0]['object_poses'] = {'hidden': [1, 2, 3]}
        self.assertIn('object_poses', witness['collision_model_witnesses'][0])
        self.robot.preview_batch = Mock(return_value=result)
        reply = self.actor_call(self.request(), 'unsafe-witness-preview')
        self.assertNotIn('object_poses', json.dumps(reply))
        shown = self.payload(reply)
        self.assertEqual(shown['status'], 'failed')
        self.assertNotIn('collision_model_witnesses', self.witness(shown))
        self.assertEqual(self.witness(shown)['collision_model_witnesses_unavailable']['error_type'], 'ValueError')
        self.assertEqual(self.robot.executions, 0)

    def test_invalid_optional_evidence_does_not_erase_acknowledged_execution(self):
        plan = self.preview()
        self.native_execution()
        self.robot.execute.return_value.update(native_failure())
        self.witness(self.robot.execute.return_value)["_full_collision_model_witnesses"][-1]["evaluator_state"] = {"hidden": True}
        reply = self.actor_call(dict(mode="execute", plan_id=plan["plan_id"], action_id="invalid-evidence"))
        receipt = self.payload(reply)["receipt"]
        persisted = self.store.read("action_receipt", "invalid-evidence")
        for result in (receipt, persisted):
            self.assertEqual(result["status"], "failed")
            self.assertEqual(result["completed_native_steps"], 2)
            witness = self.witness(result)
            self.assertEqual(witness["collision_model_witnesses_unavailable"]["error_type"], "ValueError")
            self.assertNotIn("collision_model_witnesses_ref", witness)
            self.assertNotIn("evaluator_state", json.dumps(result))
            self.assertNotIn("_full_collision_model_witnesses", json.dumps(result))
        self.assertEqual(self.robot.execute.call_count, 1)

    def test_legacy_feedback_without_complete_field_stays_unchanged(self):
        result = native_failure()
        self.witness(result).pop("_full_collision_model_witnesses")
        original = deepcopy(result)
        with patch.object(self.store, "put_artifact") as put:
            archive_collision_witnesses(self.store, result, self.h.observation_profile)
        put.assert_not_called()
        self.assertEqual(result, original)



# --- Folded from tests/test_explicit_resume_and_program_guard.py ---

class ExplicitResumeAndProgramGuardTests(unittest.TestCase):
    setUp = DualArmHarnessBase.setUp

    def _stages(self):
        return [
            dict(id='approach', kind='move', arm='left', grasp_position_m=[.20, -.10, .82], angles_deg=[0, 0, 0]),
            dict(id='check', kind='observe', arm='left', reason='检查抓取对准'),
            dict(id='grasp_lift', kind='move', arm='left', grasp_position_m=[.20, -.10, .76],
                 angles_deg=[0, 0, 0], depends_on=['approach', 'check']),
            dict(id='place', kind='move', arm='left', grasp_position_m=[.28, -.05, .80],
                 angles_deg=[0, 0, 0], depends_on=['grasp_lift']),
        ]

    def test_paused_batch_tolerates_small_settling_drift_and_rejects_extra_native_steps(self):
        adapter, _, dispatched = preview_adapter()
        action = batch([
            move('one', angle=-.125),
            dict(id='look', kind='observe', reason='check'),
            move('two', angle=-.25),
        ])
        plan = adapter.preview_batch(action)
        first = adapter.execute(dict(action, batch_plan_id=plan['plan_id']), lambda _: None, threading.Event())
        self.assertEqual((first['status'], first['reason']), ('stopped', 'observation_checkpoint'))
        self.assertEqual(len(dispatched), 3)

        # 模拟暂停期间时钟推进与微小静止沉降（0.03 rad > 旧阈值 0.02 rad 且 <= 0.10 rad，6 mm > 旧阈值 5 mm 且 <= 15 mm）
        adapter.control_step += 1
        base_state = adapter.state

        def settled_state():
            value = deepcopy(base_state())
            if len(dispatched) == 3:
                value['arms']['left']['q_rad'][1] += .03
                value['arms']['left']['ee_pose']['position_m'][2] -= .006
            return value

        adapter.state = settled_state
        resumed = adapter.execute(dict(action, batch_plan_id=plan['plan_id']), lambda _: None, threading.Event())
        self.assertEqual(resumed['status'], 'completed')
        self.assertEqual(resumed['resume_validation']['status'], 'valid')

        # 模拟暂停期间发生了额外原生动作步：必须被 _validate_paused_state 拦截
        adapter2, _, _ = preview_adapter()
        plan2 = adapter2.preview_batch(action)
        first2 = adapter2.execute(dict(action, batch_plan_id=plan2['plan_id']), lambda _: None, threading.Event())
        self.assertEqual(first2['status'], 'stopped')
        adapter2.env.take_action_cnt[0] += 1
        rejected = adapter2.execute(dict(action, batch_plan_id=plan2['plan_id']), lambda _: None, threading.Event())
        self.assertEqual(rejected['status'], 'rejected')
        self.assertEqual(rejected['reason'], 'batch_plan_stale_state_requires_new_preview')
        validation = adapter2._batch_plans[plan2['plan_id']]['resume_validation']
        self.assertEqual(validation['status'], 'invalid')
        self.assertEqual(validation['reason'], 'native_action_steps_changed_during_pause')

    def test_paused_batch_first_step_jump_guard_catches_unsafe_drift(self):
        adapter, _, _ = preview_adapter()
        action = batch([
            move('one', angle=-.125),
            dict(id='look', kind='observe', reason='check'),
            move('two', angle=-.25),
        ])
        plan = adapter.preview_batch(action)
        first = adapter.execute(dict(action, batch_plan_id=plan['plan_id']), lambda _: None, threading.Event())
        self.assertEqual(first['status'], 'stopped')

        # 关节反方向漂移 0.08 rad：虽然在 0.10 rad 静态容差内，但叠加下一阶段首步位移后超过单步上限 0.10 rad
        adapter.control_step += 1
        base_state = adapter.state

        def unsafe_settled_state():
            value = deepcopy(base_state())
            value['arms']['left']['q_rad'][0] += .08
            return value

        adapter.state = unsafe_settled_state
        failed = adapter.execute(dict(action, batch_plan_id=plan['plan_id']), lambda _: None, threading.Event())
        self.assertEqual(failed['status'], 'failed')
        self.assertEqual(failed['reason'], 'batch_resume_first_joint_step_exceeds_limit')

    def test_backend_preview_batch_supports_source_plan_continuation_with_overrides(self):
        adapter, _, _ = preview_adapter()
        action = batch([
            move('one', angle=-.125),
            dict(id='look', kind='observe', reason='check'),
            move('two', angle=-.25, depends_on=['one']),
        ])
        plan = adapter.preview_batch(action)
        first = adapter.execute(dict(action, batch_plan_id=plan['plan_id']), lambda _: None, threading.Event())
        self.assertEqual(first['status'], 'stopped')

        cont_action = dict(
            type='BatchAction',
            source_plan_id=plan['plan_id'],
            start_from_stage_id='two',
            stage_overrides=dict(two=dict(action=move('two', angle=-.20)['action'])),
        )
        cont_plan = adapter.preview_batch(cont_action)
        self.assertEqual(cont_plan['status'], 'planned')
        self.assertEqual(list(cont_plan['stage_costs']), ['two'])
        self.assertEqual(cont_plan['continuation']['source_plan_id'], plan['plan_id'])
        self.assertEqual(cont_plan['continuation']['start_from_stage_id'], 'two')
        resumed = adapter.execute(dict(cont_action, batch_plan_id=cont_plan['plan_id']), lambda _: None, threading.Event())
        self.assertEqual(resumed['status'], 'completed')
        self.assertEqual(resumed['completed_stage_ids'], ['two'])

    def test_unified_action_next_action_and_explicit_stage_continuation(self):
        def preview_side_effect(action):
            stage_ids = [s['id'] for s in action['stages']]
            full = dict(
                schema_version='candidate-trajectory-v1',
                source_kind='candidate_command_trajectory_not_measurement',
                frame_id='env_origin',
                tcp_config_id='arx-x5-link6-v1',
                joint_names={'left': [], 'right': []},
                samples=[dict(native_step=0, arms={arm: dict(q_rad=[0.] * 6, jaw_goal_normalized=1., phase='initial')
                                                   for arm in ('left', 'right')})],
                geometry=dict(status='unknown'),
                inter_arm_proximity=dict(status='unknown'),
                execution_binding='exact_cached_rows; no replanning or resampling',
            )
            return dict(
                status='planned',
                plan_id='native-' + '-'.join(stage_ids),
                planned_native_steps=len(stage_ids) * 2,
                trajectory_data=full,
                trajectory_evidence=dict(available=True),
                stage_costs={sid: dict(nominal_native_steps=2) for sid in stage_ids},
            )

        self.robot.preview_batch = Mock(side_effect=preview_side_effect)
        with patch('ni_rua.runtime.actions.inspection._trajectory_image', return_value=(dict(status='unavailable'), [])):
            initial_plan = typed_dispatch(
                self.h,
                dict(observation_id=self.h.latest['observation_id'], stages=self._stages()),
                {'tool_call_id': 'preview-1'},
            ).data
        self.assertEqual(initial_plan['plan_id'], 'p1')

        # 执行到 check 阶段暂停，验证 next_action 提示信息
        self.robot.execute = Mock(return_value=dict(
            status='stopped',
            reason='observation_checkpoint',
            executed_native_steps=2,
            completed_native_steps=2,
            batch_status='awaiting_observation',
            batch_cursor=2,
            completed_stage_ids=['approach', 'check'],
            pending_stage_ids=['grasp_lift', 'place'],
            stage_results={
                'approach': dict(status='completed', completed_steps=2),
                'check': dict(status='completed', completed_steps=0),
                'grasp_lift': dict(status='pending', completed_steps=0),
                'place': dict(status='pending', completed_steps=0),
            },
            terminal_observation=self.robot.observe(),
        ))
        exec_res = typed_dispatch(
            self.h,
            dict(mode='execute', plan_id='p1', action_id='act-pause'),
            {'tool_call_id': 'exec-1'},
        ).data
        next_action = exec_res['next_action']
        self.assertEqual(next_action['completed_stage_ids'], ['approach', 'check'])
        self.assertIsNone(next_action['failed_stage_id'])
        self.assertEqual(next_action['remaining_stage_ids'], ['grasp_lift', 'place'])
        self.assertEqual(next_action['start_from_stage_id'], 'grasp_lift')
        self.assertEqual(next_action['preview_remaining']['source_plan_id'], 'p1')
        self.assertEqual(next_action['preview_remaining']['start_from_stage_id'], 'grasp_lift')

        # 1) 使用字典形式的 stage_overrides 在 preview 模式下续跑剩余阶段
        cont_args = dict(
            observation_id=self.h.latest['observation_id'],
            source_plan_id='p1',
            start_from_stage_id='grasp_lift',
            stage_overrides=dict(
                grasp_lift=dict(grasp_position_m=[.21, -.10, .75], speed_preset='slow'),
            ),
        )
        for role in ('actor', 'program'):
            self.h.tool_registry.validate('robot_action', cont_args, role=role)
        compiled = compile_request(self.h, cont_args)
        self.assertEqual([s['id'] for s in compiled['stages']], ['grasp_lift', 'place'])
        # 已完成的 approach/check 依赖被自动剥离，未完成的内部依赖保留
        self.assertEqual(compiled['stages'][0].get('depends_on', []), [])
        self.assertEqual(compiled['stages'][1]['depends_on'], ['grasp_lift'])
        self.assertEqual(compiled['stages'][0]['action']['speed_scale'], .8)

        with patch('ni_rua.runtime.actions.inspection._trajectory_image', return_value=(dict(status='unavailable'), [])):
            cont_plan = typed_dispatch(self.h, cont_args, {'tool_call_id': 'preview-2'}).data
        self.assertEqual(cont_plan['plan_id'], 'p2')
        self.assertEqual(cont_plan['continuation_of']['source_plan_id'], 'p1')
        self.assertEqual(cont_plan['continuation_of']['start_from_stage_id'], 'grasp_lift')
        self.assertEqual(cont_plan['continuation_of']['remaining_stage_ids'], ['grasp_lift', 'place'])
        self.assertEqual(cont_plan['continuation_of']['overridden_stage_ids'], ['grasp_lift'])

        # 2) 使用 stage_overrides 在 direct 模式下从 place 续跑（底层同时支持数组形式归一化）
        from ni_rua.runtime.actions.plan_continuation import normalize_stage_overrides
        self.assertEqual(
            normalize_stage_overrides([dict(id='place', grasp_position_m=[.30, -.04, .81])]),
            {'place': dict(grasp_position_m=[.30, -.04, .81])},
        )
        self.robot.execute = Mock(return_value=dict(
            status='completed',
            reason=None,
            executed_native_steps=2,
            completed_native_steps=2,
            batch_status='completed',
            batch_cursor=2,
            completed_stage_ids=['place'],
            pending_stage_ids=[],
            stage_results={'place': dict(status='completed', completed_steps=2)},
            terminal_observation=self.robot.observe(),
        ))
        direct_cont_args = dict(
            mode='direct',
            observation_id=self.h.latest['observation_id'],
            source_plan_id='p2',
            start_from_stage_id='place',
            stage_overrides={'place': dict(grasp_position_m=[.30, -.04, .81])},
        )
        for role in ('actor', 'program'):
            self.h.tool_registry.validate('robot_action', direct_cont_args, role=role)
        with patch('ni_rua.runtime.actions.inspection._trajectory_image', return_value=(dict(status='unavailable'), [])):
            direct_res = typed_dispatch(self.h, direct_cont_args, {'tool_call_id': 'direct-cont'}).data
        self.assertEqual(direct_res['receipt']['status'], 'completed')
        self.assertEqual(direct_res['receipt']['completed_stage_ids'], ['place'])

    def test_ni_rua_client_require_completed_stops_program_loop_on_incomplete_action(self):
        def preview_side_effect(action):
            full = dict(
                schema_version='candidate-trajectory-v1',
                source_kind='candidate_command_trajectory_not_measurement',
                frame_id='env_origin',
                tcp_config_id='arx-x5-link6-v1',
                joint_names={'left': [], 'right': []},
                samples=[dict(native_step=0, arms={arm: dict(q_rad=[0.] * 6, jaw_goal_normalized=1., phase='initial')
                                                   for arm in ('left', 'right')})],
                geometry=dict(status='unknown'),
                inter_arm_proximity=dict(status='unknown'),
                execution_binding='exact_cached_rows; no replanning or resampling',
            )
            return dict(
                status='planned',
                plan_id='native-plan',
                planned_native_steps=2,
                trajectory_data=full,
                trajectory_evidence=dict(available=True),
                stage_costs={'step': dict(nominal_native_steps=2)},
            )

        self.robot.preview_batch = Mock(side_effect=preview_side_effect)
        # 第一次 direct 动作返回 failed（模拟轨迹跟踪失败），验证循环不会继续发第二次动作
        self.robot.execute = Mock(return_value=dict(
            status='failed',
            reason='joint_tracking_error',
            executed_native_steps=1,
            completed_native_steps=0,
            batch_status='failed',
            batch_cursor=0,
            failed_stage_id='step',
            completed_stage_ids=[],
            pending_stage_ids=['step'],
            stage_results={'step': dict(status='failed', completed_steps=0)},
            terminal_observation=self.robot.observe(),
        ))

        runner = self.h.programs = ProgramRunner(self.h.program_services())
        self.addCleanup(runner.close)
        obs_id = self.h.latest['observation_id']
        stage = dict(id='step', kind='move', arm='left', grasp_position_m=[.2, -.1, .8], angles_deg=[0, 0, 0])
        source = (
            "import json\n"
            "from ni_rua_client import NiRuaClient, ActionIncompleteError\n"
            "client = NiRuaClient()\n"
            f"obs_id = {obs_id!r}\n"
            f"stage = {stage!r}\n"
            "executed = 0\n"
            "try:\n"
            "    for _ in range(3):\n"
            "        executed += 1\n"
            "        res = client.action([stage], observation_id=obs_id, mode='direct', require_completed=True)\n"
            "        obs_id = res['data']['receipt']['result_observation_id']\n"
            "except ActionIncompleteError as exc:\n"
            "    print(json.dumps({\n"
            "        'caught': True,\n"
            "        'executed': executed,\n"
            "        'status': exc.receipt['status'],\n"
            "        'reason': exc.receipt['reason'],\n"
            "        'start_from': exc.receipt['next_action']['start_from_stage_id'],\n"
            "    }))\n"
        )
        with patch('ni_rua.runtime.actions.inspection._trajectory_image', return_value=(dict(status='unavailable'), [])):
            job = runner.run(
                dict(source=source, allow_direct_actions=True),
                dict(thread_id='thread', turn_id='turn', tool_call_id='prog-guard'),
            )
        self.assertEqual(job['status'], 'succeeded', job.get('stderr_text'))
        payload = json.loads(job['stdout_text'].strip())
        self.assertTrue(payload['caught'])
        self.assertEqual(payload['executed'], 1)
        self.assertEqual(payload['status'], 'failed')
        self.assertEqual(payload['reason'], 'joint_tracking_error')
        self.assertEqual(payload['start_from'], 'step')
        self.assertEqual(self.robot.execute.call_count, 1)
        recent = job['action_summary']['recent_actions'][0]
        self.assertEqual(recent['plan_id'], 'p1')
        self.assertEqual(recent['next_action']['start_from_stage_id'], 'step')
        self.assertEqual(recent['next_action']['preview_remaining']['source_plan_id'], 'p1')

    def test_ni_rua_client_direct_plan_failure_allows_candidate_fallback_loop(self):
        calls = {'n': 0}

        def preview_side_effect(action):
            calls['n'] += 1
            if calls['n'] == 1:
                return dict(
                    status='failed',
                    reason='path_infeasible',
                    failed_stage_id='step',
                    failed_arm='left',
                )
            full = dict(
                schema_version='candidate-trajectory-v1',
                source_kind='candidate_command_trajectory_not_measurement',
                frame_id='env_origin',
                tcp_config_id='arx-x5-link6-v1',
                joint_names={'left': [], 'right': []},
                samples=[dict(native_step=0, arms={arm: dict(q_rad=[0.] * 6, jaw_goal_normalized=1., phase='initial')
                                                   for arm in ('left', 'right')})],
                geometry=dict(status='unknown'),
                inter_arm_proximity=dict(status='unknown'),
                execution_binding='exact_cached_rows; no replanning or resampling',
            )
            return dict(
                status='planned',
                plan_id='native-plan-2',
                planned_native_steps=2,
                trajectory_data=full,
                trajectory_evidence=dict(available=True),
                stage_costs={'step': dict(nominal_native_steps=2)},
            )

        self.robot.preview_batch = Mock(side_effect=preview_side_effect)
        self.robot.execute = Mock(return_value=dict(
            status='completed',
            reason=None,
            executed_native_steps=2,
            completed_native_steps=2,
            batch_status='completed',
            batch_cursor=2,
            completed_stage_ids=['step'],
            pending_stage_ids=[],
            stage_results={'step': dict(status='completed', completed_steps=2)},
            terminal_observation=self.robot.observe(),
        ))
        runner = self.h.programs = ProgramRunner(self.h.program_services())
        self.addCleanup(runner.close)
        obs_id = self.h.latest['observation_id']
        s1 = dict(id='step', kind='move', arm='left', grasp_position_m=[.2, -.1, .8], angles_deg=[0, 0, -90])
        s2 = dict(id='step', kind='move', arm='left', grasp_position_m=[.2, -.1, .8], angles_deg=[0, 0, 90])
        source = (
            "import json\n"
            "from ni_rua_client import NiRuaClient\n"
            "client = NiRuaClient()\n"
            f"obs_id = {obs_id!r}\n"
            f"candidates = [{s1!r}, {s2!r}]\n"
            "results = []\n"
            "for cand in candidates:\n"
            "    res = client.action([cand], observation_id=obs_id, mode='direct')\n"
            "    status = (res.get('data') or {}).get('receipt', {}).get('status')\n"
            "    results.append((res.get('kind'), status))\n"
            "    if status == 'completed':\n"
            "        break\n"
            "print(json.dumps(results))\n"
        )
        with patch('ni_rua.runtime.actions.inspection._trajectory_image', return_value=(dict(status='unavailable'), [])):
            job = runner.run(
                dict(source=source, allow_direct_actions=True),
                dict(thread_id='thread', turn_id='turn', tool_call_id='prog-fallback'),
            )
        self.assertEqual(job['status'], 'succeeded', job.get('stderr_text'))
        self.assertEqual(json.loads(job['stdout_text'].strip()), [['plan', 'failed'], ['action', 'completed']])

    def test_dispatch_accepts_obstacle_and_clearance_fields_in_preview_continuation_and_repair(self):
        captured_actions = []

        def preview_side_effect(action):
            captured_actions.append(deepcopy(action))
            stage_ids = [s['id'] for s in action['stages']]
            full = dict(
                schema_version='candidate-trajectory-v1',
                source_kind='candidate_command_trajectory_not_measurement',
                frame_id='env_origin',
                tcp_config_id='arx-x5-link6-v1',
                joint_names={'left': [], 'right': []},
                samples=[dict(native_step=0, arms={arm: dict(q_rad=[0.] * 6, jaw_goal_normalized=1., phase='initial')
                                                   for arm in ('left', 'right')})],
                geometry=dict(status='unknown'),
                inter_arm_proximity=dict(status='unknown'),
                execution_binding='exact_cached_rows; no replanning or resampling',
            )
            return dict(
                status='planned',
                plan_id='native-' + '-'.join(stage_ids),
                planned_native_steps=len(stage_ids) * 2,
                trajectory_data=full,
                trajectory_evidence=dict(available=True),
                stage_costs={sid: dict(nominal_native_steps=2) for sid in stage_ids},
            )

        self.robot.preview_batch = Mock(side_effect=preview_side_effect)
        obs_id = self.h.latest['observation_id']
        table = dict(
            columns=['id', 'centre_m', 'top_z', 'bottom_z', 'length', 'width', 'yaw_deg', 'tilt_deg', 'support', 'quality'],
            table_z=0.765,
            rows=[
                ['o1', [0.00, -0.30, 0.810], 0.860, 0.765, 0.060, 0.060, 0.0, None, 'table', 'ok'],
                ['o2', [0.12, -0.30, 0.790], 0.820, 0.765, 0.050, 0.050, 0.0, None, 'table', 'ok'],
            ],
        )
        self.h._obs3d_memo = (obs_id, {'object_table': (table, None, {})})

        stages = [
            dict(id='s1', kind='move', arm='left', grasp_position_m=[.20, -.10, .82], angles_deg=[0, 0, 0],
                 clearance_preset='low'),
            dict(id='s2', kind='move', arm='left', grasp_position_m=[.25, -.05, .84], angles_deg=[0, 0, 0],
                 depends_on=['s1']),
        ]
        preview_args = dict(
            mode='preview',
            observation_id=obs_id,
            obstacle_object_ids=['o1', 'o2'],
            obstacle_policy='persist',
            ignore_obstacle_ids=['o2'],
            target_exemption_preset='tight',
            clearance_preset='high',
            stages=stages,
        )
        with patch('ni_rua.runtime.actions.inspection._trajectory_image', return_value=(dict(status='unavailable'), [])):
            p1 = typed_dispatch(self.h, preview_args, {'tool_call_id': 'obs-prev-1'}).data
        self.assertEqual(p1['plan_id'], 'p1')
        self.assertEqual([b['id'] for b in captured_actions[-1]['review_proxies']['obstacles']], ['o1'])
        self.assertAlmostEqual(captured_actions[-1]['stages'][0]['action']['path']['clearance_height_m'], 0.09)
        self.assertAlmostEqual(captured_actions[-1]['stages'][1]['action']['path']['clearance_height_m'], 0.18)
        self.assertAlmostEqual(captured_actions[-1]['stages'][0]['action']['path']['target_exemption_radius_m'], 0.030)

        # 续跑 source_plan_id：继承原计划的 obstacle_object_ids/ignore_obstacle_ids，同时支持切换 clearance_height_m 与 target_exemption_radius_m
        cont_args = dict(
            mode='preview',
            observation_id=obs_id,
            source_plan_id='p1',
            start_from_stage_id='s1',
            target_exemption_radius_m=0.065,
            clearance_height_m=0.14,
            stage_overrides=dict(
                s1=dict(clearance_height_m=0.11),
            ),
        )
        with patch('ni_rua.runtime.actions.inspection._trajectory_image', return_value=(dict(status='unavailable'), [])):
            p2 = typed_dispatch(self.h, cont_args, {'tool_call_id': 'obs-prev-2'}).data
        self.assertEqual(p2['plan_id'], 'p2')
        self.assertEqual([b['id'] for b in captured_actions[-1]['review_proxies']['obstacles']], ['o1'])
        self.assertAlmostEqual(captured_actions[-1]['stages'][0]['action']['path']['clearance_height_m'], 0.11)
        self.assertAlmostEqual(captured_actions[-1]['stages'][1]['action']['path']['clearance_height_m'], 0.14)
        self.assertAlmostEqual(captured_actions[-1]['stages'][0]['action']['path']['target_exemption_radius_m'], 0.065)

        # 局部修复 plan_id + skip_failed_stage：同样继承并支持覆盖避障/安全高度字段
        self.h.unified_action_plans['p1']['summary']['failed_stage_id'] = 's1'
        repair_args = dict(
            mode='preview',
            observation_id=obs_id,
            plan_id='p1',
            skip_failed_stage=True,
            clearance_height_m=0.15,
            target_exemption_radius_m=0.045,
        )
        with patch('ni_rua.runtime.actions.inspection._trajectory_image', return_value=(dict(status='unavailable'), [])):
            p3 = typed_dispatch(self.h, repair_args, {'tool_call_id': 'obs-prev-3'}).data
        self.assertEqual(p3['plan_id'], 'p3')
        self.assertEqual([s['id'] for s in captured_actions[-1]['stages']], ['s2'])
        self.assertEqual([b['id'] for b in captured_actions[-1]['review_proxies']['obstacles']], ['o1'])
        self.assertAlmostEqual(captured_actions[-1]['stages'][0]['action']['path']['clearance_height_m'], 0.15)
        self.assertAlmostEqual(captured_actions[-1]['stages'][0]['action']['path']['target_exemption_radius_m'], 0.045)

    def test_broker_blocks_blind_continuation_after_stopped_checkpoint_without_english_substrings(self):
        def preview_side_effect(action):
            full = dict(
                schema_version='candidate-trajectory-v1',
                source_kind='candidate_command_trajectory_not_measurement',
                frame_id='env_origin',
                tcp_config_id='arx-x5-link6-v1',
                joint_names={'left': [], 'right': []},
                samples=[dict(native_step=0, arms={arm: dict(q_rad=[0.] * 6, jaw_goal_normalized=1., phase='initial')
                                                   for arm in ('left', 'right')})],
                geometry=dict(status='unknown'),
                inter_arm_proximity=dict(status='unknown'),
                execution_binding='exact_cached_rows; no replanning or resampling',
            )
            return dict(
                status='planned',
                plan_id='native-plan-cp',
                planned_native_steps=2,
                trajectory_data=full,
                trajectory_evidence=dict(available=True),
                stage_costs={'step': dict(nominal_native_steps=2)},
            )

        self.robot.preview_batch = Mock(side_effect=preview_side_effect)
        exec_count = {'n': 0}

        def exec_side_effect(action, progress_callback=None, cancel_flag=None):
            exec_count['n'] += 1
            if exec_count['n'] == 1:
                # Stopped checkpoint with zero legacy English substring ("Empty grasp detected" absent!)
                return dict(
                    status='stopped',
                    reason='observation_checkpoint',
                    checkpoint_reason='carry_slip_detected',
                    checkpoint_reasons={'step': '夹爪滑脱暂停'},
                    executed_native_steps=1,
                    completed_native_steps=1,
                    batch_status='awaiting_observation',
                    batch_cursor=1,
                    completed_stage_ids=[],
                    pending_stage_ids=['step'],
                    stage_results={'step': dict(status='stopped', completed_steps=1)},
                    terminal_observation=self.robot.observe(),
                )
            return dict(
                status='completed',
                reason=None,
                executed_native_steps=2,
                completed_native_steps=2,
                batch_status='completed',
                batch_cursor=2,
                completed_stage_ids=['step'],
                pending_stage_ids=[],
                stage_results={'step': dict(status='completed', completed_steps=2)},
                terminal_observation=self.robot.observe(),
            )

        self.robot.execute = Mock(side_effect=exec_side_effect)
        runner = self.h.programs = ProgramRunner(self.h.program_services())
        self.addCleanup(runner.close)
        obs_id = self.h.latest['observation_id']
        stage = dict(id='step', kind='move', arm='left', grasp_position_m=[.2, -.1, .8], angles_deg=[0, 0, 0])
        source = (
            "import json\n"
            "from ni_rua_client import NiRuaClient\n"
            "client = NiRuaClient()\n"
            f"obs_id = {obs_id!r}\n"
            f"stage = {stage!r}\n"
            "first = client.action([stage], observation_id=obs_id, mode='direct')\n"
            "next_obs = first['data']['receipt']['result_observation_id']\n"
            "blocked = None\n"
            "try:\n"
            "    client.action([stage], observation_id=next_obs, mode='direct')\n"
            "except RuntimeError as exc:\n"
            "    blocked = {\n"
            "        'code': getattr(exc, 'code', None),\n"
            "        'lock_level': getattr(exc, 'lock_level', None),\n"
            "        'cp': (getattr(exc, 'incomplete_action', None) or {}).get('checkpoint_reason'),\n"
            "    }\n"
            "second = client.action([stage], observation_id=next_obs, mode='direct', allow_after_failure=True)\n"
            "print(json.dumps({'blocked': blocked, 'second_status': second['data']['receipt']['status']}))\n"
        )
        with patch('ni_rua.runtime.actions.inspection._trajectory_image', return_value=(dict(status='unavailable'), [])):
            job = runner.run(
                dict(source=source, allow_direct_actions=True),
                dict(thread_id='thread', turn_id='turn', tool_call_id='prog-cp-gate'),
            )
        self.assertEqual(job['status'], 'succeeded', job.get('stderr_text'))
        payload = json.loads(job['stdout_text'].strip())
        # 已确认停稳的 stopped 检查点：盲续被 recovery_latched 拦截，显式 allow_after_failure=True 解锁自恢复
        self.assertEqual(
            payload['blocked'],
            {'code': 'program_blind_continuation_blocked', 'lock_level': 'recovery_latched', 'cp': 'carry_slip_detected'},
        )
        self.assertEqual(payload['second_status'], 'completed')
        self.assertEqual(self.robot.execute.call_count, 2)
        metrics = self.store.read_state('program_loop_metrics', job['job_id'])
        self.assertEqual(metrics['recovery_unlocks_by_ack'], 1)
        self.assertEqual(metrics['hard_lock_blocks'], 0)
        self.assertFalse(metrics['hard_locked'])
        self.assertFalse(metrics['recovery_latched'])
        self.assertEqual(metrics['accepted_after_non_completed'], 0)

    def test_program_run_schema_on_incomplete_action_and_client_acknowledge_failure_on_custom_physical_plugin(self):
        from ni_rua.core.tool_output import ToolOutput, ToolResponse
        from ni_rua.runtime.tools.registry import ToolSpec, validator_for
        from ni_rua.runtime.tools.definitions import public_definitions as public_tools

        prog_tool = next(t for t in public_tools() if t['name'] == 'program_run')
        validator = validator_for(prog_tool['inputSchema'])
        self.assertEqual(
            list(validator.iter_errors({'source': 'print(1)', 'on_incomplete_action': 'allow'})),
            [],
        )
        self.assertTrue(
            list(validator.iter_errors({'source': 'print(1)', 'on_incomplete_action': 'invalid_mode'}))
        )

        # Register a custom physical plugin tool to verify broker physical_action clears client._failure_acknowledged
        call_n = {'n': 0}

        def custom_push_handler(ctx, args, correlation):
            call_n['n'] += 1
            st = 'stopped' if call_n['n'] <= 2 else 'completed'
            rcpt = dict(
                status=st,
                reason='contact_stop' if st == 'stopped' else None,
                physics_advanced=True,
                executed_native_steps=1,
            )
            return ToolResponse(
                ToolOutput(dict(receipt=rcpt)).content_parts(),
                data=dict(action_id=f'custom-{call_n["n"]}', receipt=rcpt),
                kind='action',
            )

        self.h.tool_registry.register(
            ToolSpec(
                definition={
                    'type': 'function',
                    'name': 'custom_push',
                    'description': 'Custom physical push plugin for testing.',
                    'inputSchema': {'type': 'object', 'properties': {'force_n': {'type': 'number'}}, 'additionalProperties': False},
                },
                handler=custom_push_handler,
                roles=frozenset({'actor', 'program'}),
                effect='physical',
                output_schemas={'action': {'type': 'object'}},
            )
        )
        runner = self.h.programs = ProgramRunner(self.h.program_services())
        self.addCleanup(runner.close)

        source = (
            "import json\n"
            "from ni_rua_client import NiRuaClient\n"
            "client = NiRuaClient()\n"
            "r1 = client.call('custom_push', {'force_n': 1.0})\n"
            "client.acknowledge_failure()\n"
            "# 只读观测不得消耗 _failure_acknowledged\n"
            "obs_ro = client.call('robot_observe', {})\n"
            "# 自定义物理插件在显式 acknowledge_failure 后放行第 2 次调用（其再次 stopped 重锁）\n"
            "r2 = client.call('custom_push', {'force_n': 2.0})\n"
            "# 第 3 次未重新确认的盲续必须被 recovery_latched 拦截\n"
            "blocked_third = None\n"
            "try:\n"
            "    client.call('custom_push', {'force_n': 3.0})\n"
            "except RuntimeError as exc:\n"
            "    blocked_third = {'code': getattr(exc, 'code', None), 'trigger_status': getattr(exc, 'trigger_status', None), 'trigger_action_id': getattr(exc, 'trigger_action_id', None)}\n"
            "print(json.dumps({'r1_kind': r1.get('kind'), 'obs_kind': obs_ro.get('kind'), 'r2_kind': r2.get('kind'), 'blocked_third': blocked_third}))\n"
        )
        job = runner.run(
            dict(source=source, allow_direct_actions=True, on_incomplete_action='block'),
            dict(thread_id='thread', turn_id='turn', tool_call_id='prog-custom-phys'),
        )
        self.assertEqual(job['status'], 'succeeded', job.get('stderr_text'))
        out = json.loads(job['stdout_text'].strip())
        self.assertEqual(out['r1_kind'], 'action')
        self.assertEqual(out['obs_kind'], 'observation')
        self.assertEqual(out['r2_kind'], 'action')
        self.assertEqual(
            out['blocked_third'],
            {'code': 'program_blind_continuation_blocked', 'trigger_status': 'stopped', 'trigger_action_id': 'custom-2'},
        )
        self.assertEqual(call_n['n'], 2)

    def _minimal_preview_side_effect(self):
        seq = {'n': 0}

        def preview_side_effect(action):
            seq['n'] += 1
            stage_ids = [s['id'] for s in action['stages']]
            full = dict(
                schema_version='candidate-trajectory-v1',
                source_kind='candidate_command_trajectory_not_measurement',
                frame_id='env_origin',
                tcp_config_id='arx-x5-link6-v1',
                joint_names={'left': [], 'right': []},
                samples=[dict(native_step=0, arms={arm: dict(q_rad=[0.] * 6, jaw_goal_normalized=1., phase='initial')
                                                   for arm in ('left', 'right')})],
                geometry=dict(status='unknown'),
                inter_arm_proximity=dict(status='unknown'),
                execution_binding='exact_cached_rows; no replanning or resampling',
            )
            return dict(
                status='planned',
                plan_id=f'native-loop-{seq["n"]}',
                planned_native_steps=2,
                trajectory_data=full,
                trajectory_evidence=dict(available=True),
                stage_costs={sid: dict(nominal_native_steps=2) for sid in stage_ids},
            )

        return preview_side_effect

    def test_program_loop_gate_confirmed_stop_supports_observe_and_ack_recovery_while_blocking_blind_continuation(self):
        """可控可恢复态回归（stopped/failed/cancelled 且停稳+有终态观测）：拦截盲续，允许 robot_observe 重锚或 allow_after_failure 解锁循环自恢复。"""
        from ni_rua.runtime.programs.program_result import program_result

        for terminal_status in ('stopped', 'failed', 'cancelled'):
            with self.subTest(terminal_status=terminal_status):
                from support.motion_fixtures import setup_dual_arm_harness
                setup_dual_arm_harness(self)
                self.robot.preview_batch = Mock(side_effect=self._minimal_preview_side_effect())
                exec_n = {'n': 0}

                def make_exec(status_mode):
                    def _exec(action, progress_callback=None, cancel_flag=None):
                        exec_n['n'] += 1
                        if exec_n['n'] <= 2:
                            return dict(
                                status=status_mode,
                                reason=f'sim_{status_mode}_{exec_n["n"]}',
                                stop_confirmed=True,
                                executed_native_steps=1,
                                completed_native_steps=0 if status_mode == 'failed' else 1,
                                batch_status='awaiting_observation' if status_mode == 'stopped' else status_mode,
                                batch_cursor=1,
                                failed_stage_id='step' if status_mode == 'failed' else None,
                                completed_stage_ids=[],
                                pending_stage_ids=['step'],
                                stage_results={'step': dict(status=status_mode, completed_steps=1)},
                                terminal_observation=self.robot.observe(),
                            )
                        return dict(
                            status='completed',
                            reason=None,
                            stop_confirmed=True,
                            executed_native_steps=2,
                            completed_native_steps=2,
                            batch_status='completed',
                            batch_cursor=2,
                            completed_stage_ids=['step'],
                            pending_stage_ids=[],
                            stage_results={'step': dict(status='completed', completed_steps=2)},
                            terminal_observation=self.robot.observe(),
                        )
                    return _exec

                self.robot.execute = Mock(side_effect=make_exec(terminal_status))
                runner = self.h.programs = ProgramRunner(self.h.program_services())
                self.addCleanup(runner.close)
                obs0 = self.h.latest['observation_id']
                first_aid = f'act-{terminal_status}-1'
                stage = dict(id='step', kind='move', arm='left', grasp_position_m=[.2, -.1, .8], angles_deg=[0, 0, 0])

                source = (
                    "import json\n"
                    "from ni_rua_client import NiRuaClient, ProgramBrokerError\n"
                    "c = NiRuaClient()\n"
                    f"obs0 = {obs0!r}\n"
                    f"stage = {stage!r}\n"
                    f"r1 = c.action([stage], observation_id=obs0, action_id={first_aid!r}, mode='direct')\n"
                    "out1 = c.read_outcome(r1)\n"
                    "obs1 = out1['observation_id']\n"
                    "# 1) 盲续必须被 recovery_latched 拦截\n"
                    "blind_err = None\n"
                    "try:\n"
                    f"    c.action([stage], observation_id=obs1, action_id='act-{terminal_status}-blind', mode='direct')\n"
                    "except ProgramBrokerError as exc:\n"
                    "    blind_err = {'code': exc.code, 'lock_level': exc.lock_level, 'trigger_status': exc.trigger_status, 'trigger_action_id': exc.trigger_action_id}\n"
                    "# 2) 携带 allow_after_failure=True 但使用过期锚点或重复 action_id 仍须被门禁 2 拒绝且不提前解锁\n"
                    "stale_ack_err = None\n"
                    "try:\n"
                    f"    c.action([stage], observation_id=obs0, action_id='act-{terminal_status}-stale', mode='direct', allow_after_failure=True)\n"
                    "except ProgramBrokerError as exc:\n"
                    "    stale_ack_err = exc.code\n"
                    "dup_ack_err = None\n"
                    "try:\n"
                    f"    c.action([stage], observation_id=obs1, action_id={first_aid!r}, mode='direct', allow_after_failure=True)\n"
                    "except ProgramBrokerError as exc:\n"
                    "    dup_ack_err = exc.code\n"
                    "# 3) 显式 robot_observe 锚定当前最新终态后解锁 recovery_latched，续发动作 2（再次停稳重锁）\n"
                    "obs_reply = c.observe()\n"
                    "ro_obs = obs_reply['data']['observation_id']\n"
                    f"r2 = c.action([stage], observation_id=ro_obs, action_id='act-{terminal_status}-2', mode='direct')\n"
                    "out2 = c.read_outcome(r2)\n"
                    "obs2 = out2['observation_id']\n"
                    "# 4) 再次盲续仍被拦截；随后显式 allow_after_failure=True + 新 action_id + 最新终态 obs2 解锁完成\n"
                    "blind_err2 = None\n"
                    "try:\n"
                    f"    c.action([stage], observation_id=obs2, action_id='act-{terminal_status}-blind2', mode='direct')\n"
                    "except ProgramBrokerError as exc:\n"
                    "    blind_err2 = exc.code\n"
                    f"r3 = c.action([stage], observation_id=obs2, action_id='act-{terminal_status}-3', mode='direct', allow_after_failure=True, require_completed=True)\n"
                    "out3 = c.read_outcome(r3)\n"
                    "print(json.dumps({\n"
                    "    'first_status': out1['status'],\n"
                    "    'blind_err': blind_err,\n"
                    "    'stale_ack_err': stale_ack_err,\n"
                    "    'dup_ack_err': dup_ack_err,\n"
                    "    'second_status': out2['status'],\n"
                    "    'blind_err2': blind_err2,\n"
                    "    'third_status': out3['status'],\n"
                    "}))\n"
                )
                with patch('ni_rua.runtime.actions.inspection._trajectory_image', return_value=(dict(status='unavailable'), [])):
                    job = runner.run(
                        dict(source=source, allow_direct_actions=True, on_incomplete_action='block'),
                        dict(thread_id='thread', turn_id='turn', tool_call_id=f'prog-recover-{terminal_status}'),
                    )
                self.assertEqual(job['status'], 'succeeded', job.get('stderr_text'))
                out = json.loads(job['stdout_text'].strip())
                self.assertEqual(out['first_status'], terminal_status)
                self.assertEqual(
                    out['blind_err'],
                    {
                        'code': 'program_blind_continuation_blocked',
                        'lock_level': 'recovery_latched',
                        'trigger_status': terminal_status,
                        'trigger_action_id': first_aid,
                    },
                )
                self.assertEqual(out['stale_ack_err'], 'stale_observation')
                self.assertEqual(out['dup_ack_err'], 'program_duplicate_action_id')
                self.assertEqual(out['second_status'], terminal_status)
                self.assertEqual(out['blind_err2'], 'program_blind_continuation_blocked')
                self.assertEqual(out['third_status'], 'completed')
                self.assertEqual(self.robot.execute.call_count, 3)

                metrics = self.store.read_state('program_loop_metrics', job['job_id'])
                self.assertEqual(metrics['actions_accepted'], 3)
                self.assertEqual(metrics['actions_completed'], 1)
                self.assertEqual(metrics['actions_non_completed'], 2)
                self.assertEqual(metrics['recovery_unlocks_by_observe'], 1)
                self.assertEqual(metrics['recovery_unlocks_by_ack'], 1)
                self.assertEqual(metrics['hard_lock_blocks'], 0)
                self.assertFalse(metrics['hard_locked'])
                self.assertFalse(metrics['recovery_latched'])
                self.assertEqual(metrics['accepted_after_non_completed'], 0)
                self.assertNotIn('program_loop_metrics', program_result(self.store, job))

    def test_program_loop_gate_hard_locks_unconfirmed_and_dangerous_states_permanently(self):
        """危险/未确认态硬锁死回归（unknown / stop_confirmed=False / stop_confirmation.confirmed=False / execution_uncertain / 缺终态观测）：即使重拍或 allow_after_failure=True 仍永久锁死。"""
        from ni_rua.runtime.programs.loop_gate import ProgramPhysicalWriteLockedError
        from ni_rua.runtime.programs.program_result import program_result

        cases = [
            ('unknown', 'unknown', dict()),
            ('stop_confirmed_false', 'stopped', dict(stop_confirmed=False)),
            ('stop_confirmation_false', 'stopped', dict(stop_confirmation={'confirmed': False})),
            ('execution_uncertain', 'stopped', dict(execution_uncertain=True)),
            ('missing_terminal_obs', 'stopped', dict(omit_terminal=True)),
        ]
        for case_name, expected_status, opts in cases:
            with self.subTest(case=case_name):
                from support.motion_fixtures import setup_dual_arm_harness
                setup_dual_arm_harness(self)
                self.robot.preview_batch = Mock(side_effect=self._minimal_preview_side_effect())

                def make_exec(cname, exp_status, c_opts):
                    def _exec(action, progress_callback=None, cancel_flag=None):
                        if cname == 'unknown':
                            raise RuntimeError('simulated_worker_ack_lost')
                        res = dict(
                            status=exp_status,
                            reason=f'sim_{cname}',
                            executed_native_steps=1,
                            completed_native_steps=1,
                            batch_status='awaiting_observation',
                            batch_cursor=1,
                            completed_stage_ids=[],
                            pending_stage_ids=['step'],
                            stage_results={'step': dict(status=exp_status, completed_steps=1)},
                        )
                        if not c_opts.get('omit_terminal'):
                            res['terminal_observation'] = self.robot.observe()
                        for k in ('stop_confirmed', 'stop_confirmation', 'execution_uncertain'):
                            if k in c_opts:
                                res[k] = c_opts[k]
                        return res
                    return _exec

                self.robot.execute = Mock(side_effect=make_exec(case_name, expected_status, opts))
                runner = self.h.programs = ProgramRunner(self.h.program_services())
                self.addCleanup(runner.close)
                obs_id = self.h.latest['observation_id']
                first_aid = f'act-hard-{case_name}-1'
                stage = dict(id='step', kind='move', arm='left', grasp_position_m=[.2, -.1, .8], angles_deg=[0, 0, 0])

                # 故意开启 on_incomplete_action='allow' 并尝试全部绕过手段（直接续发 / allow_after_failure / acknowledge_failure + live robot_observe）
                source = (
                    "import json\n"
                    "from ni_rua_client import NiRuaClient, ProgramBrokerError\n"
                    "c = NiRuaClient()\n"
                    f"obs0 = {obs_id!r}\n"
                    f"stage = {stage!r}\n"
                    f"r1 = c.action([stage], observation_id=obs0, action_id={first_aid!r}, mode='direct')\n"
                    "out1 = c.read_outcome(r1)\n"
                    "next_obs = out1['observation_id'] or obs0\n"
                    "blocks = []\n"
                    "try:\n"
                    f"    c.action([stage], observation_id=next_obs, action_id='act-hard-{case_name}-2', mode='direct')\n"
                    "except ProgramBrokerError as exc:\n"
                    "    blocks.append({'try': 1, 'code': exc.code, 'lock_level': exc.lock_level, 'trigger_status': exc.trigger_status, 'trigger_action_id': exc.trigger_action_id})\n"
                    "try:\n"
                    f"    c.action([stage], observation_id=next_obs, action_id='act-hard-{case_name}-3', mode='direct', allow_after_failure=True)\n"
                    "except ProgramBrokerError as exc:\n"
                    "    blocks.append({'try': 2, 'code': exc.code, 'lock_level': exc.lock_level, 'trigger_status': exc.trigger_status, 'trigger_action_id': exc.trigger_action_id})\n"
                    "c.acknowledge_failure()\n"
                    "obs_after_ro = c.observe()\n"
                    "ro_obs_id = (obs_after_ro.get('data') or {}).get('observation_id') or next_obs\n"
                    "try:\n"
                    f"    c.call('robot_wait', {{'observation_id': ro_obs_id, 'native_steps': 1, 'action_id': 'wait-hard-{case_name}-4'}})\n"
                    "except ProgramBrokerError as exc:\n"
                    "    blocks.append({'try': 3, 'code': exc.code, 'lock_level': exc.lock_level, 'trigger_status': exc.trigger_status, 'trigger_action_id': exc.trigger_action_id})\n"
                    "print(json.dumps({'first_status': out1['status'], 'blocks': blocks}))\n"
                )
                with patch('ni_rua.runtime.actions.inspection._trajectory_image', return_value=(dict(status='unavailable'), [])):
                    job = runner.run(
                        dict(source=source, allow_direct_actions=True, on_incomplete_action='allow'),
                        dict(thread_id='thread', turn_id='turn', tool_call_id=f'prog-hard-{case_name}'),
                    )
                self.assertEqual(job['status'], 'succeeded', job.get('stderr_text'))
                out = json.loads(job['stdout_text'].strip())
                self.assertEqual(out['first_status'], expected_status)
                self.assertEqual(len(out['blocks']), 3)
                for item in out['blocks']:
                    self.assertEqual(item['code'], 'program_physical_write_locked')
                    self.assertEqual(item['lock_level'], 'hard')
                    self.assertEqual(item['trigger_status'], expected_status)
                    self.assertEqual(item['trigger_action_id'], first_aid)

                # 物理执行器调用次数严格为 1，accepted 严格为 1，直接调 Harness.execute 同样被硬锁拦截
                self.assertEqual(self.robot.execute.call_count, 1)
                direct_action = dict(
                    schema_version='0.1',
                    **self.h.identity,
                    world_kind='observed',
                    action_id=f'direct-after-{case_name}',
                    based_on_observation_id=(self.h.latest or {}).get('observation_id') or obs_id,
                    frame_id='env_origin',
                    tcp_config_id='arx-x5-link6-v1',
                    mode='absolute',
                    limits_profile='simulation-slow-v1',
                    timeout_s=10,
                    path=dict(
                        kind='backend_free',
                        orientation='backend_free',
                        blend_radius_m=0,
                        position_tolerance_m=0.005,
                        waypoints=[dict(left=dict(position_m=[0.2, -0.1, 0.8], quaternion_xyzw=[0, 0, 0, 1]))],
                    ),
                    gripper_events=[],
                )
                with self.assertRaises(ProgramPhysicalWriteLockedError) as ctx:
                    self.h.execute(direct_action, correlation={'program_id': job['job_id'], 'tool_call_id': 'direct-bypass'})
                self.assertEqual(ctx.exception.code, 'program_physical_write_locked')
                self.assertEqual(self.robot.execute.call_count, 1)

                metrics = self.store.read_state('program_loop_metrics', job['job_id'])
                self.assertEqual(metrics['actions_accepted'], 1)
                self.assertEqual(metrics['actions_completed'], 0)
                self.assertEqual(metrics['actions_non_completed'], 1)
                self.assertTrue(metrics['write_locked'])
                self.assertTrue(metrics['hard_locked'])
                self.assertFalse(metrics['recovery_latched'])
                self.assertGreaterEqual(metrics['hard_lock_blocks'], 3)
                self.assertEqual(metrics['recovery_unlocks_by_observe'], 0)
                self.assertEqual(metrics['recovery_unlocks_by_ack'], 0)
                self.assertEqual(metrics['accepted_after_non_completed'], 0)
                metric_evts = [
                    e for e in self.store.events_by_type(('observer.program_loop_metrics',))
                    if (e.get('payload') or {}).get('program_id') == job['job_id']
                ]
                self.assertEqual(len(metric_evts), 1)
                self.assertEqual(metric_evts[0]['world_kind'], 'internal')
                self.assertNotIn('program_loop_metrics', program_result(self.store, job))

    def test_observation_grounds_current_world_never_clears_unconfirmed_stop_even_on_captured_live(self):
        """即使 captured_live=True，只要锁存元数据 stop_confirmed!=True，重新拍照亦严禁清除门禁。"""
        from ni_rua.core.tool_output import ToolResponse
        from ni_rua.runtime.programs.program_review import observation_grounds_current_world

        resp = ToolResponse([dict(type='inputText', text='{}')], data={'observation_id': 'obs-live-9', 'captured_live': True}, kind='observation')
        resp.captured_live = True
        for clock in ('real_time', 'simulated_steps'):
            grounded_bad, obs_id_bad, cap_bad = observation_grounds_current_world(
                'robot_observe',
                resp,
                clock=clock,
                owner_observation_id='obs-live-9',
                latched_meta={'result_observation_id': 'obs-live-9', 'stop_confirmed': False},
            )
            self.assertFalse(grounded_bad, clock)
            self.assertEqual((obs_id_bad, cap_bad), ('obs-live-9', True))

            grounded_ok, obs_id_ok, cap_ok = observation_grounds_current_world(
                'robot_observe',
                resp,
                clock=clock,
                owner_observation_id='obs-live-9',
                latched_meta={'result_observation_id': 'obs-live-9', 'stop_confirmed': True},
            )
            self.assertTrue(grounded_ok, clock)
            self.assertEqual((obs_id_ok, cap_ok), ('obs-live-9', True))

    def test_program_sandbox_path_exposes_managed_python_symlink(self):
        """S0 沙盒解释器路径修复：program_run 沙盒与非沙盒环境均在 PATH 首位提供指向当前受管解释器的 python/python3。"""
        import os
        from pathlib import Path
        import sys
        from ni_rua.runtime.programs.runner import _ensure_program_python_bin, program_runtime

        expected_exe = str(Path(sys.executable).resolve())
        # 1) 直接验证 _ensure_program_python_bin 与 program_runtime 建链
        bin_dir = _ensure_program_python_bin(self.store.root / 'private' / 'test-py-bin')
        for alias in ('python', 'python3'):
            link = bin_dir / alias
            self.assertTrue(link.is_symlink())
            self.assertEqual(str(link.resolve()), expected_exe)
        rt_dir, _, read_paths = program_runtime(self.store.root / 'private' / 'test-rt-bin', sandbox_enabled=False)
        self.assertEqual(str((rt_dir / 'bin' / 'python').resolve()), expected_exe)
        self.assertEqual(str((rt_dir / 'bin' / 'python3').resolve()), expected_exe)
        self.assertIn(str(rt_dir), read_paths)

        # 2) 验证真实 program_run 子进程内 shutil.which('python') 命中 PATH 首位并指向受管解释器
        source = (
            "import json, os, shutil\n"
            "from pathlib import Path\n"
            "py = shutil.which('python')\n"
            "py3 = shutil.which('python3')\n"
            "path_head = os.environ.get('PATH', '').split(os.pathsep)[0]\n"
            "print(json.dumps({\n"
            "    'py': py,\n"
            "    'py_resolved': str(Path(py).resolve()) if py else None,\n"
            "    'py3_resolved': str(Path(py3).resolve()) if py3 else None,\n"
            "    'path_head': path_head,\n"
            "}))\n"
        )
        for sandbox_on in (False, True):
            if sandbox_on and not sys.platform.startswith('linux'):
                continue
            services = self.h.program_services()
            from dataclasses import replace as dc_replace
            runner = ProgramRunner(dc_replace(services, sandbox_enabled=sandbox_on))
            self.addCleanup(runner.close)
            job = runner.run(
                dict(source=source, timeout_s=15),
                dict(thread_id='thread', turn_id='turn', tool_call_id=f'prog-py-path-{sandbox_on}'),
            )
            self.assertEqual(job['status'], 'succeeded', job.get('stderr_text'))
            out = json.loads(job['stdout_text'].strip())
            self.assertIsNotNone(out['py'])
            self.assertEqual(str(Path(out['py']).parent), out['path_head'])
            self.assertEqual(out['py_resolved'], expected_exe)
            self.assertEqual(out['py3_resolved'], expected_exe)

        # 3) 模拟共享运行时多进程并发建链触发 FileExistsError：同目标幂等放行，异目标/普通文件冲突照旧报错
        race_dir = self.store.root / 'private' / 'test-py-bin-race'
        race_dir.mkdir(parents=True, exist_ok=True)
        orig_symlink_to = Path.symlink_to

        def racing_symlink_ok(path_obj, target_path, *args, **kwargs):
            orig_symlink_to(path_obj, target_path, *args, **kwargs)
            raise FileExistsError(str(path_obj))

        with patch.object(Path, 'symlink_to', autospec=True, side_effect=racing_symlink_ok):
            self.assertEqual(_ensure_program_python_bin(race_dir), race_dir)
        self.assertEqual(str((race_dir / 'python').resolve()), expected_exe)

        bad_dir = self.store.root / 'private' / 'test-py-bin-conflict'
        bad_dir.mkdir(parents=True, exist_ok=True)
        decoy = bad_dir / 'decoy'
        decoy.write_text('not-python')

        def racing_symlink_conflict(path_obj, target_path, *args, **kwargs):
            orig_symlink_to(path_obj, decoy, *args, **kwargs)
            raise FileExistsError(str(path_obj))

        with patch.object(Path, 'symlink_to', autospec=True, side_effect=racing_symlink_conflict):
            with self.assertRaisesRegex(ValueError, 'program_runtime_link_conflict'):
                _ensure_program_python_bin(bad_dir)

    def test_program_loop_gate_edge_cases_null_status_override_and_non_terminal_observe_unlock(self):
        """边界回归：receipt 含 None/空串 status 或显式 unknown 须硬锁死；5Hz/非终态帧即使无最新终态锚点亦不得解锁。"""
        from ni_rua.runtime.programs.loop_gate import ProgramLoopGate

        # 1) receipt 含 status=None/'' 或调用方传 unknown / receipt 含 unknown 均必须进入 hard_locked
        for idx, (status_arg, rcpt_arg) in enumerate([
            (None, {'status': None, 'result_observation_id': 'obs-1'}),
            ('', {'status': '', 'result_observation_id': 'obs-1'}),
            ('unknown', {'status': 'stopped', 'result_observation_id': 'obs-1'}),
            ('stopped', {'status': 'unknown', 'result_observation_id': 'obs-1'}),
        ]):
            gate = ProgramLoopGate(store=self.store)
            pid = f'p-edge-{idx}'
            gate.record_action_outcome(
                pid,
                action_id=f'a-{idx}',
                status=status_arg,
                receipt=rcpt_arg,
                result_observation_id='obs-1',
            )
            self.assertTrue(gate.is_hard_locked(pid), (status_arg, rcpt_arg))
            self.assertFalse(gate.is_recovery_latched(pid), (status_arg, rcpt_arg))

        # 2) _latest_terminal_observation_id 为 None 时，5Hz 中间帧与 predicted 帧绝不可解锁 recovery_latched
        gate2 = ProgramLoopGate(store=self.store)
        gate2.register_observation('obs-5hz', make_current=False)
        self.store.save('observation', 'obs-pred-edge', {'observation_id': 'obs-pred-edge', 'world_kind': 'predicted'})
        gate2.record_action_outcome(
            'p-obs',
            action_id='a-stop',
            status='stopped',
            receipt={'status': 'stopped', 'stop_confirmed': True, 'result_observation_id': 'obs-term'},
            result_observation_id='obs-term',
        )
        self.assertTrue(gate2.is_recovery_latched('p-obs'))
        self.assertIsNone(gate2.latest_terminal_observation_id)
        self.assertFalse(gate2.acknowledge_grounded_observation('p-obs', 'obs-5hz'))
        self.assertFalse(gate2.acknowledge_grounded_observation('p-obs', 'obs-pred-edge'))
        self.assertTrue(gate2.is_recovery_latched('p-obs'))
        gate2.register_observation('obs-term', make_current=True)
        self.assertTrue(gate2.acknowledge_grounded_observation('p-obs', 'obs-term'))
        self.assertFalse(gate2.is_recovery_latched('p-obs'))

    def test_program_loop_gate_enforces_idempotency_and_terminal_observation_anchor(self):
        """门禁 2 回归测试：拒绝重复 action_id、缺失 action_id、过期锚点、5Hz 中间帧及预测帧锚点。"""
        from ni_rua.runtime.programs.loop_gate import ProgramGateError

        self.robot.preview_batch = Mock(side_effect=self._minimal_preview_side_effect())
        progress_obs_ids = []

        def exec_with_progress(action, progress_callback=None, cancel_flag=None):
            if callable(progress_callback):
                progress_callback(dict(phase='progress', executed_steps=1, observation=self.robot.observe()))
            return dict(
                status='completed',
                reason=None,
                executed_native_steps=2,
                completed_native_steps=2,
                batch_status='completed',
                batch_cursor=2,
                completed_stage_ids=['step'],
                pending_stage_ids=[],
                stage_results={'step': dict(status='completed', completed_steps=2)},
                terminal_observation=self.robot.observe(),
            )

        self.robot.execute = Mock(side_effect=exec_with_progress)
        runner = self.h.programs = ProgramRunner(self.h.program_services())
        self.addCleanup(runner.close)
        obs0 = self.h.latest['observation_id']

        # 预先写入一条非观测（predicted）记录以验证预测帧拒绝
        pred_obs_id = 'obs-predicted-synthetic'
        self.store.save('observation', pred_obs_id, dict(observation_id=pred_obs_id, world_kind='predicted'))

        # 先执行 1 步拿到 5Hz 中间帧与新终态帧
        orig_publish = self.h.publish_observation

        def spy_publish(raw, correlation=None, last_action_id=None, make_current=True, **kw):
            bundle = orig_publish(raw, correlation, last_action_id, make_current=make_current, **kw)
            if not make_current:
                progress_obs_ids.append(bundle['observation_id'])
            return bundle

        stage = dict(id='step', kind='move', arm='left', grasp_position_m=[.2, -.1, .8], angles_deg=[0, 0, 0])
        # 两段测试脚本：在单次 program_run 中先完成 step-1，拿到 5Hz 中间帧后逐项验证门禁 2
        with patch.object(self.h, 'publish_observation', side_effect=spy_publish):
            source = (
                "import json\n"
                "from ni_rua_client import NiRuaClient, ProgramBrokerError\n"
                "c = NiRuaClient()\n"
                f"obs0 = {obs0!r}\n"
                f"pred_obs = {pred_obs_id!r}\n"
                f"stage = {stage!r}\n"
                "r1 = c.action([stage], observation_id=obs0, action_id='uniq-step-1', mode='direct', require_completed=True)\n"
                "obs1 = c.read_outcome(r1)['observation_id']\n"
                "errors = {}\n"
                "# 1) 重复 action_id（不同 operation_id）必须被拒绝\n"
                "try:\n"
                "    c.action([stage], observation_id=obs1, action_id='uniq-step-1', mode='direct')\n"
                "except ProgramBrokerError as exc:\n"
                "    errors['dup_action_id'] = exc.code\n"
                "# 2) 过期观测锚点 obs0 必须被拒绝\n"
                "try:\n"
                "    c.action([stage], observation_id=obs0, action_id='uniq-step-stale', mode='direct')\n"
                "except ProgramBrokerError as exc:\n"
                "    errors['stale_obs'] = exc.code\n"
                "# 3) 预测帧锚点必须被拒绝\n"
                "try:\n"
                "    c.action([stage], observation_id=pred_obs, action_id='uniq-step-pred', mode='direct')\n"
                "except ProgramBrokerError as exc:\n"
                "    errors['pred_obs'] = exc.code\n"
                "# 4) 合法唯一 action_id + 最新正式终态锚点 obs1 放行\n"
                "r2 = c.action([stage], observation_id=obs1, action_id='uniq-step-2', mode='direct', require_completed=True)\n"
                "print(json.dumps({'errors': errors, 'r2_status': c.read_outcome(r2)['status']}))\n"
            )
            with patch('ni_rua.runtime.actions.inspection._trajectory_image', return_value=(dict(status='unavailable'), [])):
                job = runner.run(
                    dict(source=source, allow_direct_actions=True),
                    dict(thread_id='thread', turn_id='turn', tool_call_id='prog-gate2'),
                )
        self.assertEqual(job['status'], 'succeeded', job.get('stderr_text'))
        out = json.loads(job['stdout_text'].strip())
        self.assertEqual(out['errors'], {
            'dup_action_id': 'program_duplicate_action_id',
            'stale_obs': 'stale_observation',
            'pred_obs': 'program_non_terminal_observation_anchor',
        })
        self.assertEqual(out['r2_status'], 'completed')
        self.assertEqual(self.robot.execute.call_count, 2)
        self.assertTrue(progress_obs_ids, '应已记录 5Hz 过程帧 ID')

        # 5) 使用 5Hz 中间帧作为锚点（含 Harness.execute 入口与 program_run 内调用）必须拒绝
        mid_obs_id = progress_obs_ids[0]
        mid_action = dict(
            schema_version='0.1',
            **self.h.identity,
            world_kind='observed',
            action_id='uniq-mid-anchor',
            based_on_observation_id=mid_obs_id,
            frame_id='env_origin',
            tcp_config_id='arx-x5-link6-v1',
            mode='absolute',
            limits_profile='simulation-slow-v1',
            timeout_s=10,
            path=dict(
                kind='backend_free',
                orientation='backend_free',
                blend_radius_m=0,
                position_tolerance_m=0.005,
                waypoints=[dict(left=dict(position_m=[0.2, -0.1, 0.8], quaternion_xyzw=[0, 0, 0, 1]))],
            ),
            gripper_events=[],
        )
        with self.assertRaises(ProgramGateError) as mid_ctx:
            self.h.execute(mid_action, correlation={'program_id': job['job_id'], 'tool_call_id': 'mid-call'})
        self.assertEqual(mid_ctx.exception.code, 'program_non_terminal_observation_anchor')

        # 6) 缺失 action_id 必须拒绝
        missing_aid_action = {k: v for k, v in mid_action.items() if k != 'action_id'}
        missing_aid_action['based_on_observation_id'] = self.h.latest['observation_id']
        with self.assertRaises(ProgramGateError) as aid_ctx:
            self.h.execute(missing_aid_action, correlation={'program_id': job['job_id'], 'tool_call_id': 'missing-aid'})
        self.assertEqual(aid_ctx.exception.code, 'program_action_id_required')

        # 校验审计计数
        metrics = self.h.program_loop_gate.metrics(job['job_id'])
        self.assertEqual(metrics['actions_accepted'], 2)
        self.assertEqual(metrics['actions_completed'], 2)
        self.assertGreaterEqual(metrics['idempotency_blocks'], 2)
        self.assertGreaterEqual(metrics['anchor_blocks'], 3)
        self.assertEqual(metrics['accepted_after_non_completed'], 0)

    def test_program_loop_multi_step_completed_and_deterministic_numeric_return(self):
        """门禁 3 回归测试：单次 program_run 内连续多步 completed 循环读取纯数据 object_table / 3D 差分 / visual_tracks。"""
        from ni_rua.runtime.programs.program_result import program_result

        self.robot.preview_batch = Mock(side_effect=self._minimal_preview_side_effect())
        step_counter = {'n': 0}

        def exec_multi(action, progress_callback=None, cancel_flag=None):
            step_counter['n'] += 1
            idx = step_counter['n']
            return dict(
                status='completed',
                reason=None,
                executed_native_steps=2,
                completed_native_steps=2,
                batch_status='completed',
                batch_cursor=2,
                completed_stage_ids=['step'],
                pending_stage_ids=[],
                stage_results={'step': dict(status='completed', completed_steps=2)},
                process_trajectory={
                    'available': True,
                    'visual_tracks': {
                        'camera_id': 'cam_head',
                        'frames_evaluated': 6 + idx,
                        'effective_hz': 5.0,
                        'clock_sync_status': 'matched',
                        'held_co_motion': {'left': {'track_id': 'o3', 'peak_ee_drift_px': round(1.5 * idx, 2)}},
                    },
                },
                terminal_observation=self.robot.observe(),
            )

        self.robot.execute = Mock(side_effect=exec_multi)

        # 每次发布正式终态观测时写入对应结构化感知记录（模拟 obs3d 持久化输出）
        orig_publish = self.h.publish_observation

        def publish_with_perception(raw, correlation=None, last_action_id=None, make_current=True, **kw):
            bundle = orig_publish(raw, correlation, last_action_id, make_current=make_current, **kw)
            if make_current:
                obs_id = bundle['observation_id']
                idx = step_counter['n']
                self.store.set_state('perception', obs_id, {
                    'observation_id': obs_id,
                    'table': {
                        'columns': ['id', 'centre_m', 'top_z'],
                        'rows': [['o3', [round(0.10 + 0.05 * idx, 3), -0.20, 0.80], 0.85]],
                    },
                    'delta': {
                        'moved': [{'id': 'o3', 'displacement_m': round(0.05 * idx, 3)}],
                        'appeared': [],
                        'vacated': [],
                    },
                })
            return bundle

        runner = self.h.programs = ProgramRunner(self.h.program_services())
        self.addCleanup(runner.close)
        obs0 = self.h.latest['observation_id']
        stage = dict(id='step', kind='move', arm='left', grasp_position_m=[.2, -.1, .8], angles_deg=[0, 0, 0])

        source = (
            "import json\n"
            "from ni_rua_client import NiRuaClient\n"
            "c = NiRuaClient()\n"
            f"obs = {obs0!r}\n"
            f"stage = {stage!r}\n"
            "trace = []\n"
            "for i in range(1, 4):\n"
            "    r = c.action([stage], observation_id=obs, action_id=f'pick-place-{i}', mode='direct', require_completed=True)\n"
            "    out = c.read_outcome(r)\n"
            "    assert r['kind'] == 'action' and r['data']['status'] == 'completed'\n"
            "    assert out['object_table'] == r['data']['object_table']\n"
            "    assert out['object_state_delta'] == r['data']['object_state_delta']\n"
            "    assert out['visual_tracks'] == r['data']['visual_tracks']\n"
            "    obs = out['observation_id']\n"
            "    trace.append({\n"
            "        'step': i,\n"
            "        'action_id': out['action_id'],\n"
            "        'status': out['status'],\n"
            "        'x': out['object_table']['rows'][0][1][0],\n"
            "        'disp_m': out['object_state_delta']['moved'][0]['displacement_m'],\n"
            "        'drift_px': out['visual_tracks']['held_co_motion']['left']['peak_ee_drift_px'],\n"
            "    })\n"
            "print(json.dumps(trace))\n"
        )
        with (
            patch.object(self.h, 'publish_observation', side_effect=publish_with_perception),
            patch('ni_rua.runtime.actions.inspection._trajectory_image', return_value=(dict(status='unavailable'), [])),
        ):
            job = runner.run(
                dict(source=source, allow_direct_actions=True),
                dict(thread_id='thread', turn_id='turn', tool_call_id='prog-3step-loop'),
            )
        self.assertEqual(job['status'], 'succeeded', job.get('stderr_text'))
        trace = json.loads(job['stdout_text'].strip())
        self.assertEqual(trace, [
            {'step': 1, 'action_id': 'pick-place-1', 'status': 'completed', 'x': 0.15, 'disp_m': 0.05, 'drift_px': 1.5},
            {'step': 2, 'action_id': 'pick-place-2', 'status': 'completed', 'x': 0.2, 'disp_m': 0.1, 'drift_px': 3.0},
            {'step': 3, 'action_id': 'pick-place-3', 'status': 'completed', 'x': 0.25, 'disp_m': 0.15, 'drift_px': 4.5},
        ])
        self.assertEqual(self.robot.execute.call_count, 3)

        metrics = self.store.read_state('program_loop_metrics', job['job_id'])
        self.assertEqual(metrics['actions_accepted'], 3)
        self.assertEqual(metrics['actions_completed'], 3)
        self.assertEqual(metrics['actions_non_completed'], 0)
        self.assertEqual(metrics['gate_blocks_total'], 0)
        self.assertFalse(metrics['write_locked'])
        self.assertEqual(metrics['accepted_after_non_completed'], 0)
        self.assertNotIn('program_loop_metrics', program_result(self.store, job))



if __name__ == "__main__":
    unittest.main()
