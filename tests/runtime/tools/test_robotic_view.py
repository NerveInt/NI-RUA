"""
- test_robotic_view.py: Synthetic calibrated wrist pose solving; no simulator/provider/GPU.
"""
from copy import deepcopy
from dataclasses import replace
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from ni_rua.core.config import Config
from ni_rua.core.contracts import canonical
from ni_rua.runtime.harness import Harness
from ni_rua.runtime.programs.runner import ProgramRunner
from ni_rua.runtime.tools.plugins.robotic_view import make_robotic_view_tool, read_robotic_view, _solve_pose, _link6_optical_mount
from ni_rua.core.storage.store import Store
from ni_rua.runtime.tools.registry import validator_for
from ni_rua.runtime.actions.robot_action_schema import ROBOT_ACTION_TOOL
from support.paths import REPO_ROOT
import contextlib
import io
import os
from unittest.mock import AsyncMock, patch
from ni_rua.core.config import Config, ConfigError
from ni_rua.apps.evaluation.queue import command
from ni_rua.apps.gateway.workbench import Workbench, _configured_tool_specs
from ni_rua.apps.gateway.cli import main
from ni_rua.core.observation_policy import ACTOR_POLICY, ACTOR_PROFILE
from support.fixture_robot import FixtureRobot

NI_RUA_TEST_TIER = "component"


# --- Folded from tests/test_robotic_view.py ---

def matrix(xyz=(0.,0.,0.), angles=(0.,0.,0.)):
    value=np.eye(4);value[:3,:3]=Rotation.from_euler('xyz',angles,degrees=True).as_matrix();value[:3,3]=xyz
    return value


class RoboticViewTests(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory(prefix='robotic-view-fixture-');self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name);self.identity=dict(run_id='fixture',episode_id='episode',env_instance_id='env',env_generation=1)
        self.store=Store(self.root/'run',self.identity);self.addCleanup(self.store.close)
        self.robot=SimpleNamespace(observe=Mock(side_effect=AssertionError('no new observation')),
            execute=Mock(side_effect=AssertionError('no physical work')),preview_batch=Mock(side_effect=AssertionError('no native preview')))
        config=Config.from_dict(dict(features=dict(observation_profile='rgb_proprio_calibrated_v1',motion_review=False)))
        self.reader=Mock(side_effect=lambda args,corr:read_robotic_view(self.h,args,corr))
        self.spec=make_robotic_view_tool(self.reader)
        self.h=Harness(self.store,self.robot,config=config,tool_specs=(self.spec,))
        self.h.thread_id='fixture-thread'
        self.h.capabilities=dict(frame_id='env_origin',tcp_config_id='arx-x5-link6-v1')
        self.link=matrix((.2,-.1,.3),(12.,25.,40.))
        self.fixed_first=matrix((.06,.01,0.),(0.,20.,0.))
        self.fixed_second=matrix((.038,-.01,0.),(0.,0.,10.))
        self.fixed=self.fixed_first@self.fixed_second
        self.optical=matrix((.01,.02,.03),(90.,0.,90.))
        self.model=dict(base_link='base',joints=[dict(name='wrist',type='fixed',parent='base',child='link6',T_parent_joint=self.link.tolist()),
            dict(name='hand_to_camera_mount',type='fixed',parent='link6',child='camera_base',T_parent_joint=self.fixed_first.tolist()),
            dict(name='camera_joint',type='fixed',parent='camera_base',child='camera',T_parent_joint=self.fixed_second.tolist())])
        self.calibration=dict(reference_frame_id='env_origin',cameras=dict(wrist=dict(
            arm='left',link_name='camera',T_link_camera=self.optical.tolist(),T_world_base=np.eye(4).tolist(),
            K=[[30.,0.,10.],[0.,30.,10.],[0.,0.,1.]],distortion=[],image_size=[20,20])))
        self.state=dict(sim_step=5,step_domain='control_step',arms=dict(left=dict(
            source_kind='measurement',q_rad=[],joint_names=[],
            ee_pose=dict(source_kind='measurement',frame_id='env_origin',tcp_config_id='arx-x5-link6-v1',
                         position_m=self.link[:3,3].tolist(),quaternion_xyzw=Rotation.from_matrix(self.link[:3,:3]).as_quat().tolist()),
            gripper=dict(joint_names=[],position_m=[],position_source_kind='measurement',command_normalized=0.,command_source_kind='command'))))
        self.sample=dict(T_world_camera=(self.link@self.fixed@self.optical).tolist(),
            T_world_link=(self.link@self.fixed).tolist(),T_world_base=np.eye(4).tolist(),
            source_kind='robot_kinematics',sim_step=5,step_domain='control_step')
        self.seq=0;self.save()
        self.args=dict(observation_id=self.h.latest['observation_id'],camera_id='wrist',
            eye_position_m=[.4,.1,.5],target_position_m=[.1,.2,.2],up_vector=[0.,0.,1.])
        self.addCleanup(self.no_execution)

    def save(self, *, identity=None, profile='rgb_proprio_calibrated_v1', scope='actor', import_scene=True):
        self.seq+=1;oid='obs-'+str(self.seq);frame_id='frame-'+str(self.seq)
        def artifact(value,kind):return self.store.put_artifact(canonical(value).encode(),kind,'application/json',scope)
        sample=dict(self.sample,frame_id=frame_id)
        _,image=cv2.imencode('.png',np.zeros((20,20,3),np.uint8))
        bundle=dict(schema_version='0.1',**(identity or self.identity),world_kind='observed',
            observation_id=oid,observation_profile=profile,sim_step=5,step_domain='control_step',
            clock_domain='env/generation-1',calibration_id='fixture-calibration',robot_model_id='fixture-arm',
            robot_model_ref=artifact(self.model,'robot_model'),robot_state_ref=artifact(self.state,'robot_state'),
            cameras=[dict(camera_id='wrist',frame_id=frame_id,width=20,height=20,sim_step=5,step_domain='control_step',
                calibration_ref=artifact(self.calibration,'calibration'),pose_sample_ref=artifact(sample,'camera_pose'),
                rgb_ref=self.store.put_artifact(image.tobytes(),'rgb','image/png'),pixel_transform='identity')])
        self.store.save('observation',oid,bundle)
        if import_scene:self.h.scene.import_observation(bundle)
        self.h.latest=bundle
        if hasattr(self,'args'):self.args['observation_id']=oid
        return bundle

    def invoke(self,args=None,role='actor'):
        return self.h.invoke('robotic_view',self.args if args is None else args,dict(tool_call_id='fixture-view'),role=role)

    def no_execution(self):
        self.robot.observe.assert_not_called();self.robot.execute.assert_not_called();self.robot.preview_batch.assert_not_called()
        self.assertEqual(self.h.action_count,0)

    def test_real_owner_round_trip_handles_non_link6_mount_and_actor_program(self):
        actor=self.invoke();program=self.invoke(role='program')
        self.assertTrue(actor.success,actor.contract_error);self.assertEqual(actor.kind,'robotic_view');self.assertEqual(actor.data,program.data)
        self.assertEqual(self.spec.effect_for(self.args),'read');self.assertEqual(self.spec.roles,frozenset({'actor','program'}))
        move=actor.data['robot_action_preview']['arguments']['stages'][0]
        desired=matrix();desired[:3,:3]=Rotation.from_quat(move['quaternion_xyzw']).as_matrix();desired[:3,3]=move['position_m']
        camera=desired@self.fixed@self.optical
        np.testing.assert_allclose(camera[:3,3],self.args['eye_position_m'],atol=1e-12)
        ray=np.asarray(self.args['target_position_m'])-camera[:3,3];ray/=np.linalg.norm(ray)
        np.testing.assert_allclose(camera[:3,2],ray,atol=1e-12)
        self.assertGreater(float(np.dot(-camera[:3,1],self.args['up_vector'])),0)
        self.assertAlmostEqual(float(np.linalg.det(camera[:3,:3])),1.)
        # Directly inverting only T_link_camera would leave the 98 mm / 20 deg
        # fixed camera-link transform unaccounted for.
        self.assertGreater(np.linalg.norm((desired@self.optical)[:3,3]-camera[:3,3]),.09)
        validator_for(ROBOT_ACTION_TOOL['inputSchema']).validate(actor.data['robot_action_preview']['arguments'])
        self.assertEqual(actor.data['checks'],dict(ik='not_checked',collision='not_checked',visibility='unknown',retention='unknown'))

    def test_fixed_chain_order_and_identity_mount(self):
        got=_link6_optical_mount(self.model,self.calibration['cameras']['wrist'])
        np.testing.assert_allclose(got,self.fixed@self.optical,atol=1e-14)
        direct=dict(self.calibration['cameras']['wrist'],link_name='link6')
        np.testing.assert_allclose(_link6_optical_mount(self.model,direct),self.optical)

    def test_movable_disconnected_cyclic_and_duplicate_chain_rejected(self):
        for mode in ('movable','missing','cycle','duplicate'):
            with self.subTest(mode=mode):
                model=deepcopy(self.model)
                if mode=='movable':model['joints'][1]['type']='revolute'
                elif mode=='missing':model['joints'][1]['parent']='missing'
                elif mode=='cycle':model['joints'][1]['parent']='camera'
                else:model['joints'].append(deepcopy(model['joints'][1]))
                with self.assertRaises(ValueError):_link6_optical_mount(model,self.calibration['cameras']['wrist'])

    def test_optical_look_at_known_axis_and_up(self):
        link,camera=_solve_pose(np.eye(4),[0.,0.,0.],[1.,0.,0.],[0.,0.,1.])
        np.testing.assert_allclose(camera[:3,:3],[[0.,0.,1.],[-1.,0.,0.],[0.,-1.,0.]])
        np.testing.assert_allclose(link,camera)

    def test_degenerate_and_nonfinite_math_inputs_rejected(self):
        for kwargs in [dict(target=[.4,.1,.5]),dict(up=[0.,0.,0.]),dict(up=[-.3,.1,-.3]),
                       dict(eye=[float('nan'),0.,0.]),dict(target=[float('inf'),0.,0.]),dict(up=[True,0.,1.]),
                       dict(eye=[1e308,0.,0.],target=[-1e308,0.,0.])]:
            with self.subTest(kwargs=kwargs),self.assertRaises(ValueError):
                args=dict(eye=self.args['eye_position_m'],target=self.args['target_position_m'],up=self.args['up_vector']);args.update(kwargs)
                _solve_pose(np.eye(4),**args)
        bad=np.eye(4);bad[0,0]=2
        with self.assertRaises(ValueError):_solve_pose(bad,[0.,0.,0.],[1.,0.,0.],[0.,0.,1.])
        bad=np.eye(4);bad[3,0]=.1
        with self.assertRaises(ValueError):_solve_pose(bad,[0.,0.,0.],[1.,0.,0.],[0.,0.,1.])

    def test_invalid_schema_never_reaches_reader(self):
        for args in [dict(self.args,eye_position_m=[0.,0.]),dict(self.args,up_vector=[True,0.,1.]),
                     dict(self.args,camera_id=''),dict(self.args,path='/private/forbidden'),
                     {k:v for k,v in self.args.items() if k!='up_vector'}]:
            with self.subTest(args=args),self.assertRaises(ValueError):self.invoke(args)
        self.reader.assert_not_called()

    def test_stale_missing_latest_and_active_action_rejected(self):
        old=dict(self.args);self.save()
        with self.assertRaisesRegex(ValueError,'current_idle'):self.invoke(old)
        self.h.active_action='active'
        with self.assertRaisesRegex(ValueError,'current_idle'):self.invoke()
        self.h.active_action=None;self.h.latest=None
        with self.assertRaisesRegex(ValueError,'current_idle'):self.invoke()

    def test_cross_identity_is_denied(self):
        self.save(identity=dict(self.identity,episode_id='other'))
        with self.assertRaisesRegex(ValueError,'outside_current_episode'):self.invoke()

    def test_profile_and_disabled_tool_denied_without_reader(self):
        self.h.observation_profile='rgb_proprio_v1'
        with self.assertRaisesRegex(ValueError,'permitted_calibration'):self.invoke()
        self.h.observation_profile='rgb_proprio_calibrated_v1';self.h.disabled_tools=frozenset({'robotic_view'})
        for role in ('actor','program'):
            with self.assertRaisesRegex(ValueError,'tool_disabled'):self.invoke(role=role)
        self.reader.assert_not_called()

    def test_observer_artifact_denied_before_geometry(self):
        self.save(scope='observer',import_scene=False)
        with patch.object(self.h.geometry,'camera',side_effect=AssertionError('must deny before geometry')):
            with self.assertRaises(ValueError):self.invoke()

    def test_unsynchronized_proprio_denied(self):
        self.state['sim_step']=4;self.save()
        with self.assertRaisesRegex(ValueError,'unsynchronized'):self.invoke()

    def test_fixed_camera_or_foreign_ee_frame_denied(self):
        self.calibration['cameras']['wrist']['arm']='center';self.save()
        with self.assertRaises(ValueError):self.invoke()
        self.calibration['cameras']['wrist']['arm']='left';self.state['arms']['left']['ee_pose']['tcp_config_id']='other-tcp';self.save()
        with self.assertRaisesRegex(ValueError,'native_link6'):self.invoke()

    def test_measured_link6_and_camera_mismatch_denied(self):
        self.state['arms']['left']['ee_pose']['position_m'][0]+=.02;self.save()
        with self.assertRaisesRegex(ValueError,'camera_native_link6_mismatch'):self.invoke()

    def test_no_private_provenance_or_fabricated_pose_status(self):
        response=self.invoke();text=canonical(response.data)+canonical(self.h.actor_output.present(response))
        for forbidden in ('sha256','calibration_ref','robot_model_ref',str(self.root),'artifact:'):
            self.assertNotIn(forbidden,text)
        self.assertNotIn('task_success',response.data);self.assertEqual(response.data['status'],'calculated')

    def test_owner_does_not_write_or_read_arbitrary_record(self):
        read=self.store.read
        def guarded(kind,identifier):
            self.assertEqual(kind,'observation');return read(kind,identifier)
        with patch.object(self.store,'read',side_effect=guarded),patch.object(self.store,'save',side_effect=AssertionError('no owner write')),\
             patch.object(self.store,'put_artifact',side_effect=AssertionError('no output artifact')):
            read_robotic_view(self.h,self.args,{})

    def test_currentness_change_during_owner_read_is_rejected(self):
        original=self.h.geometry.camera
        def changed(*args,**kwargs):
            result=original(*args,**kwargs)
            self.h.active_action='concurrent-action'
            return result
        with patch.object(self.h.geometry,'camera',side_effect=changed):
            with self.assertRaisesRegex(ValueError,'current_idle'):self.invoke()

    def test_unknown_stop_gate_is_not_reopened_by_current_observation(self):
        self.h.accepting=False
        self.h.states['unknown-action']=dict(status='status_unknown',stop_confirmation=False)
        before=deepcopy(self.h.states)
        with self.assertRaisesRegex(ValueError,'current_idle'):self.invoke()
        self.assertFalse(self.h.accepting);self.assertEqual(self.h.states,before)

    def test_final_currentness_check_includes_changed_observation_and_stop_gate(self):
        original=self.h.geometry.camera
        for mode in ('observation','stop'):
            self.h.accepting=True;self.save()
            def changed(*args,**kwargs):
                result=original(*args,**kwargs)
                if mode=='observation':self.h.latest=dict(self.h.latest,observation_id='other')
                else:self.h.accepting=False
                return result
            with patch.object(self.h.geometry,'camera',side_effect=changed),self.assertRaisesRegex(ValueError,'current_idle'):
                self.invoke()

    def test_mount_reflection_singular_and_wrong_last_row_rejected(self):
        for index in range(3):
            invalid=np.eye(4)
            if index==0:invalid[0,0]=-1
            elif index==1:invalid[1,1]=0
            else:invalid[3,2]=.1
            cal=dict(self.calibration['cameras']['wrist'],T_link_camera=invalid.tolist())
            with self.assertRaisesRegex(ValueError,'rigid_transform'):_link6_optical_mount(self.model,cal)

    def test_scale_of_up_vector_does_not_change_roll(self):
        args=[self.optical,self.args['eye_position_m'],self.args['target_position_m']]
        first,_=_solve_pose(*args,[0.,0.,1.]);huge,_=_solve_pose(*args,[0.,0.,1e300])
        np.testing.assert_allclose(first,huge,atol=1e-14)

    def test_real_program_broker_receives_same_typed_result(self):
        actor=self.invoke();visible=json.loads(self.h.actor_output.present(actor,exact=True)['contentItems'][0]['text'])
        # Typed broker parity is independent of the real-kernel isolation suite.
        runner=self.h.programs=ProgramRunner(replace(self.h.program_services(),sandbox_enabled=False));self.addCleanup(runner.close)
        source=('from ni_rua_client import NiRuaClient\n'
            'reply=NiRuaClient().call("robotic_view",'+repr(self.args)+')\n'
            'assert reply["success"],reply\nassert reply["kind"]=="robotic_view"\n'
            'assert reply["data"]=='+repr(visible)+'\nprint("pose-only")\n')
        result=runner.run(dict(source=source,timeout_s=10,max_calls=1),
            dict(thread_id=self.h.thread_id,turn_id='fixture-turn',tool_call_id='fixture-program'))
        self.assertEqual(result['status'],'succeeded',result.get('stderr_text'))
        self.assertIn('pose-only',result['stdout_text']);self.assertEqual(result['action_summary']['action_calls'],0)
        self.assertIsNone(result['final_observation_id'])



# --- Folded from tests/test_robotic_view_configuration.py ---

"""The optional wrist-camera suggestion tool follows existing config, CLI and queue precedence."""


class RoboticViewReducedDofTests(unittest.TestCase):
    """5-joint SO-101: the camera link (gripper_link) is the TCP link's parent, and an arbitrary camera pose is not
    reachable, so the view is solved in joint space over the formal robot model and checks.ik reports residuals."""

    def setUp(self):
        from support.embodiment_golden import compile_harness
        root = self.enterContext(tempfile.TemporaryDirectory())
        self.h = compile_harness('so101', root)
        self.addCleanup(self.h.robot.close)
        self.addCleanup(self.h.store.close)
        self.oid = self.h.latest['observation_id']
        self.model = self.h.geometry.store.resolve_json(self.h.latest['robot_model_ref'])
        camera = self.h.geometry.camera(self.h.identity, self.oid, 'wrist')
        self.calibration = camera['calibration']
        self.T_link_camera = np.asarray(self.calibration['T_link_camera'], dtype=float)
        self.joints = list(self.h.embodiment.arm_joint_names['right'])
        measured = dict(zip(camera['state']['arms']['right']['joint_names'], camera['state']['arms']['right']['q_rad']))
        base = self.base_poses([measured[name] for name in self.joints])
        self.T_frame_base = np.asarray(camera['T']) @ np.linalg.inv(base[self.calibration['link_name']] @ self.T_link_camera)
        self.spec = make_robotic_view_tool(lambda *_: None, profile=self.h.embodiment)

    def base_poses(self, q):
        from ni_rua.robot.model.kinematics import fk_manifest
        return fk_manifest(self.model, dict(zip(self.joints, q)), T_world_base=np.eye(4), require_source_kind=False)

    def frame_poses(self, q):
        return {link: self.T_frame_base @ pose for link, pose in self.base_poses(q).items()}

    def view(self, eye, target, up, call_id='so101-view'):
        args = dict(observation_id=self.oid, camera_id='wrist', eye_position_m=[float(v) for v in eye],
                    target_position_m=[float(v) for v in target], up_vector=[float(v) for v in up])
        data = read_robotic_view(self.h, args, dict(tool_call_id=call_id)).data
        validator_for(self.spec.output_schemas['robotic_view']).validate(data)
        return data

    def test_mount_composes_through_the_common_fixed_ancestor(self):
        tcp = self.h.embodiment.tcp_link
        poses = self.base_poses([0.0] * len(self.joints))
        expected = np.linalg.inv(poses[tcp]) @ poses[self.calibration['link_name']] @ self.T_link_camera
        np.testing.assert_allclose(_link6_optical_mount(self.model, self.calibration, tcp_link=tcp), expected, atol=1e-12)
        movable = deepcopy(self.model)
        next(joint for joint in movable['joints'] if joint['child'] == tcp)['type'] = 'revolute'
        with self.assertRaisesRegex(ValueError, '^robotic_view_mount_chain_is_movable$'):
            _link6_optical_mount(movable, self.calibration, tcp_link=tcp)

    def test_reachable_view_is_solved_in_joint_space_and_accepted_by_the_backend(self):
        q = [0.3, -0.4, 0.6, 0.9, 0.5]
        poses = self.frame_poses(q)
        camera = poses[self.calibration['link_name']] @ self.T_link_camera
        data = self.view(camera[:3, 3], camera[:3, 3] + 0.2 * camera[:3, 2], -camera[:3, 1])
        ik = data['checks']['ik']
        tolerance = self.h.embodiment.default_tolerance
        self.assertEqual(ik['tolerances'], dict(eye_position_m=tolerance.position_m,
                                                optical_axis_deg=round(np.degrees(tolerance.orientation_rad), 2)))
        self.assertEqual(ik['status'], 'solved')
        self.assertLessEqual(ik['eye_position_error_m'], 1e-4)
        self.assertLessEqual(ik['optical_axis_error_deg'], 0.05)
        self.assertLessEqual(abs(ik['image_roll_error_deg']), 0.05)
        stage = data['robot_action_preview']['arguments']['stages'][0]
        tcp = poses[self.h.embodiment.tcp_link]
        np.testing.assert_allclose(stage['position_m'], tcp[:3, 3], atol=1e-5)
        self.assertGreater(abs(float(np.dot(stage['quaternion_xyzw'], Rotation.from_matrix(tcp[:3, :3]).as_quat()))),
                           1 - 1e-8)
        reach = self.h.invoke('robot_action', dict(mode='reach', observation_id=self.oid, stages=[stage]),
                              dict(tool_call_id='so101-view-reach'), role='actor')
        self.assertTrue(reach.success, reach.contract_error)
        self.assertTrue(reach.data['stage_results']['view']['ok'])

    def test_unreachable_view_reports_unsolved_residuals(self):
        data = self.view([0.6, 0.4, 0.5], [0.2, 0.0, 0.0], [0.0, 0.0, 1.0])
        ik = data['checks']['ik']
        self.assertEqual(ik['status'], 'unsolved')
        self.assertGreater(ik['eye_position_error_m'], ik['tolerances']['eye_position_m'])
        self.assertEqual(len(data['robot_action_preview']['arguments']['stages']), 1)

    def test_six_joint_arms_keep_the_closed_form_contract(self):
        from ni_rua.robot.model.embodiments import ARX_X5_PROFILE
        six = make_robotic_view_tool(lambda *_: None, profile=ARX_X5_PROFILE).output_schemas['robotic_view']
        self.assertEqual(six['properties']['checks']['properties']['ik'], {'const': 'not_checked'})
        ik = self.spec.output_schemas['robotic_view']['properties']['checks']['properties']['ik']
        self.assertEqual(ik['properties']['status'], {'enum': ['solved', 'unsolved']})

    def test_registry_renders_the_gateway_plugin_for_the_run_embodiment(self):
        # The gateway configures plugins before the robot exists (no profile); the registry the Harness builds with
        # the run's embodiment must publish that robot's TCP config and ik contract, or every non-X5 result fails
        # output validation.
        from ni_rua.robot.model import embodiments
        from ni_rua.runtime.tools.builtins import create_registry
        from ni_rua.runtime.tools.plugins import configured_tool_specs
        config = Config.from_dict(dict(features=dict(robotic_view=True, observation_profile='rgb_proprio_calibrated_v1')))
        unbound = make_robotic_view_tool(lambda *_: None)
        for name in ('ARX_X5_PROFILE', 'LIBERO_FRANKA_PANDA_PROFILE', 'ROBOTWIN_ALOHA_AGILEX_PROFILE', 'SO101_PROFILE'):
            with self.subTest(profile=name):
                profile = getattr(embodiments, name)
                runtime = SimpleNamespace(config=config, embodiment=profile, disabled_tools=frozenset())
                spec = create_registry(configured_tool_specs(config), runtime=runtime).spec('robotic_view', role='actor')
                expected = make_robotic_view_tool(lambda *_: None, profile=profile)
                self.assertEqual(canonical(spec.definition), canonical(expected.definition))
                self.assertEqual(canonical(spec.output_schemas), canonical(expected.output_schemas))
                self.assertEqual(spec.output_schemas['robotic_view']['properties']['tcp_config_id'],
                                 {'const': profile.tcp_config_id})
                if name == 'ARX_X5_PROFILE':  # the default robot's rendering is unchanged
                    self.assertEqual(canonical(spec.definition), canonical(unbound.definition))
                    self.assertEqual(canonical(spec.output_schemas), canonical(unbound.output_schemas))


class RoboticViewConfigurationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def cli(self, *arguments):
        output = io.StringIO()
        with patch.dict(os.environ, {}, clear=True), \
                patch('ni_rua.core.config.LOCAL_CONFIG_PATH', self.root/'missing.local.json'), \
                patch('sys.argv', ['ni_rua', '--print-config', *arguments]), \
                patch('ni_rua.apps.gateway.cli.serve', new_callable=AsyncMock) as serve, \
                contextlib.redirect_stdout(output):
            main()
        serve.assert_not_called()
        return json.loads(output.getvalue())

    def test_default_off_and_strict_boolean_archival_roundtrip(self):
        self.assertFalse(Config.from_dict({}).features.robotic_view)
        for value in (True, False):
            config = Config.from_dict({'features': {'robotic_view': value}})
            self.assertIs(Config.from_dict(config.to_dict()).features.robotic_view, value)
        for value in (0, 1, None, 'true'):
            with self.subTest(value=value), self.assertRaises(ConfigError):
                Config.from_dict({'features': {'robotic_view': value}})

    def test_default_off_preserves_supplied_plugin_tuple_and_constructor_rejects_nonbool(self):
        supplied = (object(),)
        self.assertIs(_configured_tool_specs(Config.from_dict({'features': {'robotic_view': False, 'stereo_guide': False}}), supplied), supplied)
        for value in (0, 1, None, 'true'):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'invalid_control_feature_flag'):
                Workbench(self.root/'unused', config=Config.from_dict({}), robotic_view=value)
        self.assertFalse((self.root/'unused').exists())

    def test_cli_explicit_off_overrides_enabled_config(self):
        config = self.root/'config.json'
        config.write_text(json.dumps({'features': {'robotic_view': True}}))
        self.assertFalse(self.cli()['features']['robotic_view'])
        self.assertTrue(self.cli('--robotic-view')['features']['robotic_view'])
        self.assertFalse(self.cli('--config', str(config), '--no-robotic-view')['features']['robotic_view'])

    def test_cli_disabled_tool_validation_uses_enabled_registry(self):
        values = self.cli('--robotic-view', '--disabled-tools', 'robotic_view')
        self.assertEqual(values['features']['disabled_tools'], ['robotic_view'])
        error = io.StringIO()
        with contextlib.redirect_stderr(error), self.assertRaises(SystemExit):
            self.cli('--no-robotic-view', '--disabled-tools', 'robotic_view')
        self.assertIn('unknown_disabled_tools:robotic_view', error.getvalue())

    def test_queue_roundtrips_explicit_on_off_without_changing_omitted_flags(self):
        case = dict(cwd=str(REPO_ROOT), run_dir=str(self.root/'run'),
                    task='push_T', seed=0, layout_id=0, title='fixture', tag=[])
        default = command(case, 0)
        self.assertFalse(any('robotic-view' in item for item in default))
        for enabled, flag in ((True, '--robotic-view'), (False, '--no-robotic-view')):
            argv = command({**case, 'robotic_view': enabled}, 0)
            self.assertEqual([item for item in argv if item != flag], default)
            self.assertIs(self.cli(*argv[4:])['features']['robotic_view'], enabled)
        for value in (0, 1, None, 'true'):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, 'Invalid robotic_view'):
                command({**case, 'robotic_view': value}, 0)


class RoboticViewArchiveTests(unittest.IsolatedAsyncioTestCase):
    async def test_resume_and_replay_preserve_frozen_tool_setting_including_old_archives(self):
        for mode in ('resume', 'replay'):
            for archived in (None, False, True):
                with self.subTest(mode=mode, archived=archived), tempfile.TemporaryDirectory() as temporary:
                    root = Path(temporary)
                    saved = Config.from_dict({'features': {'motion_review': False, 'sandbox_enabled': False,
                        'grasp_memory_dir': str(root/'memory'), 'robotic_view': bool(archived)}}).to_dict()
                    if archived is None:
                        del saved['features']['robotic_view']
                    run = root/'run'
                    run.mkdir()
                    manifest = dict(schema_version='0.1', run_id='run', episode_id='ep',
                        env_instance_id='env', env_generation=1, actor_information_policy=ACTOR_POLICY,
                        observation_profile=ACTOR_PROFILE, effective_config=saved)
                    (run/'manifest.json').write_text(json.dumps(manifest))
                    incoming = Config.from_dict({'features': {'robotic_view': not bool(archived)}})
                    workbench = Workbench(run, robot=FixtureRobot(root), config=incoming, **{mode: True})
                    try:
                        self.assertIs(workbench.config.features.robotic_view, bool(archived))
                        for role in ('actor', 'program'):
                            names = {tool['name'] for tool in workbench.harness.tool_registry.catalog(workbench.harness, role=role)}
                            self.assertIs('robotic_view' in names, bool(archived))
                        self.assertEqual(json.loads((run/'manifest.json').read_text()), manifest)
                    finally:
                        await workbench.close()


    async def test_pre_snapshot_legacy_resume_cannot_enable_new_plugins_from_incoming_config(self):
        for mode in ('resume', 'replay'):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                run = root/'run'
                run.mkdir()
                manifest = dict(schema_version='0.1', run_id='run', episode_id='ep',
                    env_instance_id='env', env_generation=1, actor_information_policy=ACTOR_POLICY,
                    observation_profile=ACTOR_PROFILE, grasp_memory_dir=str(root/'memory'))
                (run/'manifest.json').write_text(json.dumps(manifest))
                incoming = Config.from_dict({'features': {'robotic_view': True}})
                workbench = Workbench(run, robot=FixtureRobot(root), config=incoming, **{mode: True})
                try:
                    self.assertFalse(workbench.config.features.robotic_view)
                    for role in ('actor', 'program'):
                        names = {tool['name'] for tool in workbench.harness.tool_registry.catalog(workbench.harness, role=role)}
                        self.assertNotIn('robotic_view', names)
                    self.assertEqual(json.loads((run/'manifest.json').read_text()), manifest)
                finally:
                    await workbench.close()



if __name__ == "__main__":
    unittest.main()
