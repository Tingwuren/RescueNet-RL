"""Behavioral checks for the Word outline's execution and evidence chain.

Run: .venv/bin/python -m unittest discover -s tests -v
"""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
import json
import numpy as np

from configs.default_config import get_default_config
from data.resource_dataset import ResourceDataset
from planning.broadcast_architecture import BroadcastArchitect
from server.replay_manager import ReplaySessionManager
from server.schemas import SimulationRequest, TrainRequest
from services.evaluation import build_env, evaluate_policy, export_episode_scene
from services.resource_control import ACCEPTANCE_SCENARIOS, ResourceController, configure_execution, execution_evidence


def environment(name='typhoon_residual', **options):
    config = get_default_config()
    config['multimodal_env']['scenario_name'] = name
    env = build_env(config, 'multimodal')
    configure_execution(env, options)
    env.set_custom_base_stations([])
    env.reset(seed=13)
    return env


class OutlineTests(TestCase):
    def test_all_24_cases_and_every_step_are_extracted(self):
        outline = json.loads(Path('docs/测试大纲/测试用例.json').read_text())
        self.assertEqual(len(outline['cases']), 24)
        self.assertEqual(outline['table_count'], 58)
        self.assertEqual(len({c['id'] for c in outline['cases']}), 24)
        for case in outline['cases']:
            self.assertTrue(case['steps'])
            for step in case['steps']:
                self.assertTrue(all(step[k] for k in ('operation', 'expected', 'criterion')))

    def test_five_scenarios_match_outline_and_keep_imported_data(self):
        dataset = ResourceDataset(get_default_config()['multimodal_env']['dataset_path'])
        for name, users, broadcasts, residual in zip(ACCEPTANCE_SCENARIOS, [1500,1280,1360,1420,1320], [3,2,3,4,4], [True,False,True,True,False]):
            scenario = dataset.get(name)
            self.assertEqual(scenario.num_users, users)
            self.assertEqual(len(scenario.communication_modes), 5)
            self.assertEqual(len(scenario.broadcast_modes), broadcasts)
            self.assertEqual(scenario.has_residual_network, residual)
        self.assertIn('super_typhoon__level_4', dataset.list_scenarios())

    def test_all_disasters_have_executable_severity_levels(self):
        dataset = ResourceDataset(get_default_config()['multimodal_env']['dataset_path'])
        for kind in ('rainstorm','typhoon','earthquake','flood','debris_flow'):
            levels = {s.severity_level for name in dataset.list_scenarios() if (s := dataset.get(name)).disaster_type == kind and s.severity_level}
            self.assertEqual(levels,{'level_1','level_2','level_3','level_4'})
        mild = dataset.get('flood_no_residual__level_1')
        severe = dataset.get('flood_no_residual')
        self.assertEqual(severe.severity_level,'level_4')
        self.assertGreater(mild.time_series[0].mode_metrics['Satellite_Ka'].availability,severe.time_series[0].mode_metrics['Satellite_Ka'].availability)
        self.assertEqual(mild.num_users,severe.num_users)

    def test_train_defaults_and_explicit_execution_options(self):
        request = TrainRequest(scenario_name='typhoon_residual', eval_interval=4)
        self.assertEqual(request.eval_interval, 4)
        self.assertEqual(request.simulation_window_hours, 6)
        self.assertEqual(request.coverage_target, 85)
        for logic in ('reinforcement_learning','random_optimization','policy_scheduling'):
            self.assertEqual(SimulationRequest(logic_type=logic).logic_type, logic)

    def test_unicast_multicast_broadcast_have_different_recipients(self):
        counts = {}
        for mode in ('unicast','multicast','broadcast'):
            env = environment(delivery_mode=mode)
            env.user_positions[:] = (8,8)
            env.candidate_locations[0] = (8,8)
            env.broadcast_served[:] = False
            env._activate_broadcast(0,0)
            counts[mode] = int(env.broadcast_served.sum())
            self.assertEqual(env.latest_delivery['delivery_mode'], mode)
        self.assertEqual(counts['unicast'], 1)
        self.assertEqual(counts['multicast'], 375)
        self.assertEqual(counts['broadcast'], 1500)

    def test_relay_is_two_hop_with_shared_backhaul_and_recorded_routes(self):
        env = environment(transport_mode='relay')
        env.user_positions[:] = (8,8)
        env.candidate_locations[0] = (8,8)
        effect = env._deploy_comm(0,0)
        record = env.allocation_records[0]
        self.assertGreater(effect['newly_connected_users'], 0)
        self.assertTrue(record['relay_paths'])
        self.assertTrue(all(p['hop_count'] == 2 for p in record['relay_paths']))
        env_direct = environment(transport_mode='direct')
        env_direct.user_positions[:] = (8,8)
        env_direct.candidate_locations[0] = (8,8)
        env_direct._deploy_comm(0,0)
        self.assertAlmostEqual(record['capacity_mbps'] * 2, env_direct.allocation_records[0]['capacity_mbps'])

    def test_single_communication_mode_constrains_controller_actions(self):
        for logic in ('random_optimization','policy_scheduling'):
            env = environment(logic_type=logic,communication_mode='WiFi6')
            action = ResourceController(logic).select_action(env, None)
            self.assertEqual(env.communication_modes[env._decode_action(action)[1]], 'WiFi6')

    def test_budget_exhaustion_completes_instead_of_requesting_another_action(self):
        env = environment(logic_type='policy_scheduling', communication_mode='5G_700MHz')
        env.max_base_stations = 2
        _, _, reports = evaluate_policy(env, ResourceController('policy_scheduling'), 1, custom_base_stations=[])
        self.assertEqual(reports[0]['steps_taken'],2)
        self.assertEqual(reports[0]['termination_reason'],'budget_exhausted')
        self.assertEqual(len(reports[0]['execution_evidence']['allocations']),2)

    def test_repeated_actions_are_logged_but_not_exported_as_deployments(self):
        class RepeatingController:
            def select_action(self, env, obs):
                return 0
        env = environment()
        env.max_steps = 3
        _, _, reports = evaluate_policy(env, RepeatingController(), 1, custom_base_stations=[])
        report = reports[0]
        self.assertEqual([s['deployment_applied'] for s in report['steps']],[True,False,False])
        self.assertEqual(len(report['deployment_plan']['deployments']),1)

    def test_utilization_uses_allocations_without_threshold_floor(self):
        env = environment()
        env.allocation_records = [{'capacity_mbps':100.,'allocated_mbps':10.,'mode':'WiFi6','connected_users':1}]
        evidence = execution_evidence(env)
        self.assertEqual(evidence['theoretical_bandwidth_utilization'], .1)
        self.assertFalse(evidence['utilization_pass'])
        env.allocation_records = []
        self.assertIsNone(execution_evidence(env)['theoretical_bandwidth_utilization'])

    def test_architecture_does_not_invent_40mbps(self):
        env = environment()
        for profile in env.scenario.mode_profiles.values():
            profile['max_bandwidth'] = 5.
        self.assertEqual(BroadcastArchitect(env.scenario)._estimate_per_user_bandwidth(),5.)

    def test_export_and_replay_preserve_full_users_and_exact_runtime_metrics(self):
        env = environment(logic_type='random_optimization',delivery_mode='multicast')
        env.max_steps = 3
        rewards, coverages, reports = evaluate_policy(env, ResourceController('random_optimization'), 1, custom_base_stations=[])
        report = reports[0]
        with TemporaryDirectory() as directory:
            exported = export_episode_scene(report, env, Path(directory)/'exports')
            response = dict(avg_reward=rewards[0],avg_final_coverage=coverages[0],reports=reports,scene_export=exported)
            manager = ReplaySessionManager(Path(directory)/'replays')
            session = manager.create_from_simulation(dict(scenario_name='typhoon_residual',algorithm='ppo',logic_type='random_optimization'),response)
            evidence = report['execution_evidence']
            self.assertEqual(exported['deployment_scene']['execution_evidence'], evidence)
            self.assertEqual(session['execution_evidence'], evidence)
            frame = manager.get_frame(session['replay_id'],3,sample_ratio=1)
            self.assertEqual(frame['user_count'],1500)
            self.assertEqual(frame['execution_evidence'], evidence)
            metric = manager.get_link_metrics(session['replay_id'],frame_index=3)
            self.assertEqual(metric['acceptance']['source'],'runtime_allocations')
            self.assertEqual(metric['acceptance']['theoretical_bandwidth_utilization'],evidence['theoretical_bandwidth_utilization'])
            self.assertTrue(manager.artifact_path(session['replay_id'],'frames').is_file())

class ApiFailureTests(TestCase):
    def test_missing_rl_weights_emits_error_and_never_a_result(self):
        from fastapi.testclient import TestClient
        from server.api import app
        client = TestClient(app)
        response = client.post('/api/simulate/stream', json={'scenario_name':'typhoon_residual','checkpoint_path':'/tmp/does-not-exist-acceptance-policy.pt','logic_type':'reinforcement_learning'})
        self.assertEqual(response.status_code, 200)
        events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith('data: ')]
        self.assertIn('error', {event['type'] for event in events})
        self.assertNotIn('result', {event['type'] for event in events})
        self.assertEqual(events[-1]['payload']['state'],'failed')

    def test_unknown_training_scenario_is_rejected_before_a_job_is_started(self):
        from fastapi.testclient import TestClient
        from server.api import app
        response = TestClient(app).post('/api/train', json={'scenario_name':'missing_scenario','total_timesteps':1000})
        self.assertEqual(response.status_code,404)

    def test_training_export_rejects_paths_outside_run_roots(self):
        from fastapi.testclient import TestClient
        from server.api import app
        response = TestClient(app).get('/api/train/artifacts/download', params={'run_dir':'/tmp', 'type':'metadata'})
        self.assertEqual(response.status_code,400)


class TrainingCancellationTests(TestCase):
    def test_cancellation_during_rollout_propagates_to_the_manager(self):
        from algos.ppo import PPOTrainer
        from server.training_manager import TrainingCancelled
        trainer = object.__new__(PPOTrainer)
        trainer.global_step = 7
        trainer.train_cfg = {'total_timesteps': 12000}
        trainer.algo_key = 'ppo'
        def cancel(event):
            raise TrainingCancelled('cancel during an actual progress callback')
        trainer.progress_callback = cancel
        with self.assertRaises(TrainingCancelled):
            trainer._emit_progress('episode', {'episode': 1})

    def test_cancelling_before_initialization_still_emits_terminal_state(self):
        from server.training_manager import TrainingManager, TrainingRun
        manager = TrainingManager()
        run = TrainingRun(run_id='cancel-before-start',scenario_name='typhoon_residual',env_type='multimodal',algorithm='ppo',cancel_requested=True)
        manager._execute_training(run, 'typhoon_residual', 'multimodal', 'ppo',1000,True,None,None,None,None,None,None,None,None,None,[])
        self.assertEqual(run.status,'cancelled')
        self.assertEqual(run.event_history[-1]['payload']['state'],'cancelled')
