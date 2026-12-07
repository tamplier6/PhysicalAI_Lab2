import unittest
from types import SimpleNamespace
from train import parse_args, update_reward


class TestLab(unittest.TestCase):
    def test_cli_defaults(self):
        args = parse_args(['--exp_name', 'baseline'])
        self.assertEqual(args.max_iters, 1001)
        self.assertEqual(args.reward_preset, 'baseline')

    def test_reward_isolation(self):
        def fake_cfg():
            scales = SimpleNamespace(box_target=8.0, robot_target_qpos=0.3, gripper_box=4.0)
            return SimpleNamespace(reward_config=SimpleNamespace(scales=scales))
        for preset, target, qpos in [
            ('baseline', 8.0, 0.3),
            ('box_target_strong', 40.0, 0.3),
            ('qpos_strong', 8.0, 30.0),
            ('box_target_half', 4.0, 0.3),
        ]:
            cfg = update_reward(fake_cfg(), preset)
            self.assertEqual(cfg.reward_config.scales.box_target, target)
            self.assertEqual(cfg.reward_config.scales.robot_target_qpos, qpos)
            self.assertEqual(cfg.reward_config.scales.gripper_box, 4.0)


if __name__ == '__main__':
    unittest.main()
