import unittest
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

from src.sokoban.game.environment import GAMMA, SokobanEnv
from src.sokoban.agents.model import load_model, select_action
from src.sokoban.training.cnn import erase_loops, main


class TrainingTests(unittest.TestCase):
    def make_env(self, **kwargs):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        level = Path(folder.name) / "walk.txt"
        level.write_text(
            "######\n#    #\n#  $ #\n#    #\n#  . #\n# @  #\n######",
            encoding="utf-8",
        )
        return SokobanEnv(levels_dir=level, **kwargs)

    def test_loop_removal_keeps_last_departure(self):
        env = self.make_env()
        start = env.reset(0)
        right = env.step(3)[0]
        back = env.step(2)[0]
        path = erase_loops([(start, 3), (right, 2), (back, 0)])
        self.assertEqual([action for _, action in path], [0])

    def test_autonomous_training_without_solver(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            level = root / "push.txt"
            level.write_text("#####\n#@$.#\n#####", encoding="utf-8")
            model = str(root / "model.pt")
            args = ["train.py", "--levels-dir", str(level), "--episodes", "2",
                    "--model", model, "--log", str(root / "log.csv")]
            with patch.dict(sys.modules, {"src.sokoban.agents.bfs": None}), patch.object(sys, "argv", args):
                main()
                env = SokobanEnv(levels_dir=level)
                action = select_action(load_model(model), env.reset(0), 0.0, env.valid_actions())
                self.assertTrue(env.step(action)[3]["solved"])

    def test_timeout_is_terminal(self):
        env = self.make_env(max_steps=2, shaping_scale=0)
        self.assertFalse(env.step(3)[2])
        _, reward, done, info = env.step(2)
        self.assertTrue(done)
        self.assertEqual(info["steps"], 2)
        self.assertAlmostEqual(reward, -2.02)

    def test_shaping_preserves_discounted_return_up_to_constant(self):
        env = self.make_env(max_steps=2, shaping_scale=0.5)
        offset = -env.shaping_scale * env._potential()
        first = env.step(3)[1]
        second = env.step(2)[1]
        self.assertAlmostEqual(first + GAMMA * second, -0.02 - GAMMA * 2.02 + offset)

    def test_dead_square_along_wall(self):
        env = self.make_env()
        for action in [0, 0, 3, 0]:
            _, _, done, info = env.step(action)
        self.assertTrue(done and info["deadlock"])
