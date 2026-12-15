import unittest
from pathlib import Path

from src.sokoban.agents.bfs import bfs_plan
from src.sokoban.agents.model import load_model
from src.sokoban.agents.policy import action_source
from src.sokoban.game.environment import SokobanEnv


ROOT = Path(__file__).resolve().parents[2]


class LevelTests(unittest.TestCase):
    
    def test_solutions_are_never_cut_short(self):
    
        model = load_model(str(ROOT / "models/dqn_push.pt"))
    
        for split in ("training", "non_training"):
            env = SokobanEnv(levels_dir=ROOT / "data" / split)
    
            for i, level in enumerate(env.levels):
                with self.subTest(level=level.name):
                    
                    env.reset(i)
                    env.max_steps = 300
                    action = action_source(model, env)()
                    
                    self.assertIn(action, env.valid_actions())
                    
                    if level.difficulty != "easy":
                        continue
                    
                    plan = bfs_plan(env)
                    self.assertTrue(plan)
                    env.max_steps = len(plan)
                    
                    for action in plan:
                        self.assertFalse(env.done)
                        _, _, _, info = env.step(action)
                    
                    self.assertTrue(info["solved"])
                    self.assertEqual(env.steps, len(plan))
