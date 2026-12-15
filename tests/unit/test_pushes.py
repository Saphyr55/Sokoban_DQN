import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from src.sokoban.game.environment import SokobanEnv
from src.sokoban.game.level_loader import load_levels
from src.sokoban.agents.model import DEVICE, PushDQN, load_model, save_model
from src.sokoban.game.board import Board
from src.sokoban.agents.pushes import PushController
from src.sokoban.training.push import bfs_examples, expert_loss, update


class PushTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.level = self.root / "medium" / "sample.txt"
        self.level.parent.mkdir()
        self.level.write_text("#######\n#@  $.#\n#######", encoding="utf-8")
        self.env = SokobanEnv(levels_dir=self.root)

    def test_bad_map_reported_without_discarding_others(self):
        (self.root / "bad.txt").write_text("#@$$.#", encoding="utf-8")
        with self.assertWarnsRegex(UserWarning, "bad.txt"):
            levels = load_levels(self.root)
        self.assertEqual([l.difficulty for l in levels], ["medium"])

    def test_macro_and_step_budget(self):
        model = PushDQN().to(DEVICE)
        self.env.max_steps = 3
        controller = PushController(model, self.env)
        for _ in range(3):
            self.env.step(controller.action(self.env))
        self.assertTrue(self.env.is_solved())

    def test_terminal_batch_and_reload(self):
        model = PushDQN().to(DEVICE)
        optimizer = torch.optim.Adam(model.parameters())
        board = Board(self.env)
        _, features = board.options(board.start)
        replay = [(features[0], 5., features[:0])] * 64
        self.assertTrue(np.isfinite(update(model, model, optimizer, replay)))
        path = str(self.root / "test.pt")
        save_model(model, path)
        x = torch.as_tensor(features, device=DEVICE)
        torch.testing.assert_close(load_model(path)(x), model(x))

    def test_demo_converts_walk_to_one_push(self):
        board = Board(self.env)
        examples = bfs_examples({"medium": [("sample", board)]}, max_pushes=1)
        features, padding, labels = examples
        self.assertEqual(labels.tolist(), [0])
        self.assertEqual(features.shape, (1, 1, 14))
        self.assertFalse(padding.any())
        self.assertEqual(expert_loss(PushDQN().to(DEVICE), examples).item(), 0)

    def test_margin_ignores_padding(self):
        features = torch.tensor([[[1.], [2.], [100.]]], device=DEVICE)
        padding = torch.tensor([[False, False, True]], device=DEVICE)
        labels = torch.tensor([0], device=DEVICE)
        loss = expert_loss(lambda x: x.squeeze(-1), (features, padding, labels))
        self.assertAlmostEqual(loss.item(), 1.8, places=5)
