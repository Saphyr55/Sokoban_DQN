import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pygame
import torch

from src.sokoban.agents.bfs import bfs_plan
from src.sokoban.game.environment import GAMMA, SokobanEnv
from src.sokoban.agents.model import DEVICE, DQN
from src.sokoban.ui import renderer
from src.sokoban.training.cnn import ReplayBuffer, batch_q, demonstrations, group_states, optimize


class GridTests(unittest.TestCase):
    
    def setUp(self):
        torch.set_num_threads(1)
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        for name, height, width in [("a", 3, 5), ("b", 35, 9), ("c", 7, 103), ("d", 5, 1200)]:
            rows = ["#" * width, "#@$." + " " * (width - 5) + "#"]
            rows += ["#" + " " * (width - 2) + "#"] * (height - 3)
            rows.append("#" * width)
            (self.root / f"{name}.txt").write_text("\n".join(rows), encoding="utf-8")
        self.env = SokobanEnv(levels_dir=self.root)

    def test_native_shapes_and_order(self):
        states = [self.env.reset(i) for i in [0, 1, 0, 2]]
        self.assertEqual([s.shape for s in states], [(4, 3, 5), (4, 35, 9), (4, 3, 5), (4, 7, 103)])
        alone = SokobanEnv(levels_dir=self.root / "a.txt")
        np.testing.assert_array_equal(alone.reset(0), states[0])
        net = DQN().to(DEVICE)
        together = batch_q(net, group_states(states))
        separately = torch.cat([net(torch.as_tensor(s[None], device=DEVICE)) for s in states])
        torch.testing.assert_close(together, separately)

    def test_mixed_training_update(self):
        net = DQN().to(DEVICE)
        target = DQN().to(DEVICE)
        memory = ReplayBuffer()
        for i in range(3):
            obs = self.env.reset(i)
            new_obs, reward, done, info = self.env.step(3)
            self.assertTrue(info["solved"])
            memory.add(obs, 3, reward, new_obs, done, [])
        optimizer = torch.optim.Adam(net.parameters())
        loss = optimize(net, target, optimizer, memory, 3, GAMMA, demonstrations(self.env))
        self.assertTrue(np.isfinite(loss))

    def test_open_edges(self):
        path = self.root / "edge.txt"
        path.write_text("@$.", encoding="utf-8")
        env = SokobanEnv(levels_dir=path)
        self.assertEqual(env.valid_actions(), [3])
        self.assertTrue(env.step(2)[3]["invalid"])
        self.assertEqual(bfs_plan(env), [3])

    def test_camera_and_overview(self):
        with patch.dict(os.environ, {"SDL_VIDEODRIVER": "dummy"}):
            pygame.display.init()
            pygame.font.init()
            self.addCleanup(pygame.quit)
            screen = pygame.display.set_mode((480, 360))
            font = pygame.font.Font(None, 16)
            for i in range(len(self.env.levels)):
                self.env.reset(i)
                self.env.player = self.env.height - 2, self.env.width - 2
                size, view = renderer.viewport(self.env, screen.get_size())
                self.assertTrue(view.collidepoint(*reversed(self.env.player)))
                self.assertLessEqual(view.width * size, screen.get_width())
                self.assertLessEqual(view.height * size, screen.get_height() - renderer.TOP - renderer.BOTTOM)
                for overview in (False, True):
                    renderer.draw(screen, font, font, self.env, "human", "", overview=overview)
