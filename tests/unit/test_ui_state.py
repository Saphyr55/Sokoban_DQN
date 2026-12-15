import unittest

from src.sokoban.ui.state import State, after_move, tick, transition


class SessionTests(unittest.TestCase):
    def test_restart_preserves_view_and_agent(self):
        state = State(mode="bfs", facing="left", paused=True, overview=True, elapsed=.1)
        restarted = transition(state, "restart")
        self.assertEqual(restarted, State(mode="bfs", overview=True, status="Breadth-first search"))
        self.assertTrue(state.paused)
        self.assertEqual(state.facing, "left")

    def test_clock_keeps_fraction_and_stops_while_paused(self):
        state, due = tick(State(mode="dqn"), .21, .2, False)
        self.assertTrue(due)
        self.assertAlmostEqual(state.elapsed, .01)
        paused = transition(state, "pause")
        self.assertEqual(tick(paused, 10, .2, False), (paused, False))
        self.assertEqual(transition(paused, "pause").elapsed, 0)

    def test_no_automatic_move_after_quit_or_completion(self):
        state = State(mode="dqn-bfs")
        stopped = transition(state, "quit")
        self.assertFalse(tick(stopped, 1, .1, False)[1])
        self.assertFalse(tick(state, 1, .1, True)[1])
        self.assertEqual(transition(stopped, "next"), stopped)

    def test_human_and_agent_share_victory_feedback(self):
        info = {"solved": True, "deadlock": False, "steps": 7}
        for mode in ("human", "dqn"):
            result = after_move(State(mode=mode), 3, info, True)
            self.assertEqual(result.facing, "right")
            self.assertIn("7 moves", result.status)
