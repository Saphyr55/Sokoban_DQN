from .model import PushDQN, select_action
from .pushes import PushController


def action_source(model, env):
    """
    A missing network selects the standalone BFS solver.
    """

    if model is None:
        from .bfs import bfs_plan
        moves = iter(bfs_plan(env) or ())
        return lambda: next(moves, None)
    
    if isinstance(model, PushDQN):
        controller = PushController(model, env)
        return lambda: controller.action(env)
    
    return lambda: select_action(model, env.get_obs(), valid_actions=env.valid_actions())
