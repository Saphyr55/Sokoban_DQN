from dataclasses import dataclass, replace


MODES = {
    "human": "2 - Autonomous DQN    3 - BFS    4 - DQN + BFS",
    "dqn": "Autonomous DQN",
    "bfs": "Breadth-first search",
    "dqn-bfs": "DQN trained with BFS",
}

DIRECTIONS = ("up", "down", "left", "right")


@dataclass(frozen=True)
class State:
    mode: str = "human"
    facing: str = "down"
    overview: bool = False
    paused: bool = False
    running: bool = True
    elapsed: float = 0.0
    status: str = MODES["human"]


def transition(state, command):
    """
    Apply a session command without moving the player or touching the screen.
    """

    if not state.running:
        return state
    
    if command == "quit":
        return replace(state, running=False)

    if command == "overview":
        return replace(state, overview=not state.overview)

    if command == "pause":
        return replace(state, paused=not state.paused, elapsed=0.0)

    if command in ("restart", "next"):
        return State(mode=state.mode, overview=state.overview, status=MODES[state.mode])

    if command in MODES:
        return replace(state, mode=command, elapsed=0.0, paused=False, status=MODES[command])

    return state


def tick(state, dt, interval, done):
    """
    Return the new clock state and whether one automatic move is due.
    """

    if not state.running or state.paused or done or state.mode == "human":
        return state, False
    
    elapsed = state.elapsed + dt

    # Keep fractional frame time, but never catch up a long planning delay in bursts.
    return replace(state, elapsed=elapsed % interval), elapsed >= interval


def after_move(state, action, info, done):
    
    status = state.status
    
    if info["solved"]:
        steps = info["steps"]
        unit = "move" if steps == 1 else "moves"
        status = f"Level completed in {steps} {unit}!"
    
    elif info["deadlock"]:
        status = "Crate stuck - Press R to restart"
    
    elif done:
        status = "Move limit reached - Press R to restart"
        
    return replace(state, facing=DIRECTIONS[action], status=status)
