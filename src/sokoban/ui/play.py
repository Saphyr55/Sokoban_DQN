import argparse
from dataclasses import replace
from functools import cache
from pathlib import Path

import pygame
import torch

from . import renderer
from .state import MODES, State, after_move, tick, transition
from ..agents.policy import action_source
from ..agents.model import load_model
from ..game.environment import SokobanEnv


COMMANDS = {
    pygame.K_ESCAPE: "quit", 
    pygame.K_TAB: "overview", 
    pygame.K_SPACE: "pause",
    pygame.K_r: "restart", 
    pygame.K_n: "next",
    pygame.K_1: "human", 
    pygame.K_2: "dqn", 
    pygame.K_3: "bfs",
    pygame.K_4: "dqn-bfs",
}

MOVES = {
    pygame.K_UP: 0, 
    pygame.K_z: 0,
    pygame.K_DOWN: 1,
    pygame.K_s: 1,
    pygame.K_LEFT: 2, 
    pygame.K_q: 2, 
    pygame.K_RIGHT: 3, 
    pygame.K_d: 3,
}

DQN_MODES = ("dqn", "dqn-bfs")


def read_commands(events):
    for event in events:
        if event.type == pygame.QUIT:
            yield "quit"
            return
        if event.type == pygame.KEYDOWN:
            if event.key in COMMANDS:
                yield COMMANDS[event.key]
            elif event.key in MOVES:
                yield MOVES[event.key]


def compatible(model, env):
    return getattr(model, "expected_input_size", None) in (None, 4 * env.height * env.width)


def move(env, state, action):
    
    if action is None:
        return replace(state, paused=True, status="No path found - Press R to restart")
    
    _, _, done, info = env.step(action)
    
    return after_move(state, action, info, done)


def apply_command(state, command, env, get_model):
    """
    Execute only the effects requested by one input, in event order.
    """

    if isinstance(command, int):
        if state.mode == "human" and not state.paused and not env.done:
            return move(env, state, command)
    
        return state
    
    if command in DQN_MODES:
        try:
            get_model(command)
        except (FileNotFoundError, ValueError) as exc:
            return replace(state, status=str(exc))
    
    state = transition(state, command)
    
    if command in ("restart", "next"):
        index = env.level_index if command == "restart" else (env.level_index + 1) % len(env.levels)
        env.reset(index)
        
        if state.mode in DQN_MODES:
            try:
                get_model(state.mode)
            except ValueError as exc:
                return replace(state, mode="human", status=str(exc))
            
    return state


def run(env, args, draw, clock):
    get_move = None
    interval = 1.0 / max(1, args.speed)
    state = transition(State(), args.agent)

    @cache
    def read_model(mode):
        return load_model(args.bfs_model if mode == "dqn-bfs" else args.model)

    def get_model(mode):
        model = read_model(mode)
        
        if not compatible(model, env):
            raise ValueError("This MLP model is incompatible with the level size")
        
        return model

    if state.mode in DQN_MODES:
        try:
            get_model(state.mode)
        except (FileNotFoundError, ValueError) as exc:
            raise SystemExit(str(exc)) from exc

    while state.running:
        
        dt = clock.tick(60) / 1000.0
        
        for command in read_commands(pygame.event.get()):
        
            state = apply_command(state, command, env, get_model)
        
            if not state.running:
                return
        
            if command == state.mode or command in ("restart", "next"):
                get_move = None
                dt = 0.0
        
            elif command == "pause":
                dt = 0.0

        state, due = tick(state, dt, interval, env.done)
        
        if due:
            if get_move is None:
                model = get_model(state.mode) if state.mode in DQN_MODES else None
                get_move = action_source(model, env)
                state = replace(state, status=MODES[state.mode])
            
            state = move(env, state, get_move())
            
        draw(state)


def argparse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/dqn_push.pt")
    parser.add_argument("--bfs-model", default="models/dqn_push_bfs.pt")
    parser.add_argument("--levels-dir", default="data/non_training", help="Root folder for the .txt levels")
    parser.add_argument("--level-file", default=None, help="Load a single .txt level (optional)")
    parser.add_argument("--agent", choices=tuple(MODES), default="human")
    parser.add_argument("--speed", type=int, default=3, help="Moves per second for an agent")
    parser.add_argument("--max-steps", type=int, default=500)
    
    return parser


def main():
    parser = argparse_args()
    args = parser.parse_args()

    levels_path = args.level_file or args.levels_dir
    if not Path(levels_path).exists():
        parser.error(f"Levels not found at {levels_path}")

    env = SokobanEnv(max_steps=args.max_steps, shaping_scale=0.5, levels_dir=levels_path)

    if not torch.cuda.is_available():
        torch.set_num_threads(1)
    pygame.init()
    try:
        size = renderer.window_size(env.levels, pygame.display.get_desktop_sizes()[0])
        screen = pygame.display.set_mode(size, pygame.RESIZABLE)
        pygame.display.set_caption("Sokoban")
        font = pygame.font.SysFont("arial", 25, bold=True)
        small = pygame.font.SysFont("arial", 15)

        def draw(state):
            status = f"Paused - {state.status}" if state.paused else state.status
            renderer.draw(screen, font, small, env, state.mode, status, state.facing, state.overview)

        run(env, args, draw, pygame.time.Clock())
    finally:
        pygame.quit()
