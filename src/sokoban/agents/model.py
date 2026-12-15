from __future__ import annotations
import random
import numpy as np
import torch
import torch.nn as nn

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class DQN(nn.Module):
    architecture = "native_cnn_dqn"

    def __init__(self, num_actions: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(4, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(start_dim=1),
            nn.Linear(64 * 4 * 4, 256),
            nn.ReLU(),
            nn.Linear(256, num_actions),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state.float())


class PushDQN(nn.Module):
    """
    Shared Q(s, push) for a variable number of reachable pushes.
    """

    architecture = "push_dqn_v1"

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(14, 64), nn.ReLU(), nn.Linear(64, 32),
                                 nn.ReLU(), nn.Linear(32, 1))

    def forward(self, features):
        return self.net(features.float()).squeeze(-1)


class LegacyCNN(DQN):
    architecture = "cnn_dqn"

    def forward(self, state):
        h, w = state.shape[-2:]
        if h < 7 or w < 7:
            padded = state.new_zeros((*state.shape[:-2], max(h, 7), max(w, 7)))
            padded[:, 0] = 1
            padded[:, :, :h, :w] = state
            state = padded
        return super().forward(state)


class LegacyMLPDQN(nn.Module):
    """
    Compatibility loader for the old fixed 8x8 MLP checkpoint.
    """

    architecture = "legacy_mlp"

    def __init__(self, input_size: int = 4 * 8 * 8, num_actions: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, num_actions),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state.flatten(start_dim=1))


def select_action(model: nn.Module, observation: np.ndarray, epsilon: float = 0.0,
                  valid_actions: list[int] | None = None) -> int:
    """
    Epsilon-greedy action selection, optionally restricting invalid moves.
    """

    expected = getattr(model, "expected_input_size", None)
    
    if expected is not None and int(np.asarray(observation).size) != expected:
        raise ValueError(
            f"This MLP checkpoint expects {expected} input values, but the level provides "
            f"{np.asarray(observation).size}. Train a CNN on your .txt levels using src/train.py."
        )

    actions = valid_actions if valid_actions else [0, 1, 2, 3]
    
    if random.random() < epsilon:
        return random.choice(actions)

    with torch.no_grad():
        
        state = torch.as_tensor(observation, dtype=torch.float32, device=DEVICE).unsqueeze(0)
        q_values = model(state).squeeze(0)
        mask = torch.full_like(q_values, -1e9)
        
        mask[actions] = q_values[actions]
        
        return int(mask.argmax().item())


def save_model(model: nn.Module, path: str) -> None:
    torch.save({
        "architecture": getattr(model, "architecture", "cnn_dqn"),
        "state_dict": model.state_dict(),
    }, path)


def load_model(path: str) -> nn.Module:

    checkpoint = torch.load(path, map_location=DEVICE)

    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
        architecture = checkpoint.get("architecture", "cnn_dqn")
    
    else:
        # Old checkpoints were raw state dictionaries. Distinguish the MLP by
        # the rank-2 weight matrix of the first layer.
        state_dict = checkpoint
        first_weight = state_dict.get("net.0.weight")
        architecture = "legacy_mlp" if first_weight is not None and first_weight.ndim == 2 else "cnn_dqn"


    if architecture == "legacy_mlp":
        first_weight = state_dict["net.0.weight"]
        model = LegacyMLPDQN(input_size=int(first_weight.shape[1])).to(DEVICE)
        model.expected_input_size = int(first_weight.shape[1])
    
    elif architecture == PushDQN.architecture:
        model = PushDQN().to(DEVICE)
        
    elif architecture == "cnn_dqn":
        model = LegacyCNN().to(DEVICE)
    
    else:
        model = DQN().to(DEVICE)

    model.load_state_dict(state_dict)
    model.eval()

    return model
