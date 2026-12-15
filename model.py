import os
import sys

try:
    import gymnasium as gym
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError as error:
    print(f"Error: missing dependency ({error})", file=sys.stderr)
    sys.exit(84)


USAGE = """USAGE
    python model.py ALGO MODEL [EPISODES]

DESCRIPTION
    ALGO        algorithm of the saved model: dqn or ppo
    MODEL       path to the saved model file
    EPISODES    number of episodes to run (default: 1)"""

ALGOS = ("dqn", "ppo")


def fail(message):
    """Write the error on the error output and exit with the code 84."""
    print(f"Error: {message}", file=sys.stderr)
    sys.exit(84)

class ANN(nn.Module):
    def __init__(self, state_size, action_size):
        super().__init__()
        self.fc1 = nn.Linear(state_size, 64)
        self.fc2 = nn.Linear(64, 64)
        self.fc3 = nn.Linear(64, action_size)

    def forward(self, state):
        x = F.relu(self.fc1(state))
        x = F.relu(self.fc2(x))
        return self.fc3(x)

def load_dqn(path, state_size, action_size):
    """Rebuild the DQN network, load the saved weights, return an action function."""
    network = ANN(state_size, action_size)
    network.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    network.eval()

    def choose_action(state):
        # No exploration: always the action with the highest Q-value.
        with torch.no_grad():
            q_values = network(torch.from_numpy(state).float().unsqueeze(0))
        return int(torch.argmax(q_values, dim=1).item())

    return choose_action

class ActorCritic(nn.Module):
    def __init__(self, state_dim, n_actions, hidden=64):
        super().__init__()
        self.actor = nn.Sequential(
            nn.Linear(state_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, n_actions),
        )
        self.critic = nn.Sequential(
            nn.Linear(state_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, 1)
        )

def load_ppo(path, state_size, action_size):
    network = ActorCritic(state_size, action_size)
    network.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    network.eval()
    def choose_action(state):
        with torch.no_grad():
            logits = network.actor(torch.from_numpy(state).float().unsqueeze(0))
        return int(torch.argmax(logits, dim=1).item())

    return choose_action


LOADERS = {"dqn": load_dqn, "ppo": load_ppo}

def parse_arguments(argv):
    """Return (algo, model_path, episodes) or exit with the right code."""
    if "-h" in argv or "--help" in argv:
        print(USAGE)
        sys.exit(0)
    if len(argv) not in (2, 3):
        fail("wrong number of arguments, use -h for the usage")

    algo, path = argv[0], argv[1]
    if algo not in ALGOS:
        fail(f"unknown ALGO '{algo}', expected dqn or ppo")

    episodes = 1
    if len(argv) == 3:
        try:
            episodes = int(argv[2])
        except ValueError:
            fail(f"EPISODES must be an integer, got '{argv[2]}'")
        if episodes < 1:
            fail("EPISODES must be at least 1")
    return algo, path, episodes


def run(algo, path, episodes):
    if not os.path.isfile(path):
        fail(f"model file not found: {path}")

    # Same settings as in training; only the display window differs.
    try:
        env = gym.make("LunarLander-v3", continuous=False, gravity=-10.0,
                       enable_wind=False, wind_power=15.0, turbulence_power=1.5,
                       render_mode="human")
    except Exception as error:
        fail(f"cannot create the environment ({error})")

    try:
        state_size = env.observation_space.shape[0]
        action_size = env.action_space.n
        try:
            choose_action = LOADERS[algo](path, state_size, action_size)
        except NotImplementedError as error:
            fail(str(error))
        except Exception as error:
            fail(f"cannot load the model '{path}' as {algo} ({error})")

        scores = []
        for episode in range(1, episodes + 1):
            state, _ = env.reset()
            score, done = 0.0, False
            while not done:
                state, reward, terminated, truncated, _ = env.step(choose_action(state))
                score += reward
                done = terminated or truncated
            scores.append(score)
            print(f"Episode {episode}: score = {score:.1f}")

        if episodes > 1:
            mean = sum(scores) / len(scores)
            print(f"Mean score over {episodes} episodes: {mean:.1f}")
    finally:
        env.close()


def main():
    algo, path, episodes = parse_arguments(sys.argv[1:])
    run(algo, path, episodes)
    sys.exit(0)


if __name__ == "__main__":
    main()