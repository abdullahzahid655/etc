import sys
import os
import glob
import numpy as np
import torch
sys.path.append(os.path.dirname(os.path.dirname(os.path.realpath(__file__))))

from envs.JSBSim.envs import TwoVOneTacticalEnv
from algorithms.mappo.ppo_actor import PPOActor
import time
import logging
logging.basicConfig(level=logging.DEBUG)

class Args:
    def __init__(self) -> None:
        self.gain = 0.01
        self.hidden_size = '128 128'
        self.act_hidden_size = '128 128'
        self.activation_id = 1
        self.use_feature_normalization = False
        self.use_recurrent_policy = True
        self.recurrent_hidden_size = 128
        self.recurrent_hidden_layers = 1
        self.tpdv = dict(dtype=torch.float32, device=torch.device('cpu'))
        self.use_prior = True
    
def _t2n(x):
    return x.detach().cpu().numpy()

def find_latest_checkpoint(env_name, scenario, algo, exp_name):
    """Automatically find the latest checkpoint matching training script parameters.
    
    Args:
        env_name: Environment name (e.g., "MultipleCombat")
        scenario: Scenario name (e.g., "2v1/NoWeapon/two_v_one_tactical")
        algo: Algorithm name (e.g., "mappo")
        exp_name: Experiment name (e.g., "v5_two_v_one_tactical")
    
    Returns:
        tuple: (model_dir, checkpoint_num) or (None, None) if not found
    """
    # Construct path: scripts/results/{env}/{scenario}/{algo}/{exp}/wandb/run-*/files/
    base_path = os.path.join("scripts", "results", env_name, scenario, algo, exp_name, "wandb")
    
    if not os.path.exists(base_path):
        print(f"✗ Base path not found: {base_path}")
        return None, None
    
    # Find all wandb run directories (most recent first)
    run_dirs = sorted(glob.glob(os.path.join(base_path, "run-*")), reverse=True)
    
    if not run_dirs:
        print(f"✗ No wandb run directories found in {base_path}")
        return None, None
    
    # Use the most recent run
    model_dir = os.path.join(run_dirs[0], "files")
    
    if not os.path.exists(model_dir):
        print(f"✗ Model directory not found: {model_dir}")
        return None, None
    
    # Find latest checkpoint
    checkpoint_files = glob.glob(os.path.join(model_dir, "actor_*.pt"))
    if checkpoint_files:
        # Extract checkpoint numbers and find the latest
        checkpoints = []
        for f in checkpoint_files:
            try:
                num = int(os.path.basename(f).replace("actor_", "").replace(".pt", ""))
                checkpoints.append(num)
            except:
                pass
        
        if checkpoints:
            latest_checkpoint = max(checkpoints)
            print(f"✓ Found latest checkpoint: {latest_checkpoint}")
            return model_dir, latest_checkpoint
    
    print(f"✓ Using 'latest' checkpoint alias from {model_dir}")
    return model_dir, "latest"

# ============================================================
# CONFIGURATION - Match these with your training script
# ============================================================
env_name = "MultipleCombat"
scenario = "2v1/NoWeapon/two_v_one_tactical"
algo = "mappo"
exp_name = "v5_two_v_one_tactical"
experiment_name = "2v1_tactical_render_selfplay"

# Automatically find the latest checkpoint
model_dir, checkpoint = find_latest_checkpoint(env_name, scenario, algo, exp_name)

if model_dir is None:
    print("✗ Failed to find checkpoint directory. Using fallback path...")
    model_dir = os.path.join("scripts/results", env_name, scenario, algo, exp_name, "wandb")
    checkpoint = "latest"

num_agents = 3  # 2 Red agents + 1 Blue agent
num_red_agents = 2
num_blue_agents = 1
render = True
episode_rewards = 0

print(f"Using checkpoint directory: {model_dir}")
print(f"Using checkpoint: {checkpoint}")

env = TwoVOneTacticalEnv("2v1/NoWeapon/two_v_one_tactical")
env.seed(0)
args = Args()

# Load red team policy (both red agents use same policy)
red_policy = PPOActor(args, env.observation_space, env.action_space, device=torch.device("cuda"))
red_policy.eval()

# Try to load red policy
if isinstance(checkpoint, int):
    model_path_red = os.path.join(model_dir, f"actor_{checkpoint}.pt")
else:
    # "latest" alias - try to find actor_latest.pt, or find the highest numbered checkpoint
    model_path_red = os.path.join(model_dir, f"actor_{checkpoint}.pt")
    if not os.path.exists(model_path_red):
        checkpoint_files = glob.glob(os.path.join(model_dir, "actor_*.pt"))
        if checkpoint_files:
            latest_file = max(checkpoint_files, key=os.path.getmtime)
            model_path_red = latest_file
            print(f"  'latest' not found, using most recent file: {latest_file}")

try:
    red_policy.load_state_dict(torch.load(model_path_red, map_location='cuda'))
    print(f"✓ Loaded red policy from {model_path_red}")
except Exception as e:
    print(f"✗ Could not load red policy from {model_path_red}")
    print(f"  Error: {e}")

# Load blue agent policy (for 2v1 selfplay, use same policy)
blue_policy = PPOActor(args, env.observation_space, env.action_space, device=torch.device("cuda"))
blue_policy.eval()

# Try to load blue policy (same as red policy in selfplay)
model_path_blue = os.path.join(model_dir, f"actor_{checkpoint}.pt")
if isinstance(checkpoint, int):
    model_path_blue = os.path.join(model_dir, f"actor_{checkpoint}.pt")
else:
    checkpoint_files = glob.glob(os.path.join(model_dir, "actor_*.pt"))
    if checkpoint_files:
        model_path_blue = max(checkpoint_files, key=os.path.getmtime)

try:
    blue_policy.load_state_dict(torch.load(model_path_blue, map_location='cuda'))
    print(f"✓ Loaded blue policy from {model_path_blue}")
except Exception as e:
    print(f"✗ Could not load blue policy from {model_path_blue}")
    print(f"  Error: {e}")

print("Start render")
# Reset environment - TwoVOneTacticalEnv returns (obs, info)
result = env.reset()
if isinstance(result, tuple):
    obs, info = result
else:
    obs = result
    info = {}

if render:
    env.render(mode='txt', filepath=f'{experiment_name}.txt.acmi')

# Initialize RNN states for red agents (2 agents)
red_rnn_states = np.zeros((num_red_agents, 1, 128), dtype=np.float32)
red_masks = np.ones((num_red_agents, 1))

# Initialize RNN states for blue agent (1 agent)
blue_rnn_states = np.zeros((num_blue_agents, 1, 128), dtype=np.float32)
blue_masks = np.ones((num_blue_agents, 1))

# Agent IDs for 2v1 tactical scenario
agent_ids = ['A0100', 'A0101', 'B0100']  # 2 red agents + 1 blue agent

# Split observations: red agents first, then blue agent
red_obs = obs[:num_red_agents, :]
blue_obs = obs[num_red_agents:, :]

step_count = 0
max_steps = 5000  # Prevent infinite loops

while step_count < max_steps:
    step_count += 1
    start = time.time()
    
    # Get red team actions (2 agents, same policy)
    red_actions, _, red_rnn_states = red_policy(red_obs, red_rnn_states, red_masks, deterministic=True)
    red_actions = _t2n(red_actions)
    red_rnn_states = _t2n(red_rnn_states)
    
    # Get blue agent action
    blue_actions, _, blue_rnn_states = blue_policy(blue_obs, blue_rnn_states, blue_masks, deterministic=True)
    blue_actions = _t2n(blue_actions)
    blue_rnn_states = _t2n(blue_rnn_states)
    
    # Concatenate actions: red agents first, then blue agent
    actions = np.concatenate((red_actions, blue_actions), axis=0)
    
    end = time.time()
    # print(f"Policy inference time: {end-start}")
    
    # Step environment
    start = time.time()
    step_result = env.step(actions)
    
    # Handle different return formats
    if len(step_result) == 5:
        obs, _, rewards, dones, infos = step_result
    elif len(step_result) == 4:
        obs, rewards, dones, infos = step_result
    else:
        print(f"Unexpected step return format: {len(step_result)} values")
        break
    
    end = time.time()
    # print(f"Env step time: {end-start}")
    
    # Accumulate rewards for red team (first num_red_agents agents)
    if len(rewards.shape) > 0:
        episode_rewards += rewards[:num_red_agents, ...]
    else:
        episode_rewards += rewards
    
    if render:
        env.render(mode='txt', filepath=f'{experiment_name}.txt.acmi')
    
    # Check termination conditions
    if isinstance(dones, np.ndarray):
        if dones.all():
            print("Episode finished!")
            print(infos)
            break
    elif dones:
        print("Episode finished!")
        print(infos)
        break
    
    # Print status - show blood levels for all agents
    try:
        bloods = [env.agents[agent_id].bloods for agent_id in agent_ids if agent_id in env.agents]
        distances = []
        if 'A0100' in env.agents and 'B0100' in env.agents:
            red_pos = np.array(env.agents['A0100'].get_position())
            blue_pos = np.array(env.agents['B0100'].get_position())
            dist = np.linalg.norm(blue_pos - red_pos)
            distances.append(f"red1_dist:{dist:.1f}")
        if 'A0101' in env.agents and 'B0100' in env.agents:
            red_pos = np.array(env.agents['A0101'].get_position())
            blue_pos = np.array(env.agents['B0100'].get_position())
            dist = np.linalg.norm(blue_pos - red_pos)
            distances.append(f"red2_dist:{dist:.1f}")
        
        dist_str = ", ".join(distances) if distances else "no distance data"
        print(f"step:{env.current_step}, bloods:{bloods}, {dist_str}")
    except Exception as e:
        print(f"step:{env.current_step}, error getting status: {e}")
    
    # Update observations for next step
    red_obs = obs[:num_red_agents, :]
    blue_obs = obs[num_red_agents:, :]

print(f"Episode rewards (red team): {episode_rewards}")
print(f"Total steps: {step_count}")
env.close()
