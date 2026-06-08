import sys, os, numpy as np, torch
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from envs.JSBSim.envs import TwoVOneTacticalEnv
from algorithms.mappo.ppo_actor import PPOActor

def _t2n(x): return x.detach().cpu().numpy()

# Load environment
env = TwoVOneTacticalEnv("2v1/NoWeapon/two_v_one_tactical")

# === SET CLOSE INITIAL POSITIONS IN DEGREES (small increments) ===
custom_states = {
    'A0100': {  # Red 1
        'ic_long_gc_deg': 120.0010,   # degrees East
        'ic_lat_geod_deg': 60.0010,   # degrees North
        'ic_h_sl_ft': 20000,
        'ic_psi_true_deg': 0.0,
        'ic_u_fps': 800.0,
        'ic_v_fps': 0.0,
        'ic_w_fps': 0.0,
    },
    'A0101': {  # Red 2, ~500 meters east
        'ic_long_gc_deg': 120.0090,   # ~500 meters at 60° latitude
        'ic_lat_geod_deg': 60.0000,
        'ic_h_sl_ft': 20000,
        'ic_psi_true_deg': 0.0,
        'ic_u_fps': 800.0,
        'ic_v_fps': 0.0,
        'ic_w_fps': 0.0,
    },
    'B0100': {  # Blue, ~1 km east, facing opposite
        'ic_long_gc_deg': 120.0180,   # ~1 km east
        'ic_lat_geod_deg': 60.0000,
        'ic_h_sl_ft': 20000,
        'ic_psi_true_deg': 180.0,    # facing west
        'ic_u_fps': 800.0,
        'ic_v_fps': 0.0,
        'ic_w_fps': 0.0,
    }
}

# Reload each aircraft with custom initial states
for agent_id, state in custom_states.items():
    if agent_id in env.agents:
        env.agents[agent_id].reload(new_state=state)

# Reset with custom positions
result = env.reset()
obs_packed = result[0] if isinstance(result, tuple) else result
env.render(mode='txt', filepath='custom_positions.acmi')

# Load your trained model
class Args:
    def __init__(self):
        self.gain = 0.01
        self.hidden_size = '256 256'
        self.act_hidden_size = '128 128'
        self.activation_id = 1
        self.use_feature_normalization = False
        self.use_recurrent_policy = True
        self.recurrent_hidden_size = 256
        self.recurrent_hidden_layers = 1
        self.tpdv = dict(dtype=torch.float32, device=torch.device('cpu'))
        self.use_prior = True

args = Args()
actor = PPOActor(args, env.observation_space, env.action_space, device=torch.device('cpu'))
actor.load_state_dict(torch.load('actor_latest.pt', map_location='cpu'), strict=False)
actor.eval()

# Run simulation
num_red, num_blue = 2, 1
red_obs = obs_packed[:num_red, :]
blue_obs = obs_packed[num_red:, :]
red_rnn = np.zeros((num_red, 1, 256), dtype=np.float32)
blue_rnn = np.zeros((num_blue, 1, 256), dtype=np.float32)
masks = np.ones((max(num_red, num_blue), 1))

step_count = 0
while True:
    act_red, _, red_rnn = actor(red_obs, red_rnn, masks[:num_red], deterministic=True)
    act_blue, _, blue_rnn = actor(blue_obs, blue_rnn, masks[:num_blue], deterministic=True)
    actions = np.concatenate((_t2n(act_red), _t2n(act_blue)), axis=0)
    
    result = env.step(actions)
    if isinstance(result, tuple):
        if len(result) == 5:
            obs_packed, _, _, dones, _ = result
        elif len(result) == 4:
            obs_packed, _, dones, _ = result
    if np.all(dones): break
    
    red_obs = obs_packed[:num_red, :]
    blue_obs = obs_packed[num_red:, :]
    env.render(mode='txt', filepath='custom_positions.acmi')
    
    step_count += 1

print("ACMI file with closer positions generated!")
env.close()