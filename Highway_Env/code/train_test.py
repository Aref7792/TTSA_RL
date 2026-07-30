from models import non_spiking
from models import SSA
from models import TTSA
from utils.lidar2image import LidarToOccupancyGrid
import highway_env

import argparse
import os.path
import os
import csv
import json
from pathlib import Path
import matplotlib

matplotlib.use('TkAgg')
from matplotlib import pyplot as plt
from collections import deque
import numpy as np
import random
import torch
import gymnasium as gym
import einops
import msgpack
from msgpack_numpy import patch as msgpack_numpy_patch

msgpack_numpy_patch()

from torch.utils.tensorboard import SummaryWriter

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

# -----------------------------
# ARG PARSER FOR MULTIPLE SEEDS
# -----------------------------
parser = argparse.ArgumentParser()
parser.add_argument("--seeds", type=int, default=1,
                    help="Number of seeds to run the experiment")
parser.add_argument("--scenario", type=str, default="highway-v0",
                    help="Scenario: highway-v0 or roundabout-v0 (default)")
parser.add_argument("--mode", type=str, default="non-spiking",
                    help="Mode: non-spiking (default)")
args = parser.parse_args()


# -----------------------------
# HELPER: SET GLOBAL SEEDS
# -----------------------------
def set_global_seed(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


def summarize_continuous(values):
    """Return descriptive statistics and an approximate 95% CI for the mean."""
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return {
            "mean": 0.0, "std": 0.0, "median": 0.0,
            "min": 0.0, "max": 0.0, "sem": 0.0,
            "ci95_low": 0.0, "ci95_high": 0.0,
            "p25": 0.0, "p75": 0.0,
        }

    n = values.size
    mean = float(np.mean(values))
    std = float(np.std(values, ddof=1)) if n > 1 else 0.0
    sem = std / np.sqrt(n) if n > 1 else 0.0
    ci_half_width = 1.96 * sem

    return {
        "mean": mean,
        "std": std,
        "median": float(np.median(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
        "sem": float(sem),
        "ci95_low": float(mean - ci_half_width),
        "ci95_high": float(mean + ci_half_width),
        "p25": float(np.percentile(values, 25)),
        "p75": float(np.percentile(values, 75)),
    }


def wilson_interval(successes, total, z=1.96):
    """Wilson 95% confidence interval for a binomial proportion."""
    if total <= 0:
        return 0.0, 0.0

    p_hat = successes / total
    denominator = 1.0 + (z ** 2) / total
    center = (p_hat + (z ** 2) / (2.0 * total)) / denominator
    margin = (
        z
        * np.sqrt(
            p_hat * (1.0 - p_hat) / total
            + (z ** 2) / (4.0 * total ** 2)
        )
        / denominator
    )
    return float(center - margin), float(center + margin)


# =============================
# RUN EXPERIMENT FOR EACH SEED
# =============================

for run_index in range(args.seeds):

    seed = run_index * 10
    print(f"\n===== RUN {run_index + 1}/{args.seeds} — Using Seed {seed} =====\n")
    set_global_seed(seed)

    # ---- Training Hyperparameters ----
    GAMMA = 0.99
    BATCH_SIZE = 32
    BUFFER_SIZE = int(5e4)
    MIN_REPLAY_SIZE = 10000

    EPSILON_START = 1.0
    EPSILON_END = 0.1
    NUM_ENV = 1
    EPSILON_DECAY = int(7e4)
    TARGET_UPDATE_FREQ = 100 // NUM_ENV
    LR = 1e-4
    SAVE_INTERVAL = 5000
    LOG_INTERVAL = 1000

    NUM_TEST_EPISODES = 25
    TEST_SEEDS = np.arange(1000, 1000 + NUM_TEST_EPISODES, dtype=np.int64)



    # ========== ENV CONFIGS ==========

    if args.scenario == "highway-v0":

        if args.mode == "non-spiking":
            LOG_DIR = f'logs/non_spiking_Highway/_seed_{seed}'
        elif args.mode == "SSA":
            LOG_DIR = f'logs/SSA_Highway/_seed_{seed}'
        elif args.mode == "TTSA":
            LOG_DIR = f'logs/TTSA_Highway/_seed_{seed}'
        config1 = {
            "observation": {
                "type": "LidarObservation",
                "features": ["presence", "distance"],
                "cells": 800,
                "maximum_range": 60
            },
            "action": {"type": "DiscreteMetaAction"},
            "vehicles_density": 1,
            "duration": 50,
        }

        config = {
            "observation": {
                "type": "GrayscaleObservation",
                "observation_shape": (128, 128),
                "stack_size": 1,
                "weights": [0.299, 0.587, 0.114],
                "scaling": 2,
                "centering_position": [.5, .5]
            },
            "action": {"type": "DiscreteMetaAction"},
            "duration": 50,
        }

        config2 = {
            "observation": {
                "type": "Kinematics",
                "vehicles_count": 1,
                "features": ["heading"],
                "absolute": False,
                "order": "sorted"
            },
            "action": {"type": "DiscreteMetaAction"},
            "duration": 50,
        }

        lidar_converter = LidarToOccupancyGrid(output_range=[50, 200], v_max=30)

        # ====== ENVIRONMENTS ======
        env = gym.make("highway-v0", render_mode="rgb_array", config=config)
        env2 = gym.make("highway-v0", render_mode="rgb_array", config=config1)
        env3 = gym.make("highway-v0", render_mode="rgb_array", config=config2)

        tenv = gym.make("highway-v0", render_mode="rgb_array", config=config)
        tenv2 = gym.make("highway-v0", render_mode="rgb_array", config=config1)
        tenv3 = gym.make("highway-v0", render_mode="rgb_array", config=config2)

    elif args.scenario == "roundabout-v0":

        if args.mode == "non-spiking":
            LOG_DIR = f'logs/non_spiking_roundabout/_seed_{seed}'
        elif args.mode == "SSA":
            LOG_DIR = f'logs/SSA_roundabout/_seed_{seed}'
        elif args.mode == "TTSA":
            LOG_DIR = f'logs/TTSA_roundabout/_seed_{seed}'


        config1 = {
            "observation": {
                "type": "LidarObservation",
                "features": ["presence", "distance"],
                "cells": 800,
                "maximum_range": 60
            },
            "action": {"type": "DiscreteMetaAction", "target_speeds": [0, 8, 16]},
            "incoming_vehicle_destination": None,
            "collision_reward": -1,
            "high_speed_reward": 0.2,
            "right_lane_reward": 0,
            "lane_change_reward": -0.05,
            "screen_width": 600,
            "screen_height": 600,
            "centering_position": [0.5, 0.6],
            "duration": 11,
            "normalize_reward": True,
        }

        config = {
            "observation": {
                "type": "GrayscaleObservation",
                "observation_shape": (128, 128),
                "stack_size": 1,
                "weights": [0.299, 0.587, 0.114],  # weights for RGB conversion
                "scaling": 2,
                "centering_position": [.5, .5]
            },
            "action": {"type": "DiscreteMetaAction", "target_speeds": [0, 8, 16]},
            "incoming_vehicle_destination": None,
            "collision_reward": -1,
            "high_speed_reward": 0.2,
            "right_lane_reward": 0,
            "lane_change_reward": -0.05,
            "screen_width": 600,
            "screen_height": 600,
            "centering_position": [0.5, 0.6],
            "duration": 11,
            "normalize_reward": True,
        }

        config2 = {
            "observation": {
                "type": "Kinematics",
                "vehicles_count": 1,
                "features": ["heading"],
                "absolute": False,
                "order": "sorted"
            }, "action": {"type": "DiscreteMetaAction", "target_speeds": [0, 8, 16]},
            "incoming_vehicle_destination": None,
            "collision_reward": -1,
            "high_speed_reward": 0.2,
            "right_lane_reward": 0,
            "lane_change_reward": -0.05,
            "screen_width": 600,
            "screen_height": 600,
            "centering_position": [0.5, 0.6],
            "duration": 11,
            "normalize_reward": True,
        }

        lidar_converter = LidarToOccupancyGrid(output_range=[50, 200], v_max=16)

        env = gym.make("roundabout-v0", render_mode="rgb_array", config=config)
        env2 = gym.make("roundabout-v0", render_mode="rgb_array", config=config1)
        env3 = gym.make("roundabout-v0", render_mode="rgb_array", config=config2)

        tenv = gym.make("roundabout-v0", render_mode="rgb_array", config=config)
        tenv2 = gym.make("roundabout-v0", render_mode="rgb_array", config=config1)
        tenv3 = gym.make("roundabout-v0", render_mode="rgb_array", config=config2)

    # ======= REPLAY BUFFER =======
    replay_buffer = deque(maxlen=BUFFER_SIZE)
    epinfos_buffer = deque([], maxlen=100)
    rews_buffer_ = []

    summary_writer = SummaryWriter(LOG_DIR)

    # ======================================
    # ======= NETWORKS (non-spiking) =======
    # ======================================
    if args.mode == "non-spiking":

        os.makedirs(args.scenario + '/' + '-' + args.mode + '/'+ '-' + str(seed), exist_ok=True)


        online_net = non_spiking.Network(env, env2, device=device,
                             depths1=(8, 16, 16),
                             depths2=(8, 16, 16),
                             final_layer=512, scenario=args.scenario, mode=args.mode, seed=seed)

        target_net = non_spiking.Network(env, env2, device=device,
                             depths1=(8, 16, 16),
                             depths2=(8, 16, 16),
                             final_layer=512, scenario=args.scenario, mode=args.mode, seed=seed)
    elif args.mode == "SSA":

        os.makedirs(args.scenario + '/' + '-' + args.mode + '/'+ '-' + str(seed), exist_ok=True)


        online_net = SSA.Network(env, env2, device=device,
                             depths1=(8, 16, 16),
                             depths2=(8, 16, 16),
                             final_layer=512, num_steps=5, scenario=args.scenario, mode=args.mode, seed=seed)

        target_net = SSA.Network(env, env2, device=device,
                             depths1=(8, 16, 16),
                             depths2=(8, 16, 16),
                             final_layer=512, num_steps=5, scenario=args.scenario, mode=args.mode, seed=seed)

    elif args.mode == "TTSA":

        os.makedirs(args.scenario + '/' + '-' + args.mode + '/'+ '-' + str(seed), exist_ok=True)


        online_net = TTSA.Network(env, env2, device=device,
                             depths1=(8, 16, 16),
                             depths2=(8, 16, 16),
                             final_layer=512, num_steps=5, scenario=args.scenario, mode=args.mode, seed=seed)

        target_net = TTSA.Network(env, env2, device=device,
                             depths1=(8, 16, 16),
                             depths2=(8, 16, 16),
                             final_layer=512, num_steps=5, scenario=args.scenario, mode=args.mode, seed=seed)

    online_net = online_net.to(device)
    target_net = target_net.to(device)
    target_net.load_state_dict(online_net.state_dict())

    optimizer = torch.optim.Adam(online_net.parameters(), lr=LR)

    # ======= INITIAL RESET =======
    h_seed = np.random.randint(0, 2 ** 63)
    obs1, infos = env.reset(seed=h_seed)
    obs2, _ = env2.reset(seed=h_seed)
    obs3, _ = env3.reset(seed=h_seed)

    num_rays = config1["observation"]["cells"]
    angle_range = [0, -2 * np.pi]
    angles = np.linspace(angle_range[0], angle_range[1], num_rays)

    heading = obs3[0][0]
    v_vel = infos['speed']
    occupancy_grid = lidar_converter.process(obs2, angles, v_vel, heading)
    obsp = occupancy_grid

    obs = [obs1, obsp]

    episode_count = 0
    t = 0

    # =====================================================
    # ==================== TRAINING LOOP ==================
    # =====================================================

    for step in range(int(1e5)):

        epsilon = np.interp(step * NUM_ENV,
                            [0, EPSILON_DECAY],
                            [EPSILON_START, EPSILON_END])

        action = online_net.act(obs, epsilon)

        new_obs1, rew, done, termin, infos = env.step(action)
        new_obs2, _, _, _, _ = env2.step(action)
        new_obs3, _, _, _, _ = env3.step(action)

        heading = new_obs3[0][0]
        v_vel = infos['speed']
        occupancy_grid = lidar_converter.process(new_obs2, angles, v_vel, heading)
        obsp = occupancy_grid

        new_obs = [new_obs1, obsp]

        rews_buffer_.append(rew)
        episode_finished = done or termin
        transition = (obs, action, rew, episode_finished, new_obs)
        replay_buffer.append(transition)

        obs = new_obs
        t += 1

        # -------- EPISODE END --------
        if done or termin:
            eprew = sum(rews_buffer_)
            eplen = len(rews_buffer_)
            epinfos_buffer.append({"r": round(eprew, 6), "l": eplen})

            rews_buffer_ = []
            episode_count += 1

            h_seed = np.random.randint(0, 2 ** 63)
            obs1, infos = env.reset(seed=h_seed)
            obs2, _ = env2.reset(seed=h_seed)
            obs3, _ = env3.reset(seed=h_seed)

            v_vel = infos['speed']
            heading = obs3[0][0]
            occupancy_grid = lidar_converter.process(obs2, angles, v_vel, heading)
            obsp = occupancy_grid

            obs = [obs1, obsp]
            t = 0

        # -------- TRAIN NETWORK --------
        if len(replay_buffer) >= 1000:
            transitions = random.sample(replay_buffer, BATCH_SIZE)
            loss = online_net.compute_loss(transitions, target_net)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        # -------- TARGET NET UPDATE --------
        if step % TARGET_UPDATE_FREQ == 0:
            target_net.load_state_dict(online_net.state_dict())

        # -------- LOGGING --------
        if step % LOG_INTERVAL == 0:
            rew_mean = np.mean([e['r'] for e in epinfos_buffer]) or 0
            len_mean = np.mean([e['l'] for e in epinfos_buffer]) or 0

            print()
            print('Seed:', seed)
            print('Step:', step)
            print('Avg Rew:', rew_mean)
            print('Avg Ep len:', len_mean)
            print('Episodes:', episode_count)

            summary_writer.add_scalar('AvgRew', rew_mean, step)
            summary_writer.add_scalar('AvgLen', len_mean, step)

        # -------- SAVE & TEST --------
        if step % SAVE_INTERVAL == 0 or step == 0:

            test_episode_results = []
            online_net.eval()

            with torch.no_grad():
                for test_episode, tseed in enumerate(TEST_SEEDS):
                    tseed = int(tseed)

                    o1, tinfo = tenv.reset(seed=tseed)
                    o2, _ = tenv2.reset(seed=tseed)
                    o3, _ = tenv3.reset(seed=tseed)

                    heading_t = o3[0][0]
                    speed_t = float(tinfo.get("speed", 0.0))
                    occupancy_grid = lidar_converter.process(
                        o2, angles, speed_t, heading_t
                    )
                    obst = [o1, occupancy_grid]

                    terminated = False
                    truncated = False
                    episode_reward = 0.0
                    episode_length = 0
                    episode_speeds = []
                    episode_crashed = False
                    episode_arrived = False

                    while not (terminated or truncated):
                        action = online_net.act(obst, 0)

                        tnew_obs1, trew, terminated, truncated, tinfos = tenv.step(action)
                        tnew_obs2, _, _, _, _ = tenv2.step(action)
                        tnew_obs3, _, _, _, _ = tenv3.step(action)

                        heading_t = tnew_obs3[0][0]
                        speed_t = float(tinfos.get("speed", 0.0))
                        occupancy_grid = lidar_converter.process(
                            tnew_obs2, angles, speed_t, heading_t
                        )
                        obst = [tnew_obs1, occupancy_grid]

                        episode_reward += float(trew)
                        episode_length += 1
                        episode_speeds.append(speed_t)

                        crashed_now = bool(
                            tinfos.get(
                                "crashed",
                                getattr(tenv.unwrapped.vehicle, "crashed", False),
                            )
                        )
                        episode_crashed = episode_crashed or crashed_now

                        arrived_now = bool(
                            tinfos.get(
                                "arrived",
                                tinfos.get("is_success", False),
                            )
                        )
                        episode_arrived = episode_arrived or arrived_now

                    mean_episode_speed = (
                        float(np.mean(episode_speeds)) if episode_speeds else 0.0
                    )

                    test_episode_results.append({
                        "seed": seed,
                        "training_step": step,
                        "test_episode": test_episode,
                        "test_seed": tseed,
                        "reward": episode_reward,
                        "episode_length": episode_length,
                        "mean_speed": mean_episode_speed,
                        "speed_std_within_episode": (
                            float(np.std(episode_speeds, ddof=1))
                            if len(episode_speeds) > 1 else 0.0
                        ),
                        "max_speed": (
                            float(np.max(episode_speeds)) if episode_speeds else 0.0
                        ),
                        "min_speed": (
                            float(np.min(episode_speeds)) if episode_speeds else 0.0
                        ),
                        "crashed": int(episode_crashed),
                        "arrived": int(episode_arrived),
                        "terminated": int(terminated),
                        "truncated": int(truncated),
                    })

            online_net.train()

            test_rewards = np.asarray(
                [r["reward"] for r in test_episode_results], dtype=np.float64
            )
            test_speeds = np.asarray(
                [r["mean_speed"] for r in test_episode_results], dtype=np.float64
            )
            test_lengths = np.asarray(
                [r["episode_length"] for r in test_episode_results], dtype=np.float64
            )
            test_crashes = np.asarray(
                [r["crashed"] for r in test_episode_results], dtype=np.float64
            )
            test_arrivals = np.asarray(
                [r["arrived"] for r in test_episode_results], dtype=np.float64
            )

            reward_stats = summarize_continuous(test_rewards)
            speed_stats = summarize_continuous(test_speeds)
            length_stats = summarize_continuous(test_lengths)

            crash_count = int(test_crashes.sum())
            crash_rate = float(test_crashes.mean())
            crash_ci_low, crash_ci_high = wilson_interval(
                crash_count, NUM_TEST_EPISODES
            )

            arrival_count = int(test_arrivals.sum())
            arrival_rate = float(test_arrivals.mean())
            arrival_ci_low, arrival_ci_high = wilson_interval(
                arrival_count, NUM_TEST_EPISODES
            )

            summary = {
                "seed": seed,
                "training_step": step,
                "num_test_episodes": NUM_TEST_EPISODES,

                "reward_mean": reward_stats["mean"],
                "reward_std": reward_stats["std"],
                "reward_median": reward_stats["median"],
                "reward_min": reward_stats["min"],
                "reward_max": reward_stats["max"],
                "reward_sem": reward_stats["sem"],
                "reward_ci95_low": reward_stats["ci95_low"],
                "reward_ci95_high": reward_stats["ci95_high"],
                "reward_p25": reward_stats["p25"],
                "reward_p75": reward_stats["p75"],

                "speed_mean": speed_stats["mean"],
                "speed_std": speed_stats["std"],
                "speed_median": speed_stats["median"],
                "speed_min": speed_stats["min"],
                "speed_max": speed_stats["max"],
                "speed_sem": speed_stats["sem"],
                "speed_ci95_low": speed_stats["ci95_low"],
                "speed_ci95_high": speed_stats["ci95_high"],
                "speed_p25": speed_stats["p25"],
                "speed_p75": speed_stats["p75"],

                "episode_length_mean": length_stats["mean"],
                "episode_length_std": length_stats["std"],
                "episode_length_median": length_stats["median"],
                "episode_length_ci95_low": length_stats["ci95_low"],
                "episode_length_ci95_high": length_stats["ci95_high"],

                "crash_count": crash_count,
                "crash_rate": crash_rate,
                "crash_ci95_low": crash_ci_low,
                "crash_ci95_high": crash_ci_high,

                "arrival_count": arrival_count,
                "arrival_rate": arrival_rate,
                "arrival_ci95_low": arrival_ci_low,
                "arrival_ci95_high": arrival_ci_high,
            }

            # TensorBoard
            for key, value in summary.items():
                if key not in {"seed", "training_step", "num_test_episodes"}:
                    summary_writer.add_scalar(f"Test/{key}", value, step)

            # Save per-episode and checkpoint-level summaries
            results_directory = (
                Path(args.scenario)
                / f"-{args.mode}"
                / f"-{seed}"
                / "test_results"
            )
            results_directory.mkdir(parents=True, exist_ok=True)

            episode_csv_path = results_directory / f"episodes_step_{step}.csv"
            with episode_csv_path.open("w", newline="") as csv_file:
                writer = csv.DictWriter(
                    csv_file, fieldnames=test_episode_results[0].keys()
                )
                writer.writeheader()
                writer.writerows(test_episode_results)

            summary_csv_path = results_directory / "test_summary.csv"
            write_header = not summary_csv_path.exists()
            with summary_csv_path.open("a", newline="") as csv_file:
                writer = csv.DictWriter(csv_file, fieldnames=summary.keys())
                if write_header:
                    writer.writeheader()
                writer.writerow(summary)

            json_path = results_directory / f"summary_step_{step}.json"
            with json_path.open("w") as json_file:
                json.dump(summary, json_file, indent=4)

            print("\n========== TEST RESULTS ==========")
            print(f"Training step:       {step}")
            print(
                f"Reward:              {summary['reward_mean']:.3f} ± "
                f"{summary['reward_std']:.3f}"
            )
            print(
                f"Reward 95% CI:       [{summary['reward_ci95_low']:.3f}, "
                f"{summary['reward_ci95_high']:.3f}]"
            )
            print(
                f"Average speed:        {summary['speed_mean']:.3f} ± "
                f"{summary['speed_std']:.3f}"
            )
            print(
                f"Speed 95% CI:        [{summary['speed_ci95_low']:.3f}, "
                f"{summary['speed_ci95_high']:.3f}]"
            )
            print(
                f"Crash count/rate:    {summary['crash_count']}/"
                f"{NUM_TEST_EPISODES} ({100.0 * summary['crash_rate']:.2f}%)"
            )
            print(
                f"Crash-rate 95% CI:   [{100.0 * summary['crash_ci95_low']:.2f}%, "
                f"{100.0 * summary['crash_ci95_high']:.2f}%]"
            )
            print(
                f"Arrival rate:        {100.0 * summary['arrival_rate']:.2f}%"
            )
            print(
                f"Mean episode length: {summary['episode_length_mean']:.2f} ± "
                f"{summary['episode_length_std']:.2f}"
            )
            print("==================================")

            print("Saving model...")
            online_net.save(step)