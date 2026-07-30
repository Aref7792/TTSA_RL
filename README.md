## Introduction

This repository contains the official implementation of the paper:

**“New Spiking Architecture for Multi-Modal Decision-Making in Autonomous Vehicles”**  
*(submitted to ECCVW 2026)*

This work introduces a spiking-based multi-modal deep reinforcement learning framework for autonomous driving decision-making. The proposed architecture integrates BEV and radar modalities and leverages neuromorphic computation to efficiently capture both spatial and temporal dynamics in complex traffic environments.

For experimental evaluation, we use:

- **Highway Environment** (Farama Foundation)  
  For details about the reward function, observation space, and environment configuration, please refer to:  
  https://highway-env.farama.org/index.html

The repository is structured as a minimal and reproducible implementation. The main functionality is provided through **the core code file**, which include:

- Model architecture and training pipeline  
- Hyperparameter configuration  
- Environment setup and preprocessing  
- Logging, evaluation, and experiment utilities  

---

## Highway-Env Model Architecture and Training Hyperparameters

The Highway-Env experiments use a multi-modal DQN architecture with bird’s-eye-view (BEV) and LiDAR/radar observations, cross-attention fusion, and a discrete-action control setup in the Highway-Env simulator.

---

### Model Architecture

| Parameter | Setting | Value / Description |
|-----------|---------|---------------------|
| Input modalities | — | Bird’s-eye view (BEV) and LiDAR |
| Fusion type | — | Cross-attention fusion |
| Output embedding size | d_model | 32 |
| Number of attention heads | Nh | 8 |
| Fusion feed-forward dimension | d_ff | 128 |
| Decision head hidden size | d_ff | 512 |
| Q-network output | — | 5 discrete actions (Highway-Env) |
| BEV encoder channels | — | 8 → 16 → 16 |
| LiDAR encoder channels | — | 8 → 16 → 16 |
| BEV convolution kernels | — | 5×5, 3×3, 3×3 |
| LiDAR convolution kernels | — | 7×7, 5×5, 3×3 |
| BEV convolution strides | — | 3, 2, 1 |
| LiDAR convolution strides | — | 3, 3, 1 |
| Encoder activation | — | ReLU / Binary LIF |
| Attention block normalization | — | LayerNorm |
| Transformer MLP activation | — | ReLU |
| Positional encoding | — | Learnable positional embedding |
| Output head | — | Linear Q-head with ReLU hidden layer |

---

### Reinforcement Learning Parameters

| Parameter | Setting | Value / Description |
|-----------|---------|---------------------|
| Algorithm | — | Deep Q-Network (DQN) |
| Total training steps | — | 1 × 10⁵ per scenario |
| Learning rate | — | 1 × 10⁻⁴ |
| Discount factor | gamma | 0.99 |
| Batch size | — | 64 |
| Replay buffer size | — | 5 × 10⁴ transitions |
| Target network update frequency | — | Every 100 steps |
| Loss function | — | DQN temporal-difference loss |
| Optimizer | — | Adam |
| Exploration strategy | — | Epsilon-greedy |
| Epsilon schedule | — | Linear decay from 1.0 to 0.1 over 7 × 10⁴ steps |
| Reward weights | — | Default Highway-Env reward (speed, collision, lane-change) |
| Evaluation episodes | — | 20–50 |

----
### Spiking-Specific Hyperparameters

The spiking neuron configuration is summarized as follows:

| Parameter | Setting | Value / Description |
|-----------|---------|---------------------|
| Neuron type | — | Binary LIF and ternary LIF neurons (asymmetric thresholds) |
| Usage across modules | — | Binary LIF used in feature extraction and decision layers; ternary LIF used in cross-attention fusion |
| Membrane time constant | tau_m | 2 |
| Positive spike threshold | Vth⁺ | 1.0 |
| Negative spike threshold | Vth⁻ | −4 |
| Reset mechanism | Vreset | Subtractive reset (V ← V − Vth±) |
| Output spike representation | — | Binary {0, +1} and ternary {−1, 0, +1} |
| Surrogate gradient type | — | Arctangent |
| Simulation time window | Ts | 5 time steps |


