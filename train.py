"""
Balatro RL - Training Script with Stable-Baselines3
====================================================
This script trains a MaskablePPO agent on the Balatro environment using
parallel environments and action masking for improved learning.

Usage:
    python train.py
    python train.py eval [model_path]
    python train.py plot

Features:
    - MaskablePPO with action masking (sb3-contrib)
    - Dense reward shaping for better signal
    - Parallel training with SubprocVecEnv
    - Custom DetailedLoggerCallback for ante/length/reward tracking
    - Dashboard visualization with 3 subplots
    - Automatic checkpoint saving every 100k steps
"""

import os
import sys
import csv
import signal
import multiprocessing
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch

# GPU optimizations for faster training on modern GPUs
if torch.cuda.is_available():
    # Enable TF32 for faster matrix operations on Ampere and newer GPUs
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    # Enable cuDNN benchmark mode for consistent input sizes
    torch.backends.cudnn.benchmark = True
    print(f"GPU optimizations enabled for {torch.cuda.get_device_name(0)}")

from sb3_contrib import MaskablePPO
from sb3_contrib.common.wrappers import ActionMasker
from sb3_contrib.common.maskable.utils import get_action_masks
from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback, BaseCallback
from stable_baselines3.common.results_plotter import load_results, ts2xy

from balatro_env import BalatroEnv

# Configuration paths
LOG_DIR = "./logs/"
MODEL_DIR = "./models/"
GRAPH_PATH = "./logs/training_graph.png"
DASHBOARD_PATH = "./logs/training_dashboard.png"
TRAINING_LOG_PATH = "./logs/training_log.csv"

# Hyperparameters (optimized for stable training)
TOTAL_TIMESTEPS = 10_000_000  # Total training steps
N_STEPS = 2048                # Steps per environment before update
BATCH_SIZE = 256              # Minibatch size for gradient updates
ENT_COEF = 0.02               # Entropy coefficient for exploration
LEARNING_RATE = 0.0001        # Learning rate
GAMMA = 0.995                 # Discount factor for future rewards
GAE_LAMBDA = 0.95             # GAE lambda for advantage estimation
CHECKPOINT_FREQ = 1_000_000   # Steps between checkpoint saves

# Number of parallel environments for data collection
N_ENVS = 8


def mask_fn(env):
    """
    Returns the action mask from the environment.
    
    This function unwraps any wrapper layers (Monitor, ActionMasker) to access
    the base BalatroEnv and retrieve valid action masks for MaskablePPO.
    
    Args:
        env: The environment, possibly wrapped in Monitor or other wrappers.
    
    Returns:
        np.ndarray: Binary mask where 1 indicates valid actions.
    """
    base_env = env
    while hasattr(base_env, 'env'):
        base_env = base_env.env
    return base_env.action_masks()


def make_env(rank: int, log_dir: str, seed: int = 0):
    """
    Factory function to create a monitored environment instance.
    Each environment runs in its own subprocess.
    
    Args:
        rank: Unique identifier for this environment
        log_dir: Directory for Monitor logs
        seed: Random seed for reproducibility
    
    Returns:
        A function that creates the environment
    """
    def _init():
        env = BalatroEnv(deck_type="Red Deck")
        env.reset(seed=seed + rank)
        # Monitor wrapper for CSV logging (must be before ActionMasker)
        env = Monitor(env, os.path.join(log_dir, f"env_{rank}"))
        # ActionMasker wrapper for MaskablePPO (must be outermost)
        env = ActionMasker(env, mask_fn)
        return env
    return _init


def plot_learning_curve(log_dir: str, save_path: str):
    """
    Plot and save the learning curve from training logs.
    
    Args:
        log_dir: Directory containing Monitor CSV files
        save_path: Path to save the graph image
    """
    try:
        # Load results from all monitor files
        x, y = ts2xy(load_results(log_dir), 'timesteps')
        
        if len(x) == 0:
            print("No training data found for plotting.")
            return
        
        # Create figure
        fig, ax = plt.subplots(figsize=(12, 6))
        
        # Plot raw rewards (semi-transparent)
        ax.plot(x, y, alpha=0.3, color='blue', label='Episode Reward')
        
        # Plot smoothed rewards (moving average)
        window_size = min(100, len(y) // 10) if len(y) > 10 else 1
        if window_size > 1:
            smoothed = np.convolve(y, np.ones(window_size)/window_size, mode='valid')
            smoothed_x = x[window_size-1:]
            ax.plot(smoothed_x, smoothed, color='red', linewidth=2, 
                   label=f'Smoothed (window={window_size})')
        
        ax.set_xlabel('Timesteps', fontsize=12)
        ax.set_ylabel('Episode Reward', fontsize=12)
        ax.set_title('Balatro RL - PPO Training Curve', fontsize=14)
        ax.legend(loc='upper left')
        ax.grid(True, alpha=0.3)
        
        # Add statistics text
        stats_text = f'Episodes: {len(y)}\nMean Reward: {np.mean(y):.2f}\nMax Reward: {np.max(y):.2f}'
        ax.text(0.98, 0.02, stats_text, transform=ax.transAxes, fontsize=10,
                verticalalignment='bottom', horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.close()
        
        print(f"\nLearning curve saved to: {save_path}")
        print(f"   Total Episodes: {len(y)}")
        print(f"   Mean Reward: {np.mean(y):.2f}")
        print(f"   Max Reward: {np.max(y):.2f}")
        print(f"   Min Reward: {np.min(y):.2f}")
        
    except Exception as e:
        print(f"Error plotting learning curve: {e}")


class TrainingCallback(BaseCallback):
    """
    Custom callback for logging training progress.
    """
    def __init__(self, check_freq: int = 10000, verbose: int = 1):
        super().__init__(verbose)
        self.check_freq = check_freq
        self.best_mean_reward = -np.inf
        
    def _on_step(self) -> bool:
        if self.n_calls % self.check_freq == 0:
            # Get episode statistics if available
            if len(self.model.ep_info_buffer) > 0:
                mean_reward = np.mean([ep['r'] for ep in self.model.ep_info_buffer])
                mean_length = np.mean([ep['l'] for ep in self.model.ep_info_buffer])
                
                if mean_reward > self.best_mean_reward:
                    self.best_mean_reward = mean_reward
                    
                print(f"\n[Step {self.num_timesteps:,}] "
                      f"Mean Reward: {mean_reward:.2f} | "
                      f"Mean Length: {mean_length:.0f} | "
                      f"Best: {self.best_mean_reward:.2f}")
        return True


class DetailedLoggerCallback(BaseCallback):
    """
    Custom callback that logs detailed episode information to CSV.
    Tracks: episode number, timestep, reward, length, ante reached, win status.
    
    This is critical for analyzing agent progress and identifying issues
    like infinite loops (high length, low ante).
    """
    
    def __init__(self, log_path: str = TRAINING_LOG_PATH, verbose: int = 0):
        super().__init__(verbose)
        self.log_path = log_path
        self.episode_count = 0
        
        # Statistics tracking
        self.recent_antes = []
        self.recent_rewards = []
        self.recent_lengths = []
        
        # Initialize CSV file with headers
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        with open(self.log_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                'episode', 'timestep', 'reward', 'length', 'ante', 
                'win', 'timeout', 'score', 'money', 'jokers'
            ])
    
    def _on_step(self) -> bool:
        """
        Called at every step. Checks for episode completion and logs data.
        """
        # Check all environments for completed episodes
        infos = self.locals.get('infos', [])
        dones = self.locals.get('dones', [])
        
        for i, (info, done) in enumerate(zip(infos, dones)):
            if done and 'ante' in info:
                self.episode_count += 1
                
                # Extract episode data from info dict
                ante = info.get('ante', 1)
                ep_length = info.get('episode_length', 0)
                win = info.get('win', False)
                timeout = info.get('timeout', False)
                score = info.get('score', 0)
                money = info.get('money', 0)
                jokers = info.get('jokers', 0)
                
                # Get episode reward from monitor wrapper
                ep_reward = info.get('episode', {}).get('r', 0)
                if ep_reward == 0 and 'episode' not in info:
                    # Fallback if monitor didn't capture
                    ep_reward = self.locals.get('rewards', [0])[i]
                
                # Track for statistics
                self.recent_antes.append(ante)
                self.recent_rewards.append(ep_reward)
                self.recent_lengths.append(ep_length)
                
                # Write to CSV
                with open(self.log_path, 'a', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow([
                        self.episode_count,
                        self.num_timesteps,
                        ep_reward,
                        ep_length,
                        ante,
                        1 if win else 0,
                        1 if timeout else 0,
                        score,
                        money,
                        jokers
                    ])
                
                # Print periodic statistics (every 50 episodes)
                if self.episode_count % 50 == 0:
                    self._print_stats()
        
        return True
    
    def _print_stats(self):
        """Print running statistics."""
        n = min(50, len(self.recent_antes))
        if n == 0:
            return
        
        avg_ante = np.mean(self.recent_antes[-n:])
        max_ante = max(self.recent_antes[-n:])
        avg_reward = np.mean(self.recent_rewards[-n:])
        avg_length = np.mean(self.recent_lengths[-n:])
        timeout_rate = sum(1 for l in self.recent_lengths[-n:] if l >= 1000) / n * 100
        
        print(f"\n{'='*60}")
        print(f"Episode {self.episode_count} | Step {self.num_timesteps:,}")
        print(f"{'='*60}")
        print(f"  Avg Reward (last {n}):  {avg_reward:.2f}")
        print(f"  Avg Length (last {n}):  {avg_length:.0f}")
        print(f"  Avg Ante (last {n}):    {avg_ante:.2f}")
        print(f"  Max Ante (last {n}):    {max_ante}")
        print(f"  Timeout Rate:           {timeout_rate:.1f}%")
        print(f"{'='*60}\n")


def plot_results(log_path: str = TRAINING_LOG_PATH, save_path: str = DASHBOARD_PATH):
    """
    Creates a 3-subplot dashboard from training logs:
    1. Episode Reward over time
    2. Episode Length over time
    3. Max Ante Reached over time
    
    Uses rolling mean for smoothing.
    """
    if not os.path.exists(log_path):
        print(f"Log file not found: {log_path}")
        return
    
    # Read CSV data
    df = pd.read_csv(log_path)
    
    if len(df) < 5:
        print("Not enough data to plot (need at least 5 episodes)")
        return
    
    # Calculate rolling means (window = 50 or 10% of data)
    window = min(50, max(5, len(df) // 10))
    
    df['reward_smooth'] = df['reward'].rolling(window=window, min_periods=1).mean()
    df['length_smooth'] = df['length'].rolling(window=window, min_periods=1).mean()
    df['ante_smooth'] = df['ante'].rolling(window=window, min_periods=1).mean()
    
    # Create figure with 3 subplots
    fig, axes = plt.subplots(3, 1, figsize=(14, 12), sharex=True)
    fig.suptitle('Balatro RL Training Dashboard', fontsize=16, fontweight='bold')
    
    # --- Subplot 1: Episode Reward ---
    ax1 = axes[0]
    ax1.plot(df['episode'], df['reward'], alpha=0.3, color='blue', label='Raw')
    ax1.plot(df['episode'], df['reward_smooth'], color='blue', linewidth=2, 
             label=f'Rolling Mean (w={window})')
    ax1.axhline(y=0, color='gray', linestyle='--', alpha=0.5)
    ax1.set_ylabel('Episode Reward', fontsize=12)
    ax1.set_title('Reward Progression', fontsize=12)
    ax1.legend(loc='upper left')
    ax1.grid(True, alpha=0.3)
    
    # Add statistics box
    stats1 = f"Mean: {df['reward'].mean():.2f}\nMax: {df['reward'].max():.2f}"
    ax1.text(0.98, 0.95, stats1, transform=ax1.transAxes, fontsize=9,
             verticalalignment='top', horizontalalignment='right',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # --- Subplot 2: Episode Length ---
    ax2 = axes[1]
    ax2.plot(df['episode'], df['length'], alpha=0.3, color='green', label='Raw')
    ax2.plot(df['episode'], df['length_smooth'], color='green', linewidth=2,
             label=f'Rolling Mean (w={window})')
    ax2.axhline(y=1000, color='red', linestyle='--', alpha=0.7, label='Timeout Limit')
    ax2.set_ylabel('Episode Length (steps)', fontsize=12)
    ax2.set_title('Episode Length (Lower = Faster Games)', fontsize=12)
    ax2.legend(loc='upper right')
    ax2.grid(True, alpha=0.3)
    
    # Timeout percentage
    timeout_pct = (df['length'] >= 1000).mean() * 100
    stats2 = f"Mean: {df['length'].mean():.0f}\nTimeout: {timeout_pct:.1f}%"
    ax2.text(0.98, 0.95, stats2, transform=ax2.transAxes, fontsize=9,
             verticalalignment='top', horizontalalignment='right',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # --- Subplot 3: Ante Reached ---
    ax3 = axes[2]
    ax3.plot(df['episode'], df['ante'], alpha=0.3, color='orange', label='Raw')
    ax3.plot(df['episode'], df['ante_smooth'], color='orange', linewidth=2,
             label=f'Rolling Mean (w={window})')
    ax3.axhline(y=8, color='gold', linestyle='--', alpha=0.7, linewidth=2, 
                label='Win Condition (Ante 8)')
    ax3.set_ylabel('Ante Reached', fontsize=12)
    ax3.set_xlabel('Episode', fontsize=12)
    ax3.set_title('Ante Progression', fontsize=12)
    ax3.legend(loc='upper left')
    ax3.grid(True, alpha=0.3)
    ax3.set_ylim(0, max(10, df['ante'].max() + 1))
    
    # Win rate and max ante
    win_rate = df['win'].mean() * 100
    stats3 = f"Max: {df['ante'].max()}\nMean: {df['ante'].mean():.2f}\nWin Rate: {win_rate:.1f}%"
    ax3.text(0.98, 0.95, stats3, transform=ax3.transAxes, fontsize=9,
             verticalalignment='top', horizontalalignment='right',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # Adjust layout and save
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"\nDashboard saved to: {save_path}")
    print(f"{'='*50}")
    print(f"TRAINING SUMMARY")
    print(f"{'='*50}")
    print(f"  Total Episodes:    {len(df)}")
    print(f"  Total Timesteps:   {df['timestep'].max():,}")
    print(f"  Mean Reward:       {df['reward'].mean():.2f}")
    print(f"  Max Reward:        {df['reward'].max():.2f}")
    print(f"  Mean Length:       {df['length'].mean():.0f}")
    print(f"  Mean Ante:         {df['ante'].mean():.2f}")
    print(f"  Max Ante:          {df['ante'].max()}")
    print(f"  Mean Score:        {df['score'].mean():.0f}")
    print(f"  Max Score:         {df['score'].max()}")
    print(f"  Win Rate:          {win_rate:.2f}%")
    print(f"  Timeout Rate:      {timeout_pct:.2f}%")
    print(f"{'='*50}")


def train():
    """
    Main training function.
    
    Sets up parallel environments using SubprocVecEnv and trains a MaskablePPO
    agent with action masking. Includes callbacks for checkpointing and logging.
    
    Returns:
        MaskablePPO: The trained model.
    """
    print("=" * 60)
    print("BALATRO RL - MaskablePPO Training")
    print("=" * 60)
    
    # Create directories
    os.makedirs(LOG_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)
    
    print(f"\nLog Directory: {LOG_DIR}")
    print(f"Model Directory: {MODEL_DIR}")
    print(f"Parallel Environments: {N_ENVS}")
    print(f"Total Timesteps: {TOTAL_TIMESTEPS:,}")
    print(f"Checkpoint Frequency: {CHECKPOINT_FREQ:,}")
    
    # Create vectorized environment with subprocesses
    print(f"\nCreating {N_ENVS} parallel environments...")
    env = SubprocVecEnv([make_env(i, LOG_DIR) for i in range(N_ENVS)])
    
    # Print observation space info
    print(f"\nObservation Space:")
    for key, space in env.observation_space.spaces.items():
        print(f"   {key}: {space.shape} ({space.dtype})")
    print(f"Action Space: {env.action_space}")
    
    # Check for existing model to continue training
    CONTINUE_FROM_MODEL = "./models/balatro_ppo_final.zip"
    
    if os.path.exists(CONTINUE_FROM_MODEL):
        print(f"\nLoading existing model from {CONTINUE_FROM_MODEL}...")
        model = MaskablePPO.load(
            CONTINUE_FROM_MODEL,
            env=env,
            device="auto",
            # Update hyperparameters for continued training
            learning_rate=LEARNING_RATE,
            ent_coef=ENT_COEF,
            gamma=GAMMA,
            tensorboard_log=os.path.join(LOG_DIR, "tensorboard/")
        )
        print("Model loaded. Continuing training...")
    else:
        # Create new MaskablePPO model
        print(f"\nCreating new MaskablePPO model with action masking...")
        model = MaskablePPO(
            policy="MultiInputPolicy",
            env=env,
            n_steps=N_STEPS,
            batch_size=BATCH_SIZE,
            ent_coef=ENT_COEF,
            learning_rate=LEARNING_RATE,
            gamma=GAMMA,
            gae_lambda=GAE_LAMBDA,
            verbose=1,
            tensorboard_log=os.path.join(LOG_DIR, "tensorboard/"),
            device="auto"  # Use GPU if available
        )
    
    print(f"\nHyperparameters:")
    print(f"   n_steps: {N_STEPS}")
    print(f"   batch_size: {BATCH_SIZE}")
    print(f"   ent_coef: {ENT_COEF}")
    print(f"   learning_rate: {LEARNING_RATE}")
    print(f"   gamma: {GAMMA}")
    print(f"   gae_lambda: {GAE_LAMBDA}")
    print(f"   action_masking: enabled")
    
    # Setup callbacks
    checkpoint_callback = CheckpointCallback(
        save_freq=CHECKPOINT_FREQ // N_ENVS,  # Divided by N_ENVS because it counts per env
        save_path=MODEL_DIR,
        name_prefix="balatro_ppo",
        save_replay_buffer=False,
        save_vecnormalize=False
    )
    
    training_callback = TrainingCallback(check_freq=10000)
    detailed_logger = DetailedLoggerCallback(log_path=TRAINING_LOG_PATH)
    
    # Handle graceful shutdown
    training_interrupted = False
    
    def signal_handler(signum, frame):
        nonlocal training_interrupted
        print("\n\nTraining interrupted by user (Ctrl+C)")
        training_interrupted = True
    
    original_handler = signal.signal(signal.SIGINT, signal_handler)
    
    # Start training
    print("\n" + "=" * 60)
    print("Starting Training...")
    print("   Press Ctrl+C to stop and save")
    print("=" * 60 + "\n")
    
    start_time = datetime.now()
    
    try:
        model.learn(
            total_timesteps=TOTAL_TIMESTEPS,
            callback=[checkpoint_callback, training_callback, detailed_logger],
            progress_bar=True
        )
    except KeyboardInterrupt:
        print("\nTraining stopped by user")
    finally:
        # Restore original signal handler
        signal.signal(signal.SIGINT, original_handler)
    
    # Calculate training time
    end_time = datetime.now()
    training_time = end_time - start_time
    
    print("\n" + "=" * 60)
    print("Training Complete")
    print("=" * 60)
    print(f"Training Time: {training_time}")
    print(f"Total Steps: {model.num_timesteps:,}")
    
    # Save final model
    final_model_path = os.path.join(MODEL_DIR, "balatro_ppo_final")
    model.save(final_model_path)
    print(f"Final model saved to: {final_model_path}.zip")
    
    # Close environments
    env.close()
    
    # Plot learning curve
    print("\nGenerating learning curve...")
    plot_learning_curve(LOG_DIR, GRAPH_PATH)
    
    # Plot detailed dashboard
    print("\nGenerating training dashboard...")
    plot_results(TRAINING_LOG_PATH, DASHBOARD_PATH)
    
    return model


def evaluate(model_path: str = None, n_episodes: int = 10):
    """
    Evaluate a trained model with action masking.
    
    Runs the trained agent for a specified number of episodes and reports
    performance metrics including win rate, mean reward, and ante reached.
    
    Args:
        model_path: Path to the saved model file (without .zip extension).
                   If None, uses the default final model path.
        n_episodes: Number of evaluation episodes to run.
    
    Returns:
        None. Prints evaluation results to console.
    """
    if model_path is None:
        model_path = os.path.join(MODEL_DIR, "balatro_ppo_final")
    
    print(f"\nEvaluating model: {model_path}")
    
    # Load model (MaskablePPO)
    model = MaskablePPO.load(model_path)
    
    # Create evaluation environment
    env = BalatroEnv(deck_type="Red Deck")
    
    total_rewards = []
    total_steps = []
    max_antes = []
    wins = 0
    
    for episode in range(n_episodes):
        obs, _ = env.reset()
        done = False
        episode_reward = 0
        steps = 0
        
        while not done:
            # Get action mask from observation
            action_mask = obs.get("action_mask", None)
            action, _ = model.predict(obs, deterministic=True, action_masks=action_mask)
            obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            episode_reward += reward
            steps += 1
            
            if steps > 5000:  # Safety limit
                break
        
        total_rewards.append(episode_reward)
        total_steps.append(steps)
        max_antes.append(env.ante)
        
        if env.ante > 8:
            wins += 1
        
        print(f"  Episode {episode + 1}: Reward={episode_reward:.2f}, "
              f"Steps={steps}, Ante={env.ante}, "
              f"Result={'WIN' if env.ante > 8 else 'LOSS'}")
    
    print(f"\nEvaluation Results ({n_episodes} episodes):")
    print(f"   Mean Reward: {np.mean(total_rewards):.2f} +/- {np.std(total_rewards):.2f}")
    print(f"   Mean Steps: {np.mean(total_steps):.0f}")
    print(f"   Mean Ante: {np.mean(max_antes):.2f}")
    print(f"   Max Ante: {max(max_antes)}")
    print(f"   Win Rate: {wins/n_episodes*100:.1f}%")
    
    env.close()


# --- MAIN ---
if __name__ == "__main__":
    if len(sys.argv) > 1:
        if sys.argv[1] == "eval":
            # Evaluation mode
            model_path = sys.argv[2] if len(sys.argv) > 2 else None
            evaluate(model_path)
        elif sys.argv[1] == "plot":
            # Just plot existing logs
            plot_results(TRAINING_LOG_PATH, DASHBOARD_PATH)
        else:
            print("Usage:")
            print("  python train.py          # Start training")
            print("  python train.py eval     # Evaluate final model")
            print("  python train.py eval <path>  # Evaluate specific model")
            print("  python train.py plot     # Generate dashboard from logs")
    else:
        # Training mode
        train()
