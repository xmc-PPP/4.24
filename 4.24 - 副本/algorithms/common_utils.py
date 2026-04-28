"""
训练通用工具模块 - 数据导出与可视化
为所有RL算法提供统一的训练日志记录、CSV导出和可视化功能
"""

import os
import csv
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from typing import Dict, List, Optional


class TrainingLogger:
    """统一训练日志记录器"""
    
    def __init__(self, save_dir: str, algorithm_name: str):
        self.save_dir = save_dir
        self.algorithm_name = algorithm_name
        os.makedirs(save_dir, exist_ok=True)
        
        self.episode_rewards = []
        self.episode_lengths = []
        self.episode_voltage_violations = []
        self.episode_constraint_violations = []
        self.renewable_consumption_rates = []
        self.actor_losses = []
        self.critic_losses = []
        self.total_losses = []
        self.eval_rewards = []
        
        self.detailed_logs = []
        self.log_save_path = os.path.join(save_dir, f"{algorithm_name}_training_log.csv")
        self.plot_save_path = os.path.join(save_dir, f"{algorithm_name}_training_plots.png")
        
        self.best_eval_reward = -np.inf
        self.psh_action_counts = {0: 0, 1: 0, 2: 0}
    
    def log_episode(self, episode: int, reward: float, length: int, 
                    voltage_violations: int, constraint_violations: int,
                    renewable_rate: float, actor_loss: float = 0.0, 
                    critic_loss: float = 0.0, total_loss: float = 0.0,
                    eval_reward: Optional[float] = None,
                    psh_actions: Optional[Dict] = None,
                    psh_soc: Optional[Dict] = None,
                    voltage_range: Optional[tuple] = None):
        """记录一回合的训练数据"""
        self.episode_rewards.append(reward)
        self.episode_lengths.append(length)
        self.episode_voltage_violations.append(voltage_violations)
        self.episode_constraint_violations.append(constraint_violations)
        self.renewable_consumption_rates.append(renewable_rate)
        self.actor_losses.append(actor_loss)
        self.critic_losses.append(critic_loss)
        self.total_losses.append(total_loss)
        
        if eval_reward is not None:
            self.eval_rewards.append(eval_reward)
        
        log_entry = {
            'Episode': episode + 1,
            'AvgReward': round(reward, 4),
            'Length': length,
            'VoltageViolations': voltage_violations,
            'ConstraintViolations': constraint_violations,
            'RenewableRate(%)': round(renewable_rate * 100, 1),
            'ActorLoss': round(actor_loss, 6),
            'CriticLoss': round(critic_loss, 6),
            'TotalLoss': round(total_loss, 6),
            'EvalReward': round(eval_reward, 4) if eval_reward is not None else '',
        }
        
        if psh_actions:
            for k, v in psh_actions.items():
                self.psh_action_counts[k] += v
            log_entry['PSH_Pump'] = psh_actions.get(0, 0)
            log_entry['PSH_Generate'] = psh_actions.get(1, 0)
            log_entry['PSH_Stop'] = psh_actions.get(2, 0)
        
        if psh_soc:
            log_entry['PSH_UpperSOC'] = round(psh_soc.get('upper_mean', 0), 3)
            log_entry['PSH_LowerSOC'] = round(psh_soc.get('lower_mean', 0), 3)
        
        if voltage_range:
            log_entry['VoltageMin'] = round(voltage_range[0], 4)
            log_entry['VoltageMax'] = round(voltage_range[1], 4)
        
        self.detailed_logs.append(log_entry)
    
    def save_csv(self):
        """保存训练日志到CSV"""
        if not self.detailed_logs:
            return
        df = pd.DataFrame(self.detailed_logs)
        df.to_csv(self.log_save_path, index=False, encoding='utf-8-sig')
    
    def plot_training(self, save_path: Optional[str] = None):
        """绘制训练过程可视化图表"""
        if save_path is None:
            save_path = self.plot_save_path
        
        n_plots = 6
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        axes = axes.flatten()
        
        # 1. Episode Reward
        if self.episode_rewards:
            axes[0].plot(self.episode_rewards, alpha=0.5, color='blue', label='Raw')
            if len(self.episode_rewards) >= 10:
                ma10 = np.convolve(self.episode_rewards, np.ones(10)/10, mode='valid')
                axes[0].plot(range(9, len(self.episode_rewards)), ma10, 'r-', linewidth=2, label='MA(10)')
            axes[0].set_title(f'{self.algorithm_name} - Episode Reward', fontsize=12, fontweight='bold')
            axes[0].set_xlabel('Episode')
            axes[0].set_ylabel('Avg Reward')
            axes[0].legend()
            axes[0].grid(True, alpha=0.3)
        
        # 2. Eval Reward
        if self.eval_rewards:
            eval_eps = range(10, len(self.eval_rewards) * 10 + 1, 10)
            axes[1].plot(eval_eps[:len(self.eval_rewards)], self.eval_rewards, 'go-', markersize=6, linewidth=2)
            axes[1].set_title(f'{self.algorithm_name} - Eval Reward', fontsize=12, fontweight='bold')
            axes[1].set_xlabel('Episode')
            axes[1].set_ylabel('Avg Reward')
            axes[1].grid(True, alpha=0.3)
        
        # 3. Renewable Consumption Rate
        if self.renewable_consumption_rates:
            axes[2].plot(np.array(self.renewable_consumption_rates) * 100, alpha=0.6, color='green')
            if len(self.renewable_consumption_rates) >= 10:
                ma = np.convolve(self.renewable_consumption_rates, np.ones(10)/10, mode='valid')
                axes[2].plot(range(9, len(self.renewable_consumption_rates)), np.array(ma)*100, 'r-', linewidth=2)
            axes[2].set_title('Renewable Consumption Rate (%)', fontsize=12, fontweight='bold')
            axes[2].set_xlabel('Episode')
            axes[2].set_ylabel('Rate (%)')
            axes[2].grid(True, alpha=0.3)
        
        # 4. Voltage Violations
        if self.episode_voltage_violations:
            axes[3].plot(self.episode_voltage_violations, alpha=0.6, color='orange')
            if len(self.episode_voltage_violations) >= 10:
                ma = np.convolve(self.episode_voltage_violations, np.ones(10)/10, mode='valid')
                axes[3].plot(range(9, len(self.episode_voltage_violations)), ma, 'b-', linewidth=2, label='MA(10)')
            axes[3].set_title('Voltage Violations', fontsize=12, fontweight='bold')
            axes[3].set_xlabel('Episode')
            axes[3].set_ylabel('Count')
            axes[3].grid(True, alpha=0.3)
        
        # 5. Constraint Violations
        if self.episode_constraint_violations:
            axes[4].plot(self.episode_constraint_violations, alpha=0.6, color='red')
            axes[4].axhline(y=7, color='r', linestyle='--', linewidth=2, label='Target: 7')
            if len(self.episode_constraint_violations) >= 10:
                ma = np.convolve(self.episode_constraint_violations, np.ones(10)/10, mode='valid')
                axes[4].plot(range(9, len(self.episode_constraint_violations)), ma, 'b-', linewidth=2, label='MA(10)')
            axes[4].set_title('PSH Constraint Violations', fontsize=12, fontweight='bold')
            axes[4].set_xlabel('Episode')
            axes[4].set_ylabel('Count')
            axes[4].legend()
            axes[4].grid(True, alpha=0.3)
        
        # 6. Losses
        if any(l != 0 for l in self.actor_losses):
            valid_actor = [l for l in self.actor_losses if not np.isnan(l) and l != 0]
            valid_critic = [l for l in self.critic_losses if not np.isnan(l) and l != 0]
            if valid_actor:
                axes[5].plot(self.actor_losses, alpha=0.6, color='blue', label='Actor Loss')
            if valid_critic:
                axes[5].plot(self.critic_losses, alpha=0.6, color='green', label='Critic Loss')
            axes[5].set_title(f'{self.algorithm_name} - Training Loss', fontsize=12, fontweight='bold')
            axes[5].set_xlabel('Episode')
            axes[5].set_ylabel('Loss')
            axes[5].legend()
            axes[5].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
    
    def print_summary(self):
        """打印训练摘要"""
        print("\n" + "=" * 70)
        print(f"{self.algorithm_name} Training Summary")
        print("=" * 70)
        if self.episode_rewards:
            print(f"Total Episodes: {len(self.episode_rewards)}")
            valid_rewards = [r for r in self.episode_rewards if not np.isnan(r)]
            if valid_rewards:
                print(f"Avg Reward: {np.mean(valid_rewards):.4f}")
                print(f"Max Reward: {max(valid_rewards):.4f}")
                print(f"Min Reward: {min(valid_rewards):.4f}")
        if self.renewable_consumption_rates:
            print(f"Avg Renewable Rate: {np.mean(self.renewable_consumption_rates)*100:.1f}%")
        if self.eval_rewards:
            print(f"Best Eval Reward: {max(self.eval_rewards):.4f}")
        print(f"Logs saved to: {self.log_save_path}")
        print(f"Plots saved to: {self.plot_save_path}")
        print("=" * 70)


class ReplayBuffer:
    """经验回放缓冲区 (用于off-policy算法)"""
    
    def __init__(self, state_dim: int, action_dim: int, max_size: int = 100000):
        self.max_size = max_size
        self.ptr = 0
        self.size = 0
        
        self.states = np.zeros((max_size, state_dim), dtype=np.float32)
        self.actions = np.zeros((max_size, action_dim), dtype=np.float32)
        self.rewards = np.zeros((max_size, 1), dtype=np.float32)
        self.next_states = np.zeros((max_size, state_dim), dtype=np.float32)
        self.dones = np.zeros((max_size, 1), dtype=np.float32)
    
    def add(self, state, action, reward, next_state, done):
        self.states[self.ptr] = state
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.next_states[self.ptr] = next_state
        self.dones[self.ptr] = done
        
        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)
    
    def sample(self, batch_size: int):
        idx = np.random.randint(0, self.size, size=batch_size)
        return (
            self.states[idx],
            self.actions[idx],
            self.rewards[idx],
            self.next_states[idx],
            self.dones[idx]
        )
    
    def __len__(self):
        return self.size


def set_seed(seed: int = 42):
    """设置随机种子"""
    np.random.seed(seed)
    import torch
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
