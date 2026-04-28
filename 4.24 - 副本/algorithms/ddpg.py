"""
Deep Deterministic Policy Gradient (DDPG) 算法实现 - 适用于混合动作空间环境

核心特点:
1. 确定性策略梯度: Actor直接输出确定性动作，无需采样
2. 连续动作空间适配: 将混合动作 [discrete_mode, psh_power, bess1, bess2]
   转为纯连续4维动作 [mode_val, psh_power_raw, bess1_raw, bess2_raw]
   通过 decode_action() 映射回环境所需格式
3. 探索机制: 在确定性动作上添加高斯噪声 (Ornstein-Uhlenbeck 或简单高斯噪声)
4. 目标网络: Actor和Critic各自拥有目标网络，通过软更新保持稳定
5. Off-policy: 使用经验回放缓冲区进行采样训练

网络结构:
- Actor: state -> deterministic action (通过tanh输出范围 [-1, 1])
- Critic: (state, action) -> Q value
- Target Actor / Target Critic: 用于计算目标Q值
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from typing import Dict, List, Tuple, Optional


class Actor(nn.Module):
    """
    DDPG Actor网络 - 确定性策略
    
    输入状态，输出确定性连续动作，范围 [-1, 1] (通过tanh)
    
    输出连续4维动作:
    - mode_val: -1~1 (通过阈值映射到离散PSH模式)
    - psh_power: 0~1 (通过sigmoid映射)
    - bess1: -1~1 (通过tanh映射)
    - bess2: -1~1 (通过tanh映射)
    """
    
    def __init__(self, state_dim: int, action_dim: int, hidden_dims: List[int] = [256, 256]):
        super(Actor, self).__init__()
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        
        # 构建网络层
        layers = []
        prev_dim = state_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.LayerNorm(hidden_dim))
            layers.append(nn.ReLU())
            prev_dim = hidden_dim
        
        # 输出层
        layers.append(nn.Linear(prev_dim, action_dim))
        layers.append(nn.Tanh())  # 输出范围 [-1, 1]
        
        self.net = nn.Sequential(*layers)
        
        # 初始化参数
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.constant_(m.bias, 0)
        
        # 输出层使用较小初始化
        nn.init.uniform_(self.net[-2].weight, -3e-3, 3e-3)
        nn.init.constant_(self.net[-2].bias, 0)
    
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        前向传播 - 输出确定性动作
        
        Args:
            state: 状态张量 [batch_size, state_dim]
        
        Returns:
            action: 确定性连续动作 [batch_size, action_dim]，范围 [-1, 1]
        """
        return self.net(state)
    
    def get_action(self, state: torch.Tensor, noise: float = 0.0) -> torch.Tensor:
        """
        获取动作 - 支持添加探索噪声
        
        Args:
            state: 状态张量 [batch_size, state_dim]
            noise: 高斯噪声标准差，0表示无噪声(确定性)
        
        Returns:
            action: 连续动作 [batch_size, action_dim]，范围 [-1, 1]
        """
        deterministic_action = self.forward(state)
        
        if noise > 0:
            # 添加高斯探索噪声
            noise_tensor = torch.randn_like(deterministic_action) * noise
            action = deterministic_action + noise_tensor
            # 裁剪到 [-1, 1]
            action = torch.clamp(action, -1.0, 1.0)
            return action
        else:
            return deterministic_action


class Critic(nn.Module):
    """
    DDPG Critic网络 - 评估 (state, action) 对的Q值
    
    输入状态和动作的拼接，输出标量Q值
    """
    
    def __init__(self, state_dim: int, action_dim: int, hidden_dims: List[int] = [256, 256]):
        super(Critic, self).__init__()
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        
        # 构建Q网络: 输入 state + action
        layers = []
        prev_dim = state_dim + action_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.LayerNorm(hidden_dim))
            layers.append(nn.ReLU())
            prev_dim = hidden_dim
        
        # 输出层: Q值 (标量)
        layers.append(nn.Linear(prev_dim, 1))
        
        self.net = nn.Sequential(*layers)
        
        # 初始化参数
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.constant_(m.bias, 0)
        
        # 输出层使用较小初始化
        nn.init.uniform_(self.net[-1].weight, -3e-3, 3e-3)
        nn.init.constant_(self.net[-1].bias, 0)
    
    def forward(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """
        前向传播 - 计算Q(s, a)
        
        Args:
            state: 状态张量 [batch_size, state_dim]
            action: 动作张量 [batch_size, action_dim]
        
        Returns:
            q_value: Q值 [batch_size, 1]
        """
        sa = torch.cat([state, action], dim=-1)
        return self.net(sa)


class ReplayBuffer:
    """
    DDPG经验回放缓冲区
    存储 (state, action, reward, next_state, done) 经验元组
    """
    
    def __init__(self, state_dim: int, action_dim: int, max_size: int = 100000):
        self.max_size = max_size
        self.ptr = 0  # 写入指针
        self.size = 0  # 当前大小
        
        # 预分配内存
        self.states = np.zeros((max_size, state_dim), dtype=np.float32)
        self.actions = np.zeros((max_size, action_dim), dtype=np.float32)
        self.rewards = np.zeros((max_size, 1), dtype=np.float32)
        self.next_states = np.zeros((max_size, state_dim), dtype=np.float32)
        self.dones = np.zeros((max_size, 1), dtype=np.float32)
    
    def add(self, state, action, reward, next_state, done):
        """
        添加经验到缓冲区
        
        Args:
            state: 当前状态 [state_dim,]
            action: 连续动作 [action_dim,]
            reward: 标量奖励
            next_state: 下一状态 [state_dim,]
            done: 是否结束回合 (float)
        """
        self.states[self.ptr] = state
        self.actions[self.ptr] = action
        self.rewards[self.ptr] = reward
        self.next_states[self.ptr] = next_state
        self.dones[self.ptr] = done
        
        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)
    
    def sample(self, batch_size: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        随机采样一批经验
        
        Args:
            batch_size: 批次大小
        
        Returns:
            states, actions, rewards, next_states, dones
        """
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


class DDPGAgent:
    """
    DDPG (Deep Deterministic Policy Gradient) 智能体
    
    特点:
    - Off-policy强化学习算法
    - 确定性策略: Actor直接输出确定性动作
    - 探索: 通过在高斯噪声加到动作上实现
    - 目标网络: Actor和Critic都有目标网络，软更新
    - 适用于连续动作空间
    
    更新流程:
    1. Critic更新: MSE(Q(s,a), r + gamma * Q'(s', actor_target(s')))
    2. Actor更新: 最大化 mean(Q(s, actor(s)))
    3. 软更新目标网络
    """
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int = 4,
        lr_actor: float = 3e-4,
        lr_critic: float = 3e-4,
        gamma: float = 0.99,
        tau: float = 0.005,
        explore_noise: float = 0.1,
        hidden_dims: List[int] = [256, 256],
        buffer_size: int = 100000,
        batch_size: int = 64,
        device: str = 'cpu'
    ):
        """
        初始化DDPG智能体
        
        Args:
            state_dim: 状态维度 (48)
            action_dim: 连续动作维度 (4)
            lr_actor: Actor学习率
            lr_critic: Critic学习率
            gamma: 折扣因子
            tau: 目标网络软更新系数
            explore_noise: 探索噪声标准差 (训练时使用)
            hidden_dims: 隐藏层维度
            buffer_size: 回放缓冲区大小
            batch_size: 采样批次大小
            device: 计算设备
        """
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.tau = tau
        self.batch_size = batch_size
        self.explore_noise = explore_noise
        self.device = device
        
        # ==================== 创建网络 ====================
        # Actor网络 (策略网络)
        self.actor = Actor(state_dim, action_dim, hidden_dims).to(device)
        # Actor目标网络
        self.actor_target = Actor(state_dim, action_dim, hidden_dims).to(device)
        
        # Critic网络 (Q值网络)
        self.critic = Critic(state_dim, action_dim, hidden_dims).to(device)
        # Critic目标网络
        self.critic_target = Critic(state_dim, action_dim, hidden_dims).to(device)
        
        # 目标网络初始化为与主网络相同参数
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.critic_target.load_state_dict(self.critic.state_dict())
        
        # ==================== 优化器 ====================
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=lr_actor, eps=1e-5)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=lr_critic, eps=1e-5)
        
        # ==================== 回放缓冲区 ====================
        self.replay_buffer = ReplayBuffer(state_dim, action_dim, max_size=buffer_size)
        
        # ==================== 训练记录 ====================
        self.total_updates = 0
        self.actor_losses = []
        self.critic_losses = []
    
    def select_action(self, state: np.ndarray, deterministic: bool = False) -> np.ndarray:
        """
        选择动作
        
        Args:
            state: numpy状态数组 [state_dim,]
            deterministic: 是否使用确定性策略 (评估时True, 训练时False)
        
        Returns:
            action: numpy连续动作数组 [action_dim,]，范围 [-1, 1]
        """
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            # 训练时添加探索噪声，评估时不加
            noise = 0.0 if deterministic else self.explore_noise
            action = self.actor.get_action(state_tensor, noise=noise)
        
        return action.detach().cpu().numpy()[0]
    
    def update(self, repeat_times: int = 1) -> Dict[str, float]:
        """
        更新网络 - 从回放缓冲区采样并训练
        
        更新流程:
        1. 从回放缓冲区采样batch
        2. Critic更新: MSE(Q(s,a), r + gamma * Q'(s', actor_target(s')))
        3. Actor更新: 最大化 mean(Q(s, actor(s)))
        4. 软更新目标网络
        
        Args:
            repeat_times: 每次调用更新次数
        
        Returns:
            损失字典
        """
        if len(self.replay_buffer) < self.batch_size:
            return {'actor_loss': 0.0, 'critic_loss': 0.0}
        
        total_actor_loss = 0.0
        total_critic_loss = 0.0
        
        for _ in range(repeat_times):
            # ==================== 从回放缓冲区采样 ====================
            states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.batch_size)
            
            # 转为tensor
            states_tensor = torch.FloatTensor(states).to(self.device)
            actions_tensor = torch.FloatTensor(actions).to(self.device)
            rewards_tensor = torch.FloatTensor(rewards).to(self.device)
            next_states_tensor = torch.FloatTensor(next_states).to(self.device)
            dones_tensor = torch.FloatTensor(dones).to(self.device)
            
            # ==================== Critic 更新 ====================
            with torch.no_grad():
                # 使用目标Actor计算下一状态的确定性动作
                next_actions = self.actor_target(next_states_tensor)
                
                # 使用目标Critic计算目标Q值
                q_target = self.critic_target(next_states_tensor, next_actions)
                
                # Bellman目标: r + gamma * (1 - done) * Q'(s', a'(s'))
                q_target_value = rewards_tensor + (1 - dones_tensor) * self.gamma * q_target
                
                # 裁剪目标Q值防止爆炸
                q_target_value = torch.clamp(q_target_value, min=-100, max=100)
            
            # 当前Critic的Q值
            q_current = self.critic(states_tensor, actions_tensor)
            
            # Critic损失: MSE
            critic_loss = F.mse_loss(q_current, q_target_value)
            
            # 检查NaN
            if torch.isnan(critic_loss):
                continue
            
            # 更新Critic
            self.critic_optimizer.zero_grad()
            critic_loss.backward()
            
            # 梯度裁剪
            nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=10.0)
            
            self.critic_optimizer.step()
            
            # ==================== Actor 更新 ====================
            # 当前Actor输出的动作
            current_actions = self.actor(states_tensor)
            
            # 计算Q(s, actor(s))
            q_actor = self.critic(states_tensor, current_actions)
            
            # Actor损失: 最大化Q值，即最小化 -Q
            actor_loss = -q_actor.mean()
            
            # 检查NaN
            if torch.isnan(actor_loss):
                continue
            
            # 更新Actor
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            
            # 梯度裁剪
            nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=10.0)
            
            self.actor_optimizer.step()
            
            # ==================== 软更新目标网络 ====================
            self._soft_update_target()
            
            total_actor_loss += actor_loss.item()
            total_critic_loss += critic_loss.item()
            self.total_updates += 1
        
        # 记录损失
        avg_actor_loss = total_actor_loss / repeat_times
        avg_critic_loss = total_critic_loss / repeat_times
        
        self.actor_losses.append(avg_actor_loss)
        self.critic_losses.append(avg_critic_loss)
        
        return {
            'actor_loss': avg_actor_loss,
            'critic_loss': avg_critic_loss
        }
    
    def _soft_update_target(self):
        """
        软更新目标网络
        
        使用 Polyak averaging: theta_target = tau * theta + (1 - tau) * theta_target
        """
        # 软更新Actor目标网络
        for param, target_param in zip(self.actor.parameters(), self.actor_target.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
        
        # 软更新Critic目标网络
        for param, target_param in zip(self.critic.parameters(), self.critic_target.parameters()):
            target_param.data.copy_(self.tau * param.data + (1 - self.tau) * target_param.data)
    
    def save(self, path: str):
        """
        保存模型
        
        Args:
            path: 保存路径
        """
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)
        
        checkpoint = {
            'actor': self.actor.state_dict(),
            'actor_target': self.actor_target.state_dict(),
            'critic': self.critic.state_dict(),
            'critic_target': self.critic_target.state_dict(),
            'actor_optimizer': self.actor_optimizer.state_dict(),
            'critic_optimizer': self.critic_optimizer.state_dict(),
            'total_updates': self.total_updates,
            'actor_losses': self.actor_losses,
            'critic_losses': self.critic_losses,
        }
        
        torch.save(checkpoint, path)
    
    def load(self, path: str):
        """
        加载模型
        
        Args:
            path: 模型路径
        """
        checkpoint = torch.load(path, map_location=self.device)
        
        self.actor.load_state_dict(checkpoint['actor'])
        self.actor_target.load_state_dict(checkpoint['actor_target'])
        self.critic.load_state_dict(checkpoint['critic'])
        self.critic_target.load_state_dict(checkpoint['critic_target'])
        self.actor_optimizer.load_state_dict(checkpoint['actor_optimizer'])
        self.critic_optimizer.load_state_dict(checkpoint['critic_optimizer'])
        self.total_updates = checkpoint.get('total_updates', 0)
