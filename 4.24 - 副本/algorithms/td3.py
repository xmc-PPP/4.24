"""
TD3 (Twin Delayed Deep Deterministic Policy Gradient) 算法实现
适用于混合动作空间环境的连续动作控制

核心特点:
1. 连续动作空间适配: 将混合动作 [discrete_mode, psh_power, bess1, bess2]
   转为纯连续4维动作 [mode_val, psh_power_raw, bess1_raw, bess2_raw]
   通过 decode_action() 映射回环境所需格式
2. 确定性Actor策略: 直接输出确定性动作 (非随机策略)
3. 双Q网络 (Twin Q-Networks): 缓解Q值过估计
4. 目标策略平滑 (Target Policy Smoothing): 对目标动作添加裁剪噪声
5. 延迟策略更新 (Delayed Policy Updates): 每policy_freq次critic更新更新一次actor
6. Soft Update目标网络

参考: Fujimoto et al. "Addressing Function Approximation Error in Actor-Critic Methods" (ICML 2018)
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
    TD3 Actor网络 - 确定性策略
    
    输入状态，直接输出确定性连续动作，范围 [-1, 1] (通过tanh)
    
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
        
        # 输出层 (无激活函数，后续用tanh)
        layers.append(nn.Linear(prev_dim, action_dim))
        
        self.net = nn.Sequential(*layers)
        
        # 初始化参数
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.constant_(m.bias, 0)
        
        # 输出层使用较小初始化
        nn.init.uniform_(self.net[-1].weight, -3e-3, 3e-3)
        nn.init.constant_(self.net[-1].bias, 0)
    
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        前向传播 - 输出确定性动作 (tanh squashed)
        
        Args:
            state: 状态张量 [batch_size, state_dim]
        
        Returns:
            action: 连续动作 [batch_size, action_dim]，范围 [-1, 1]
        """
        return torch.tanh(self.net(state))
    
    def get_action(self, state: torch.Tensor, explore_noise: float = 0.0) -> torch.Tensor:
        """
        获取动作 - 用于环境交互，可添加探索噪声
        
        Args:
            state: 状态张量 [batch_size, state_dim]
            explore_noise: 探索噪声标准差，0表示确定性策略
        
        Returns:
            action: 连续动作 [batch_size, action_dim]，范围 [-1, 1]
        """
        action = self.forward(state)
        
        if explore_noise > 0:
            # 添加高斯探索噪声
            noise = torch.randn_like(action) * explore_noise
            action = action + noise
            # 裁剪到 [-1, 1]
            action = torch.clamp(action, -1.0, 1.0)
        
        return action
    
    def get_action_noise(self, state: torch.Tensor, policy_noise: float = 0.2,
                         noise_clip: float = 0.5) -> torch.Tensor:
        """
        获取带策略噪声的动作 - 用于目标网络动作平滑
        
        TD3目标策略平滑: a'(s') + clip(epsilon, -c, c)
        
        Args:
            state: 状态张量 [batch_size, state_dim]
            policy_noise: 策略噪声标准差
            noise_clip: 噪声裁剪范围
        
        Returns:
            smoothed_action: 平滑后的动作 [batch_size, action_dim]，范围 [-1, 1]
        """
        action = self.forward(state)
        
        # 添加策略噪声用于平滑
        noise = torch.randn_like(action) * policy_noise
        noise = torch.clamp(noise, -noise_clip, noise_clip)
        action = action + noise
        # 裁剪到 [-1, 1]
        action = torch.clamp(action, -1.0, 1.0)
        
        return action


class CriticTwin(nn.Module):
    """
    TD3双Q网络 (Twin Q-Networks)
    
    同时维护两个独立的Q网络用于缓解Q值过估计问题
    TD3使用min(Q1, Q2)作为目标Q值
    """
    
    def __init__(self, state_dim: int, action_dim: int, hidden_dims: List[int] = [256, 256]):
        super(CriticTwin, self).__init__()
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        
        # 构建两个独立的Q网络
        self.q1_net = self._build_q_net(state_dim, action_dim, hidden_dims)
        self.q2_net = self._build_q_net(state_dim, action_dim, hidden_dims)
    
    def _build_q_net(self, state_dim: int, action_dim: int, hidden_dims: List[int]) -> nn.Module:
        """构建单个Q网络，输入为state和action的拼接"""
        layers = []
        prev_dim = state_dim + action_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.LayerNorm(hidden_dim))
            layers.append(nn.ReLU())
            prev_dim = hidden_dim
        layers.append(nn.Linear(prev_dim, 1))
        
        net = nn.Sequential(*layers)
        
        # 初始化
        for m in net.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.constant_(m.bias, 0)
        nn.init.uniform_(net[-1].weight, -3e-3, 3e-3)
        nn.init.constant_(net[-1].bias, 0)
        
        return net
    
    def get_q1_q2(self, state: torch.Tensor, action: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        同时输出两个Q值
        
        Args:
            state: 状态张量 [batch_size, state_dim]
            action: 动作张量 [batch_size, action_dim]
        
        Returns:
            q1, q2: 两个Q网络的输出值 [batch_size, 1]
        """
        sa = torch.cat([state, action], dim=-1)
        q1 = self.q1_net(sa)
        q2 = self.q2_net(sa)
        return q1, q2
    
    def get_q1(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """获取Q1值 (用于Actor更新时)"""
        sa = torch.cat([state, action], dim=-1)
        return self.q1_net(sa)


class ReplayBuffer:
    """
    TD3经验回放缓冲区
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


class TD3Agent:
    """
    TD3 (Twin Delayed Deep Deterministic Policy Gradient) 智能体
    
    特点:
    - Off-policy确定性Actor-Critic算法
    - 双Q网络减少过估计 (Clipped Double Q-Learning)
    - 目标策略平滑 (Target Policy Smoothing)
    - 延迟策略更新 (Delayed Policy Updates)
    - 目标网络软更新
    - 适用于连续动作空间
    
    关键超参数:
    - lr_actor: Actor学习率 (3e-4)
    - lr_critic: Critic学习率 (3e-4)
    - gamma: 折扣因子 (0.99)
    - tau: 目标网络软更新系数 (0.005)
    - policy_noise: 目标策略平滑噪声 (0.2)
    - noise_clip: 噪声裁剪范围 (0.5)
    - policy_freq: Actor延迟更新频率 (每2次Critic更新更新1次Actor)
    - explore_noise: 探索噪声 (0.1)
    """
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int = 4,
        lr_actor: float = 3e-4,
        lr_critic: float = 3e-4,
        gamma: float = 0.99,
        tau: float = 0.005,
        policy_noise: float = 0.2,
        noise_clip: float = 0.5,
        policy_freq: int = 2,
        explore_noise: float = 0.1,
        hidden_dims: List[int] = [256, 256],
        buffer_size: int = 100000,
        batch_size: int = 64,
        device: str = 'cpu'
    ):
        """
        初始化TD3智能体
        
        Args:
            state_dim: 状态维度 (48)
            action_dim: 连续动作维度 (4)
            lr_actor: Actor学习率
            lr_critic: Critic学习率
            gamma: 折扣因子
            tau: 目标网络软更新系数
            policy_noise: 目标策略平滑噪声标准差
            noise_clip: 目标策略噪声裁剪范围
            policy_freq: Actor延迟更新频率 (每隔多少次Critic更新更新一次Actor)
            explore_noise: 环境探索噪声标准差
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
        self.policy_noise = policy_noise
        self.noise_clip = noise_clip
        self.policy_freq = policy_freq
        self.explore_noise = explore_noise
        self.device = device
        
        # ==================== 创建网络 ====================
        # Actor主网络
        self.actor = Actor(state_dim, action_dim, hidden_dims).to(device)
        # Actor目标网络
        self.actor_target = Actor(state_dim, action_dim, hidden_dims).to(device)
        
        # Critic主网络 (双Q)
        self.critic = CriticTwin(state_dim, action_dim, hidden_dims).to(device)
        # Critic目标网络 (双Q)
        self.critic_target = CriticTwin(state_dim, action_dim, hidden_dims).to(device)
        
        # 目标网络初始化为与主网络相同参数
        self.actor_target.load_state_dict(self.actor.state_dict())
        self.critic_target.load_state_dict(self.critic.state_dict())
        
        # ==================== 优化器 ====================
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=lr_actor, eps=1e-5)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=lr_critic, eps=1e-5)
        
        # ==================== 回放缓冲区 ====================
        self.replay_buffer = ReplayBuffer(state_dim, action_dim, max_size=buffer_size)
        
        # ==================== 训练记录 ====================
        self.total_updates = 0  # 总更新次数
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
            if deterministic:
                # 确定性策略: 不添加噪声
                action = self.actor(state_tensor)
            else:
                # 探索模式: 添加探索噪声
                action = self.actor.get_action(state_tensor, explore_noise=self.explore_noise)
        
        return action.detach().cpu().numpy()[0]
    
    def update(self, batch_size: int = 64, policy_noise: float = None,
               noise_clip: float = None, policy_freq: int = None) -> Dict[str, float]:
        """
        更新网络 - 从回放缓冲区采样并训练
        
        TD3更新流程:
        1. 从回放缓冲区采样一批经验
        2. 目标动作平滑: a'(s') + clip(noise, -noise_clip, noise_clip)
        3. Critic更新: MSE(Q1, y) + MSE(Q2, y), y = r + gamma * min(Q1', Q2')
        4. Actor延迟更新: 每policy_freq次critic更新更新一次actor
        5. Soft update target网络
        
        Args:
            batch_size: 批次大小
            policy_noise: 目标策略平滑噪声 (默认使用self.policy_noise)
            noise_clip: 噪声裁剪范围 (默认使用self.noise_clip)
            policy_freq: Actor延迟更新频率 (默认使用self.policy_freq)
        
        Returns:
            损失字典，包含actor_loss, critic_loss, total_updates
        """
        # 使用默认参数
        if policy_noise is None:
            policy_noise = self.policy_noise
        if noise_clip is None:
            noise_clip = self.noise_clip
        if policy_freq is None:
            policy_freq = self.policy_freq
        
        # 检查缓冲区是否有足够数据
        if len(self.replay_buffer) < batch_size:
            return {'actor_loss': 0.0, 'critic_loss': 0.0, 'total_updates': self.total_updates}
        
        # 从回放缓冲区采样
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(batch_size)
        
        # 转为tensor
        states_tensor = torch.FloatTensor(states).to(self.device)
        actions_tensor = torch.FloatTensor(actions).to(self.device)
        rewards_tensor = torch.FloatTensor(rewards).to(self.device)
        next_states_tensor = torch.FloatTensor(next_states).to(self.device)
        dones_tensor = torch.FloatTensor(dones).to(self.device)
        
        # ==================== Critic 更新 ====================
        with torch.no_grad():
            # TD3目标策略平滑: 
            # pi_target(s') + clip(epsilon, -noise_clip, noise_clip)
            next_actions = self.actor_target.get_action_noise(
                next_states_tensor,
                policy_noise=policy_noise,
                noise_clip=noise_clip
            )
            
            # 计算目标Q值: min(Q1'(s', a'), Q2'(s', a'))
            q1_target, q2_target = self.critic_target.get_q1_q2(next_states_tensor, next_actions)
            q_target_min = torch.min(q1_target, q2_target)
            
            # Bellman目标: y = r + gamma * (1 - done) * min(Q1', Q2')
            q_target = rewards_tensor + (1 - dones_tensor) * self.gamma * q_target_min
            
            # 裁剪目标Q值防止爆炸
            q_target = torch.clamp(q_target, min=-100, max=100)
        
        # 计算当前Q值
        q1_current, q2_current = self.critic.get_q1_q2(states_tensor, actions_tensor)
        
        # Critic损失: MSE(Q1, y) + MSE(Q2, y)
        critic_loss = F.mse_loss(q1_current, q_target) + F.mse_loss(q2_current, q_target)
        
        # 检查NaN
        if torch.isnan(critic_loss):
            return {'actor_loss': 0.0, 'critic_loss': 0.0, 'total_updates': self.total_updates}
        
        # 更新Critic
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        
        # 梯度裁剪
        nn.utils.clip_grad_norm_(self.critic.parameters(), max_norm=10.0)
        
        self.critic_optimizer.step()
        
        actor_loss = torch.tensor(0.0)
        
        # ==================== Actor 延迟更新 ====================
        # 每policy_freq次critic更新更新一次actor
        if self.total_updates % policy_freq == 0:
            # Actor损失: -E[Q1(s, pi(s))]
            # 使用Q1来评估actor的动作
            actor_actions = self.actor(states_tensor)
            q1_actor = self.critic.get_q1(states_tensor, actor_actions)
            actor_loss = -q1_actor.mean()
            
            # 检查NaN
            if not torch.isnan(actor_loss):
                # 更新Actor
                self.actor_optimizer.zero_grad()
                actor_loss.backward()
                
                # 梯度裁剪
                nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=10.0)
                
                self.actor_optimizer.step()
                
                # ==================== Soft Update Target网络 ====================
                # 软更新Actor目标网络
                self._soft_update_target(self.actor, self.actor_target)
                # 软更新Critic目标网络
                self._soft_update_target(self.critic, self.critic_target)
        
        self.total_updates += 1
        
        # 记录损失
        actor_loss_item = actor_loss.item() if isinstance(actor_loss, torch.Tensor) else 0.0
        critic_loss_item = critic_loss.item()
        
        self.actor_losses.append(actor_loss_item)
        self.critic_losses.append(critic_loss_item)
        
        return {
            'actor_loss': actor_loss_item,
            'critic_loss': critic_loss_item,
            'total_updates': self.total_updates
        }
    
    def _soft_update_target(self, source_net: nn.Module, target_net: nn.Module):
        """
        软更新目标网络
        
        theta_target = tau * theta_source + (1 - tau) * theta_target
        
        Args:
            source_net: 源网络 (主网络)
            target_net: 目标网络
        """
        for param, target_param in zip(source_net.parameters(), target_net.parameters()):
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
        self.actor_losses = checkpoint.get('actor_losses', [])
        self.critic_losses = checkpoint.get('critic_losses', [])
