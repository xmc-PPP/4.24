"""
Soft Actor-Critic (SAC) 算法实现 - 适用于混合动作空间环境

核心特点:
1. 连续动作空间适配: 将混合动作 [discrete_mode, psh_power, bess1, bess2] 
   转为纯连续4维动作 [mode_val, psh_power_raw, bess1_raw, bess2_raw]
   通过 decode_action() 映射回环境所需格式
2. 自动温度系数 alpha 调整
3. 双Q网络 + 目标网络软更新
4. 重参数化技巧 (reparameterization trick)
5. Tanh 动作挤压与 log_prob 校正
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from typing import Dict, List, Tuple, Optional


class ActorSAC(nn.Module):
    """
    SAC Actor网络 - 使用重参数化技巧输出高斯动作分布
    
    输出连续4维动作:
    - mode_val: -1~1 (通过阈值映射到离散PSH模式)
    - psh_power: 0~1 (通过sigmoid映射)
    - bess1: -1~1 (通过tanh映射)
    - bess2: -1~1 (通过tanh映射)
    """
    
    def __init__(self, state_dim: int, action_dim: int, hidden_dims: List[int] = [256, 256]):
        super(ActorSAC, self).__init__()
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        
        # 状态编码网络
        enc_layers = []
        prev_dim = state_dim
        for hidden_dim in hidden_dims:
            enc_layers.append(nn.Linear(prev_dim, hidden_dim))
            enc_layers.append(nn.LayerNorm(hidden_dim))
            enc_layers.append(nn.ReLU())
            prev_dim = hidden_dim
        self.enc_s = nn.Sequential(*enc_layers)
        
        # 动作均值解码
        self.dec_a_avg = nn.Linear(prev_dim, action_dim)
        
        # 动作log_std解码
        self.dec_a_std = nn.Linear(prev_dim, action_dim)
        
        # 初始化参数
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.constant_(m.bias, 0)
        
        # 输出层使用较小初始化
        nn.init.uniform_(self.dec_a_avg.weight, -3e-3, 3e-3)
        nn.init.uniform_(self.dec_a_std.weight, -3e-3, 3e-3)
        nn.init.constant_(self.dec_a_avg.bias, 0)
        nn.init.constant_(self.dec_a_std.bias, -1)  # 初始std较小，增加探索稳定性
    
    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        前向传播 - 输出确定性动作 (tanh squashed)
        用于评估时获取确定性策略动作
        """
        features = self.enc_s(state)
        a_avg = self.dec_a_avg(features)
        return torch.tanh(a_avg)  # 输出范围 [-1, 1]
    
    def get_action(self, state: torch.Tensor, deterministic: bool = False) -> torch.Tensor:
        """
        采样动作 - 用于环境交互
        
        Args:
            state: 状态张量 [batch_size, state_dim]
            deterministic: 是否使用确定性策略
        
        Returns:
            action: 连续动作 [batch_size, action_dim]，范围 [-1, 1]
        """
        features = self.enc_s(state)
        a_avg = self.dec_a_avg(features)
        a_std_log = self.dec_a_std(features)
        a_std = torch.exp(a_std_log).clamp(max=1.0)
        
        if deterministic:
            a_noise = torch.zeros_like(a_avg)
        else:
            a_noise = torch.randn_like(a_avg)
        
        # 重参数化采样
        action_raw = a_avg + a_std * a_noise
        action = torch.tanh(action_raw)
        
        return action
    
    def get_action_logprob(self, state: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        获取动作和对应的 log_prob - 用于SAC的策略更新
        
        使用重参数化技巧，并应用tanh校正计算log_prob
        
        Args:
            state: 状态张量 [batch_size, state_dim]
        
        Returns:
            action: 经过tanh挤压的动作 [batch_size, action_dim]
            log_prob: 校正后的log概率 [batch_size, 1]
        """
        features = self.enc_s(state)
        a_avg = self.dec_a_avg(features)
        a_std_log = self.dec_a_std(features)
        a_std = torch.exp(a_std_log).clamp(max=1.0)
        
        # 重参数化技巧: 从标准正态采样噪声
        noise = torch.randn_like(a_avg, requires_grad=True)
        
        # 采样原始动作 (未经过tanh)
        action_raw = a_avg + a_std * noise
        
        # Tanh挤压动作到 [-1, 1]
        action = torch.tanh(action_raw)
        
        # 计算 log_prob (带tanh校正)
        # log_prob of Gaussian before tanh
        log_prob = -0.5 * (((action_raw - a_avg) / (a_std + 1e-6)) ** 2 + 
                           2 * a_std_log + np.log(2 * np.pi))
        
        # Tanh校正: log|det(Jacobian)| = log(1 - tanh(x)^2) + epsilon
        # 即: sum(log(1 - action^2) + 1e-6)
        log_prob -= torch.log(1 - action.pow(2) + 1e-6)
        
        # 对动作维度求和，保留batch维度
        log_prob = log_prob.sum(dim=-1, keepdim=True)
        
        return action, log_prob


class CriticTwin(nn.Module):
    """
    SAC双Q网络 (Twin Q-Networks)
    
    同时维护两个Q网络用于缓解Q值过估计问题
    """
    
    def __init__(self, state_dim: int, action_dim: int, hidden_dims: List[int] = [256, 256]):
        super(CriticTwin, self).__init__()
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        
        # 构建两个Q网络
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
        """获取Q1值"""
        sa = torch.cat([state, action], dim=-1)
        return self.q1_net(sa)


class SACAgent:
    """
    SAC (Soft Actor-Critic) 智能体
    
    特点:
    - Off-policy强化学习算法
    - 自动温度系数 alpha 调整
    - 双Q网络减少过估计
    - 目标网络软更新
    - 适用于连续动作空间
    """
    
    def __init__(
        self,
        state_dim: int,
        action_dim: int = 4,
        lr: float = 3e-4,
        gamma: float = 0.99,
        tau: float = 0.005,
        alpha: float = 0.2,
        auto_alpha_tuning: bool = True,
        target_entropy: Optional[float] = None,
        hidden_dims: List[int] = [256, 256],
        buffer_size: int = 100000,
        batch_size: int = 64,
        device: str = 'cpu'
    ):
        """
        初始化SAC智能体
        
        Args:
            state_dim: 状态维度 (48)
            action_dim: 连续动作维度 (4)
            lr: 学习率
            gamma: 折扣因子
            tau: 目标网络软更新系数
            alpha: 温度系数 (初始值)
            auto_alpha_tuning: 是否自动调整alpha
            target_entropy: 目标熵，默认 -action_dim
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
        self.device = device
        self.auto_alpha_tuning = auto_alpha_tuning
        
        # 创建网络
        self.actor = ActorSAC(state_dim, action_dim, hidden_dims).to(device)
        self.critic = CriticTwin(state_dim, action_dim, hidden_dims).to(device)
        self.critic_target = CriticTwin(state_dim, action_dim, hidden_dims).to(device)
        
        # 目标网络初始化为与主网络相同参数
        self.critic_target.load_state_dict(self.critic.state_dict())
        
        # 优化器
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=lr, eps=1e-5)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=lr, eps=1e-5)
        
        # 自动温度系数调整
        if self.auto_alpha_tuning:
            # 目标熵: 鼓励策略保持足够的探索性
            if target_entropy is None:
                self.target_entropy = -action_dim  # -dim(A)
            else:
                self.target_entropy = target_entropy
            
            # log_alpha 作为可学习参数
            self.log_alpha = torch.zeros(1, requires_grad=True, device=device)
            self.alpha = self.log_alpha.exp().item()
            self.alpha_optimizer = optim.Adam([self.log_alpha], lr=lr, eps=1e-5)
        else:
            self.alpha = alpha
            self.log_alpha = None
            self.alpha_optimizer = None
        
        # 回放缓冲区
        self.replay_buffer = ReplayBuffer(state_dim, action_dim, max_size=buffer_size)
        
        # 训练记录
        self.total_updates = 0
        self.actor_losses = []
        self.critic_losses = []
        self.alpha_losses = []
        self.alphas = []
    
    def select_action(self, state: np.ndarray, deterministic: bool = False) -> np.ndarray:
        """
        选择动作
        
        Args:
            state: numpy状态数组 [state_dim,]
            deterministic: 是否使用确定性策略
        
        Returns:
            action: numpy连续动作数组 [action_dim,]，范围 [-1, 1]
        """
        state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            action = self.actor.get_action(state_tensor, deterministic=deterministic)
        
        return action.detach().cpu().numpy()[0]
    
    def update(self, repeat_times: int = 1) -> Dict[str, float]:
        """
        更新网络 - 从回放缓冲区采样并训练
        
        Args:
            repeat_times: 每次调用更新次数
        
        Returns:
            损失字典
        """
        if len(self.replay_buffer) < self.batch_size:
            return {'actor_loss': 0.0, 'critic_loss': 0.0, 'alpha_loss': 0.0, 'alpha': self.alpha}
        
        total_actor_loss = 0.0
        total_critic_loss = 0.0
        total_alpha_loss = 0.0
        
        for _ in range(repeat_times):
            # 从回放缓冲区采样
            states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.batch_size)
            
            # 转为tensor
            states_tensor = torch.FloatTensor(states).to(self.device)
            actions_tensor = torch.FloatTensor(actions).to(self.device)
            rewards_tensor = torch.FloatTensor(rewards).to(self.device)
            next_states_tensor = torch.FloatTensor(next_states).to(self.device)
            dones_tensor = torch.FloatTensor(dones).to(self.device)
            
            # ==================== Critic 更新 ====================
            with torch.no_grad():
                # 采样下一状态的动作和log_prob
                next_actions, next_log_probs = self.actor.get_action_logprob(next_states_tensor)
                
                # 计算目标Q值
                q1_target, q2_target = self.critic_target.get_q1_q2(next_states_tensor, next_actions)
                q_target_min = torch.min(q1_target, q2_target)
                
                # Bellman目标: r + gamma * (min(Q1', Q2') - alpha * log_pi)
                q_target = rewards_tensor + (1 - dones_tensor) * self.gamma * (
                    q_target_min - self.alpha * next_log_probs
                )
                # 裁剪目标Q值防止爆炸
                q_target = torch.clamp(q_target, min=-100, max=100)
            
            # 计算当前Q值
            q1_current, q2_current = self.critic.get_q1_q2(states_tensor, actions_tensor)
            
            # Critic损失: MSE
            critic_loss = F.mse_loss(q1_current, q_target) + F.mse_loss(q2_current, q_target)
            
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
            # 采样新动作和log_prob
            new_actions, log_probs = self.actor.get_action_logprob(states_tensor)
            
            # 计算Q值
            q1_new, q2_new = self.critic.get_q1_q2(states_tensor, new_actions)
            q_new_min = torch.min(q1_new, q2_new)
            
            # Actor损失: -E[Q(s,a) - alpha * log_pi(a|s)]
            actor_loss = (self.alpha * log_probs - q_new_min).mean()
            
            # 检查NaN
            if torch.isnan(actor_loss):
                continue
            
            # 更新Actor
            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            
            # 梯度裁剪
            nn.utils.clip_grad_norm_(self.actor.parameters(), max_norm=10.0)
            
            self.actor_optimizer.step()
            
            # ==================== Alpha 更新 ====================
            if self.auto_alpha_tuning:
                # alpha损失: -alpha * (log_prob + target_entropy)
                alpha_loss = -(self.log_alpha * (log_probs + self.target_entropy).detach()).mean()
                
                self.alpha_optimizer.zero_grad()
                alpha_loss.backward()
                self.alpha_optimizer.step()
                
                # 更新alpha值
                self.alpha = self.log_alpha.exp().item()
                self.alpha = max(0.01, min(self.alpha, 10.0))  # 限制alpha范围
                
                total_alpha_loss += alpha_loss.item()
            
            # ==================== 目标网络软更新 ====================
            self._soft_update_target()
            
            total_actor_loss += actor_loss.item()
            total_critic_loss += critic_loss.item()
            self.total_updates += 1
        
        # 记录损失
        avg_actor_loss = total_actor_loss / repeat_times
        avg_critic_loss = total_critic_loss / repeat_times
        avg_alpha_loss = total_alpha_loss / repeat_times
        
        self.actor_losses.append(avg_actor_loss)
        self.critic_losses.append(avg_critic_loss)
        if self.auto_alpha_tuning:
            self.alpha_losses.append(avg_alpha_loss)
        self.alphas.append(self.alpha)
        
        return {
            'actor_loss': avg_actor_loss,
            'critic_loss': avg_critic_loss,
            'alpha_loss': avg_alpha_loss,
            'alpha': self.alpha
        }
    
    def _soft_update_target(self):
        """软更新目标网络"""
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
            'critic': self.critic.state_dict(),
            'critic_target': self.critic_target.state_dict(),
            'actor_optimizer': self.actor_optimizer.state_dict(),
            'critic_optimizer': self.critic_optimizer.state_dict(),
            'alpha': self.alpha,
            'total_updates': self.total_updates,
            'actor_losses': self.actor_losses,
            'critic_losses': self.critic_losses,
        }
        
        if self.auto_alpha_tuning:
            checkpoint['log_alpha'] = self.log_alpha
            checkpoint['alpha_optimizer'] = self.alpha_optimizer.state_dict()
        
        torch.save(checkpoint, path)
    
    def load(self, path: str):
        """
        加载模型
        
        Args:
            path: 模型路径
        """
        checkpoint = torch.load(path, map_location=self.device)
        
        self.actor.load_state_dict(checkpoint['actor'])
        self.critic.load_state_dict(checkpoint['critic'])
        self.critic_target.load_state_dict(checkpoint['critic_target'])
        self.actor_optimizer.load_state_dict(checkpoint['actor_optimizer'])
        self.critic_optimizer.load_state_dict(checkpoint['critic_optimizer'])
        self.alpha = checkpoint.get('alpha', 0.2)
        self.total_updates = checkpoint.get('total_updates', 0)
        
        if self.auto_alpha_tuning and 'log_alpha' in checkpoint:
            self.log_alpha = checkpoint['log_alpha']
            if 'alpha_optimizer' in checkpoint:
                self.alpha_optimizer.load_state_dict(checkpoint['alpha_optimizer'])


class ReplayBuffer:
    """
    SAC经验回放缓冲区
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
