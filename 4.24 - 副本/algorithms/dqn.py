"""
DQN (Deep Q-Network) 算法实现
适用于离散动作空间的配电网环境

核心特点:
1. 离散动作空间: 将原始混合动作 [discrete_mode, psh_power, bess1, bess2]
   离散化为 27 个动作 (3 PSH模式 x 3 BESS1动作 x 3 BESS2动作)
2. Q网络: 输入状态，输出所有 27 个动作的 Q 值
3. Epsilon-Greedy 探索: 以 epsilon 概率随机选择动作，以 1-epsilon 概率选择最优动作
4. 目标网络硬更新: 每 target_update_freq 步将主网络参数复制到目标网络
5. 经验回放: 存储 (state, action_idx, reward, next_state, done) 经验元组

动作空间设计 (27个离散动作):
- PSH模式: 0=PUMP(抽水), 1=GENERATE(发电), 2=STOP(停止)
- PSH功率: PUMP/GENERATE时固定为0.8，STOP时固定为0.0
- BESS1: 0=充电(-0.8), 1=保持(0.0), 2=放电(0.8)
- BESS2: 0=充电(-0.8), 1=保持(0.0), 2=放电(0.8)

参考: Mnih et al. "Human-level control through deep reinforcement learning" (Nature 2015)
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from typing import Dict, List, Optional


class QNetwork(nn.Module):
    """
    DQN Q网络 - 价值函数近似
    
    输入状态，输出所有离散动作的Q值
    网络结构: state -> hidden_layers -> n_actions (Q值)
    
    用于评估每个动作在当前状态下的价值，
    选择Q值最大的动作作为最优动作
    """
    
    def __init__(self, state_dim: int, n_actions: int = 27, hidden_dims: List[int] = [256, 256]):
        """
        初始化Q网络
        
        Args:
            state_dim: 状态维度 (48)
            n_actions: 离散动作数量 (27)
            hidden_dims: 隐藏层维度列表
        """
        super(QNetwork, self).__init__()
        
        self.state_dim = state_dim
        self.n_actions = n_actions
        
        # 构建MLP网络层
        layers = []
        prev_dim = state_dim
        for hidden_dim in hidden_dims:
            layers.append(nn.Linear(prev_dim, hidden_dim))
            layers.append(nn.LayerNorm(hidden_dim))
            layers.append(nn.ReLU())
            prev_dim = hidden_dim
        
        # 输出层: 输出每个动作的Q值 (无激活函数)
        layers.append(nn.Linear(prev_dim, n_actions))
        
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
        前向传播 - 输出所有动作的Q值
        
        Args:
            state: 状态张量 [batch_size, state_dim]
        
        Returns:
            q_values: 所有动作的Q值 [batch_size, n_actions]
        """
        return self.net(state)
    
    def get_q_value(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """
        获取指定动作对应的Q值
        
        Args:
            state: 状态张量 [batch_size, state_dim]
            action: 动作索引张量 [batch_size, 1]，值为 0~26
        
        Returns:
            q_value: 对应动作的Q值 [batch_size, 1]
        """
        q_values = self.forward(state)
        # 使用gather获取指定动作的Q值
        q_value = q_values.gather(1, action.long())
        return q_value


class ReplayBuffer:
    """
    DQN经验回放缓冲区 (适配离散动作)
    
    存储 (state, action_idx, reward, next_state, done) 经验元组
    动作以整数索引形式存储 (0~26)
    """
    
    def __init__(self, state_dim: int, max_size: int = 100000):
        """
        初始化回放缓冲区
        
        Args:
            state_dim: 状态维度
            max_size: 缓冲区最大容量
        """
        self.max_size = max_size
        self.ptr = 0  # 写入指针
        self.size = 0  # 当前大小
        
        # 预分配内存
        self.states = np.zeros((max_size, state_dim), dtype=np.float32)
        # 动作为离散索引，使用int64存储
        self.actions = np.zeros((max_size, 1), dtype=np.int64)
        self.rewards = np.zeros((max_size, 1), dtype=np.float32)
        self.next_states = np.zeros((max_size, state_dim), dtype=np.float32)
        self.dones = np.zeros((max_size, 1), dtype=np.float32)
    
    def add(self, state, action_idx, reward, next_state, done):
        """
        添加经验到缓冲区
        
        Args:
            state: 当前状态 [state_dim,]
            action_idx: 离散动作索引 (int, 0~26)
            reward: 标量奖励
            next_state: 下一状态 [state_dim,]
            done: 是否结束回合 (float)
        """
        self.states[self.ptr] = state
        self.actions[self.ptr] = action_idx
        self.rewards[self.ptr] = reward
        self.next_states[self.ptr] = next_state
        self.dones[self.ptr] = done
        
        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)
    
    def sample(self, batch_size: int):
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


class DQNAgent:
    """
    DQN (Deep Q-Network) 智能体
    
    特点:
    - Off-policy价值迭代算法
    - 离散动作空间 (27个动作)
    - Epsilon-Greedy探索策略
    - 目标网络硬更新 (每target_update_freq步)
    - 经验回放
    
    关键超参数:
    - lr: Q网络学习率 (3e-4)
    - gamma: 折扣因子 (0.99)
    - epsilon_start: 初始探索率 (1.0)
    - epsilon_end: 最小探索率 (0.05)
    - epsilon_decay: 探索衰减率 (0.995)
    - target_update_freq: 目标网络更新频率 (1000步)
    - n_actions: 离散动作数量 (27)
    """
    
    def __init__(
        self,
        state_dim: int = 48,
        n_actions: int = 27,
        lr: float = 3e-4,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay: float = 0.995,
        target_update_freq: int = 1000,
        hidden_dims: List[int] = [256, 256],
        buffer_size: int = 100000,
        batch_size: int = 64,
        device: str = 'cpu'
    ):
        """
        初始化DQN智能体
        
        Args:
            state_dim: 状态维度 (48)
            n_actions: 离散动作数量 (27)
            lr: Q网络学习率
            gamma: 折扣因子
            epsilon_start: 初始epsilon探索率
            epsilon_end: 最小epsilon探索率
            epsilon_decay: 每回合epsilon衰减系数
            target_update_freq: 目标网络硬更新频率 (步数)
            hidden_dims: 隐藏层维度
            buffer_size: 回放缓冲区大小
            batch_size: 采样批次大小
            device: 计算设备
        """
        self.state_dim = state_dim
        self.n_actions = n_actions
        self.gamma = gamma
        self.batch_size = batch_size
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.target_update_freq = target_update_freq
        self.device = device
        self.total_steps = 0  # 总步数计数器（用于目标网络更新）
        self.total_updates = 0  # 总更新次数
        
        # ==================== 创建网络 ====================
        # Q网络主网络
        self.q_net = QNetwork(state_dim, n_actions, hidden_dims).to(device)
        # Q网络目标网络
        self.q_net_target = QNetwork(state_dim, n_actions, hidden_dims).to(device)
        
        # 目标网络初始化为与主网络相同参数
        self.q_net_target.load_state_dict(self.q_net.state_dict())
        # 目标网络不参与梯度计算
        for param in self.q_net_target.parameters():
            param.requires_grad = False
        
        # ==================== 优化器 ====================
        self.optimizer = optim.Adam(self.q_net.parameters(), lr=lr, eps=1e-5)
        
        # ==================== 回放缓冲区 ====================
        self.replay_buffer = ReplayBuffer(state_dim, max_size=buffer_size)
        
        # ==================== 训练记录 ====================
        self.losses = []
    
    def select_action(self, state: np.ndarray, epsilon: Optional[float] = None) -> int:
        """
        使用Epsilon-Greedy策略选择动作
        
        以 epsilon 概率随机选择动作（探索）
        以 1-epsilon 概率选择 Q 值最大的动作（利用）
        
        Args:
            state: numpy状态数组 [state_dim,]
            epsilon: 当前探索率，None则使用self.epsilon
        
        Returns:
            action_idx: 离散动作索引 (int, 0~26)
        """
        if epsilon is None:
            epsilon = self.epsilon
        
        # Epsilon-Greedy
        if np.random.random() < epsilon:
            # 随机探索: 均匀随机选择动作
            action_idx = np.random.randint(0, self.n_actions)
        else:
            # 贪心利用: 选择Q值最大的动作
            state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
            with torch.no_grad():
                q_values = self.q_net(state_tensor)
                action_idx = q_values.argmax(dim=1).item()
        
        return action_idx
    
    def decay_epsilon(self):
        """
        衰减epsilon探索率
        
        每调用一次，epsilon乘以衰减系数，但不低于epsilon_end
        """
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
    
    def update(self, batch_size: int = 64) -> Dict[str, float]:
        """
        更新Q网络 - 从回放缓冲区采样并训练
        
        DQN更新流程:
        1. 从回放缓冲区采样一批经验 (s, a, r, s', done)
        2. 计算目标Q值: Q_target = r + gamma * max(Q_target(s', a')) * (1 - done)
        3. 计算当前Q值: Q(s, a)
        4. 损失: MSE(Q(s, a), Q_target)
        5. 梯度下降更新Q网络
        6. 定期硬更新目标网络 (每target_update_freq步)
        
        Args:
            batch_size: 批次大小
        
        Returns:
            损失字典，包含q_loss, total_steps, total_updates
        """
        # 检查缓冲区是否有足够数据
        if len(self.replay_buffer) < batch_size:
            return {'q_loss': 0.0, 'total_steps': self.total_steps, 'total_updates': self.total_updates}
        
        # 从回放缓冲区采样
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(batch_size)
        
        # 转为tensor
        states_tensor = torch.FloatTensor(states).to(self.device)
        actions_tensor = torch.LongTensor(actions).to(self.device)  # [batch_size, 1]
        rewards_tensor = torch.FloatTensor(rewards).to(self.device)
        next_states_tensor = torch.FloatTensor(next_states).to(self.device)
        dones_tensor = torch.FloatTensor(dones).to(self.device)
        
        # ==================== 计算当前Q值 ====================
        # Q(s, a): 获取当前状态下执行动作a的Q值
        q_current = self.q_net.get_q_value(states_tensor, actions_tensor)  # [batch_size, 1]
        
        # ==================== 计算目标Q值 ====================
        with torch.no_grad():
            # Q_target(s', a'): 获取下一状态所有动作的Q值
            q_next = self.q_net_target(next_states_tensor)  # [batch_size, n_actions]
            # 取最大Q值 (Double DQN可以改为使用主网络选择动作)
            q_next_max = q_next.max(dim=1, keepdim=True)[0]  # [batch_size, 1]
            
            # Bellman目标: Q_target = r + gamma * max(Q_target(s', a')) * (1 - done)
            q_target = rewards_tensor + self.gamma * q_next_max * (1.0 - dones_tensor)
            
            # 裁剪目标Q值防止爆炸
            q_target = torch.clamp(q_target, min=-100, max=100)
        
        # ==================== 计算损失 ====================
        # MSE损失: L = (Q(s, a) - Q_target)^2
        loss = F.mse_loss(q_current, q_target)
        
        # 检查NaN
        if torch.isnan(loss):
            return {'q_loss': 0.0, 'total_steps': self.total_steps, 'total_updates': self.total_updates}
        
        # ==================== 梯度下降更新Q网络 ====================
        self.optimizer.zero_grad()
        loss.backward()
        
        # 梯度裁剪 (防止梯度爆炸)
        nn.utils.clip_grad_norm_(self.q_net.parameters(), max_norm=10.0)
        
        self.optimizer.step()
        
        # ==================== 硬更新目标网络 ====================
        self.total_steps += 1
        if self.total_steps % self.target_update_freq == 0:
            self._hard_update_target()
        
        self.total_updates += 1
        
        # 记录损失
        loss_item = loss.item()
        self.losses.append(loss_item)
        
        return {
            'q_loss': loss_item,
            'total_steps': self.total_steps,
            'total_updates': self.total_updates
        }
    
    def _hard_update_target(self):
        """
        硬更新目标网络
        
        将主Q网络的参数完全复制到目标Q网络
        theta_target = theta_source
        """
        self.q_net_target.load_state_dict(self.q_net.state_dict())
    
    def save(self, path: str):
        """
        保存模型
        
        Args:
            path: 保存路径
        """
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else '.', exist_ok=True)
        
        checkpoint = {
            'q_net': self.q_net.state_dict(),
            'q_net_target': self.q_net_target.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'epsilon': self.epsilon,
            'total_steps': self.total_steps,
            'total_updates': self.total_updates,
            'losses': self.losses,
        }
        
        torch.save(checkpoint, path)
    
    def load(self, path: str):
        """
        加载模型
        
        Args:
            path: 模型路径
        """
        checkpoint = torch.load(path, map_location=self.device)
        
        self.q_net.load_state_dict(checkpoint['q_net'])
        self.q_net_target.load_state_dict(checkpoint['q_net_target'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.epsilon = checkpoint.get('epsilon', self.epsilon_end)
        self.total_steps = checkpoint.get('total_steps', 0)
        self.total_updates = checkpoint.get('total_updates', 0)
        self.losses = checkpoint.get('losses', [])


def decode_action(action_idx: int) -> np.ndarray:
    """
    将DQN输出的离散动作索引解码为环境所需的混合动作格式
    
    27个离散动作 = 3(PSH模式) x 3(BESS1动作) x 3(BESS2动作)
    
    - PSH模式: 0=PUMP(抽水), 1=GENERATE(发电), 2=STOP(停止)
    - PSH功率: PUMP/GENERATE时固定为0.8，STOP时固定为0.0
    - BESS1: 0=充电(-0.8), 1=保持(0.0), 2=放电(0.8)
    - BESS2: 0=充电(-0.8), 1=保持(0.0), 2=放电(0.8)
    
    Args:
        action_idx: 离散动作索引 (int, 0~26)
    
    Returns:
        action: 环境所需的动作格式 [4,] (psh_mode, psh_power, bess1, bess2)
    """
    action_idx = int(action_idx) % 27  # 确保在有效范围内
    
    psh_mode = action_idx // 9  # 0, 1, 2
    remainder = action_idx % 9
    bess1_action = remainder // 3  # 0, 1, 2
    bess2_action = remainder % 3   # 0, 1, 2
    
    if psh_mode == 0:  # PUMP
        psh_power = 0.8
    elif psh_mode == 1:  # GENERATE
        psh_power = 0.8
    else:  # STOP
        psh_power = 0.0
    
    bess1_values = [-0.8, 0.0, 0.8]
    bess2_values = [-0.8, 0.0, 0.8]
    
    return np.array([psh_mode, psh_power, bess1_values[bess1_action], bess2_values[bess2_action]], dtype=np.float32)
