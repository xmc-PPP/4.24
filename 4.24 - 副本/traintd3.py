"""
TD3 (Twin Delayed DDPG) 训练脚本
适用于混合动作空间配电网环境

核心逻辑:
1. 将混合动作空间转为纯连续4维动作供TD3使用
2. 通过 decode_action() 将连续动作映射回环境所需格式
3. 前5000步使用随机动作进行探索填充回放缓冲区
4. 每回合探索后调用agent.update()进行off-policy训练
5. 每10回合评估一次并保存最优模型

TD3特点:
- 确定性Actor策略
- 双Q网络 + Clipped Double Q-Learning
- 目标策略平滑 (Target Policy Smoothing)
- 延迟策略更新 (Delayed Policy Updates)
"""

import os
import sys
import warnings
import numpy as np
import torch
from typing import Tuple

warnings.filterwarnings('ignore')

current_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, current_dir)

from envs.distribution_network import DistributionNetworkEnv
from algorithms.td3 import TD3Agent
from algorithms.common_utils import TrainingLogger, set_seed


def decode_action(action_continuous: np.ndarray) -> np.ndarray:
    """
    将TD3输出的连续4维动作解码为环境所需的混合动作格式
    
    连续动作空间:
    - action[0] mode_val: -1~1 -> 通过阈值映射到离散PSH模式
        < -0.33  -> 0 (PUMP)
        > 0.33   -> 1 (GENERATE)
        否则     -> 2 (STOP)
    - action[1] psh_power_raw: 通过sigmoid映射到 0~1
    - action[2] bess1_raw: 通过tanh映射到 -1~1
    - action[3] bess2_raw: 通过tanh映射到 -1~1
    
    Args:
        action_continuous: TD3输出的连续动作 [4,]，范围 [-1, 1]
    
    Returns:
        action_decoded: 环境所需的动作格式 [4,] (psh_mode, psh_power, bess1, bess2)
    """
    action = np.clip(action_continuous, -1, 1)
    
    # 第0维: mode_val -> 离散PSH模式
    mode_val = action[0]
    if mode_val < -0.33:
        psh_mode = 0  # PUMP
    elif mode_val > 0.33:
        psh_mode = 1  # GENERATE
    else:
        psh_mode = 2  # STOP
    
    # 第1维: psh_power_raw -> sigmoid -> 0~1
    psh_power = 1.0 / (1.0 + np.exp(-action[1]))
    
    # 第2维: bess1_raw -> tanh -> -1~1
    bess1 = np.tanh(action[2])
    
    # 第3维: bess2_raw -> tanh -> -1~1
    bess2 = np.tanh(action[3])
    
    return np.array([psh_mode, psh_power, bess1, bess2], dtype=np.float32)


def create_env():
    """创建配电网环境"""
    data_dir = os.path.join(current_dir, "data")
    return DistributionNetworkEnv(
        node_file=os.path.join(data_dir, "Nodes_34.csv"),
        line_file=os.path.join(data_dir, "Lines_34.csv"),
        time_series_file=os.path.join(data_dir, "34_node_time_series.csv"),
        time_step=0.25,
        episode_length=96
    )


def evaluate_agent(env: DistributionNetworkEnv, agent: TD3Agent,
                   num_episodes: int = 3) -> Tuple[float, dict]:
    """
    评估TD3智能体 (确定性策略)
    
    TD3是确定性策略算法，评估时不添加探索噪声
    
    Args:
        env: 环境实例
        agent: TD3智能体
        num_episodes: 评估回合数
    
    Returns:
        avg_reward: 平均每步奖励
        metrics: 包含各项评估指标的字典
    """
    total_reward = 0.0
    total_steps = 0
    total_voltage_violations = 0
    total_constraint_violations = 0
    total_renewable_total = 0.0
    total_renewable_consumed = 0.0
    
    for _ in range(num_episodes):
        state = env.reset()
        episode_reward_sum = 0.0
        episode_steps = 0
        
        for step in range(env.episode_length):
            # 确定性策略选择动作 (无探索噪声)
            continuous_action = agent.select_action(state, deterministic=True)
            
            # 解码为环境动作
            env_action = decode_action(continuous_action)
            
            next_state, reward, done, info = env.step(env_action)
            
            # 处理NaN/Inf奖励
            if np.isnan(reward) or np.isinf(reward):
                reward = 0.0
            
            episode_reward_sum += reward
            episode_steps += 1
            
            total_voltage_violations += info.get('v_violation_count', 0)
            if info.get('psh_constraint_violated', False):
                total_constraint_violations += 1
            
            total_renewable_total += info.get('renewable_total', 0)
            total_renewable_consumed += info.get('renewable_consumed', 0)
            
            state = next_state
            if done:
                break
        
        total_reward += episode_reward_sum
        total_steps += episode_steps
    
    avg_reward = total_reward / max(total_steps, 1)
    avg_renewable_rate = total_renewable_consumed / max(total_renewable_total, 1e-6)
    
    metrics = {
        'voltage_violations': total_voltage_violations,
        'constraint_violations': total_constraint_violations,
        'renewable_rate': avg_renewable_rate,
    }
    
    return avg_reward, metrics


def train(max_episodes: int = 200):
    """
    TD3训练主函数
    
    训练流程:
    1. 初始化环境和TD3智能体
    2. 前5000步使用随机动作填充回放缓冲区
    3. 每回合探索96步，存储 (state, action, reward, next_state, done)
    4. 每步调用 agent.update() 训练网络 (TD3每步都可以更新)
    5. 每10回合评估一次并保存最优模型
    6. 训练结束保存日志CSV、可视化图片和最终模型
    
    Args:
        max_episodes: 最大训练回合数
    """
    set_seed(42)
    
    # 创建环境
    env = create_env()
    
    # 创建保存目录
    save_dir = os.path.join(current_dir, "td3_results")
    os.makedirs(save_dir, exist_ok=True)
    
    # 初始化TD3智能体
    agent = TD3Agent(
        state_dim=env.state_dim,
        action_dim=4,  # 连续4维动作
        lr_actor=3e-4,
        lr_critic=3e-4,
        gamma=0.99,
        tau=0.005,
        policy_noise=0.2,   # 目标策略平滑噪声
        noise_clip=0.5,     # 噪声裁剪范围
        policy_freq=2,      # 延迟更新频率 (每2次critic更新更新1次actor)
        explore_noise=0.1,  # 探索噪声
        hidden_dims=[256, 256],
        buffer_size=100000,
        batch_size=64,
        device='cpu'
    )
    
    # 训练日志记录器
    logger = TrainingLogger(save_dir, "TD3")
    
    # 训练参数
    random_steps = 5000  # 前5000步使用随机动作
    eval_interval = 10   # 每10回合评估一次
    
    best_eval_reward = -np.inf
    total_steps = 0
    
    print("=" * 70)
    print("TD3训练开始")
    print(f"训练设置: {max_episodes}轮, 每轮{env.episode_length}步")
    print(f"状态维度: {env.state_dim}, 动作维度: 4 (连续)")
    print(f"随机探索步数: {random_steps}")
    print(f"回放缓冲区大小: {agent.replay_buffer.max_size}")
    print(f"批次大小: {agent.batch_size}")
    print(f"探索噪声: {agent.explore_noise}")
    print(f"目标策略噪声: {agent.policy_noise} (裁剪: {agent.noise_clip})")
    print(f"延迟更新频率: 每{agent.policy_freq}次Critic更新更新1次Actor")
    print("=" * 70)
    
    # ==================== 训练循环 ====================
    for episode in range(max_episodes):
        state = env.reset()
        episode_reward_sum = 0.0
        episode_steps = 0
        
        # 回合统计
        episode_voltage_violations = 0
        episode_constraint_violations = 0
        episode_renewable_total = 0.0
        episode_renewable_consumed = 0.0
        episode_psh_actions = {0: 0, 1: 0, 2: 0}  # PUMP, GENERATE, STOP
        
        psh_upper_socs = []
        psh_lower_socs = []
        voltages_min = []
        voltages_max = []
        
        # ==================== 探索阶段 ====================
        for step in range(env.episode_length):
            # 选择动作: 前random_steps步使用随机动作，之后使用TD3策略
            if total_steps < random_steps:
                # 随机探索
                continuous_action = np.random.uniform(-1, 1, size=4).astype(np.float32)
            else:
                # TD3策略选择动作 (确定性 + 探索噪声)
                continuous_action = agent.select_action(state, deterministic=False)
            
            # 解码为环境所需动作格式
            env_action = decode_action(continuous_action)
            
            # 执行动作
            next_state, reward, done, info = env.step(env_action)
            
            # 奖励裁剪到 [-10, 10]
            if np.isnan(reward) or np.isinf(reward):
                reward = -1.0
            reward = np.clip(reward, -10, 10)
            
            # 存储经验到回放缓冲区
            done_flag = 1.0 if done else 0.0
            agent.replay_buffer.add(state, continuous_action, reward, next_state, done_flag)
            
            # 累计统计
            episode_reward_sum += reward
            episode_steps += 1
            total_steps += 1
            
            # 记录各项指标
            episode_voltage_violations += info.get('v_violation_count', 0)
            if info.get('psh_constraint_violated', False):
                episode_constraint_violations += 1
            
            # PSH动作统计
            psh_discrete = int(env_action[0])
            episode_psh_actions[psh_discrete] = episode_psh_actions.get(psh_discrete, 0) + 1
            
            # 记录电压范围
            if 'voltage_min' in info and 'voltage_max' in info:
                voltages_min.append(info['voltage_min'])
                voltages_max.append(info['voltage_max'])
            
            # PSH SOC记录
            psh_upper_socs.append(info.get('psh_upper_soc', 0.5))
            psh_lower_socs.append(info.get('psh_lower_soc', 0.5))
            
            # 可再生能源统计
            episode_renewable_total += info.get('renewable_total', 0)
            episode_renewable_consumed += info.get('renewable_consumed', 0)
            
            # ==================== 训练阶段 (每步更新) ====================
            # TD3是off-policy算法，每步都可以进行更新
            if total_steps >= random_steps:
                update_info = agent.update(
                    batch_size=agent.batch_size,
                    policy_noise=agent.policy_noise,
                    noise_clip=agent.noise_clip,
                    policy_freq=agent.policy_freq
                )
            else:
                update_info = {'actor_loss': 0.0, 'critic_loss': 0.0, 'total_updates': 0}
            
            # 状态转移
            state = next_state
            
            if done:
                break
        
        # 计算每步平均奖励
        avg_episode_reward = episode_reward_sum / max(episode_steps, 1)
        
        # 计算可再生能源消纳率
        renewable_rate = episode_renewable_consumed / max(episode_renewable_total, 1e-6)
        
        # SOC统计
        soc_stats = {
            'upper_mean': np.mean(psh_upper_socs) if psh_upper_socs else 0.5,
            'lower_mean': np.mean(psh_lower_socs) if psh_lower_socs else 0.5,
        }
        
        # 电压范围统计
        voltage_range = (min(voltages_min), max(voltages_max)) if voltages_min else (0.95, 1.05)
        
        # ==================== 日志记录 ====================
        if (episode + 1) % 1 == 0:
            print(f"\n{'='*70}")
            print(f"训练轮次 {episode + 1}/{max_episodes}")
            print(f"{'='*70}")
            print(f"总步数: {total_steps}")
            print(f"平均奖励: {avg_episode_reward:.4f}")
            print(f"电压越限次数: {episode_voltage_violations}")
            print(f"PSH约束违反: {episode_constraint_violations}")
            print(f"可再生能源消纳率: {renewable_rate*100:.1f}%")
            print(f"PSH动作: 抽水={episode_psh_actions[0]}, "
                  f"发电={episode_psh_actions[1]}, 停止={episode_psh_actions[2]}")
            print(f"PSH上水库SOC: {soc_stats['upper_mean']:.3f}")
            print(f"缓冲区大小: {len(agent.replay_buffer)}")
            print(f"总更新次数: {agent.total_updates}")
            
            if update_info['actor_loss'] != 0:
                print(f"Actor损失: {update_info['actor_loss']:.6f}")
                print(f"Critic损失: {update_info['critic_loss']:.6f}")
        
        # ==================== 评估阶段 (每10回合) ====================
        eval_reward = None
        if (episode + 1) % eval_interval == 0 and total_steps >= random_steps:
            eval_reward, eval_metrics = evaluate_agent(env, agent, num_episodes=3)
            
            print(f"\n>>> 第 {episode + 1} 轮评估平均奖励: {eval_reward:.4f}")
            print(f">>> 评估电压越限: {eval_metrics['voltage_violations']}")
            print(f">>> 评估PSH约束违反: {eval_metrics['constraint_violations']}")
            print(f">>> 评估可再生能源消纳率: {eval_metrics['renewable_rate']*100:.1f}%")
            
            # 保存最优模型
            if eval_reward > best_eval_reward:
                best_eval_reward = eval_reward
                best_model_path = os.path.join(save_dir, "td3_model_best.pth")
                agent.save(best_model_path)
                print(f">>> 保存最优模型 (Eval Reward: {eval_reward:.4f})")
        
        # 记录到日志
        logger.log_episode(
            episode=episode,
            reward=avg_episode_reward,
            length=episode_steps,
            voltage_violations=episode_voltage_violations,
            constraint_violations=episode_constraint_violations,
            renewable_rate=renewable_rate,
            actor_loss=update_info['actor_loss'],
            critic_loss=update_info['critic_loss'],
            total_loss=update_info['actor_loss'] + update_info['critic_loss'],
            eval_reward=eval_reward,
            psh_actions=episode_psh_actions,
            psh_soc=soc_stats,
            voltage_range=voltage_range
        )
    
    # ==================== 训练结束 ====================
    print("\n" + "=" * 70)
    print("训练完成!")
    print("=" * 70)
    
    # 保存最终模型
    final_model_path = os.path.join(save_dir, "td3_model_final.pth")
    agent.save(final_model_path)
    print(f"最终模型已保存: {final_model_path}")
    
    if best_eval_reward > -np.inf:
        print(f"最优评估奖励: {best_eval_reward:.4f}")
    
    # 保存日志CSV
    logger.save_csv()
    
    # 保存可视化
    logger.plot_training()
    
    # 打印训练摘要
    logger.print_summary()
    
    print(f"\n所有结果保存在: {save_dir}/")


if __name__ == "__main__":
    train(max_episodes=200)
