"""
IEEE 34节点配电网环境 - V7.0 (RL-ADN标准版)

V7.0核心修改:
1. 纯RL-ADN奖励函数: economic + voltage_penalty (无reward shaping)
2. PSH动作: PUMP(0)/GENERATE(1)/STOP(2)
3. PSH不重置库容状态
4. 电压控制: [0.95, 1.05] p.u.
5. 状态空间: 34节点电压 + 电价 + PSH状态 + BESS状态 + 时间
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
import sys
import os
import warnings
warnings.filterwarnings('ignore')

try:
    from models.pumped_storage import PumpedStorageUnit, BatteryEnergyStorageSystem, PSHMode, PSHAction
except ImportError:
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.dirname(current_dir)
    sys.path.insert(0, project_dir)
    from models.pumped_storage import PumpedStorageUnit, BatteryEnergyStorageSystem, PSHMode, PSHAction

try:
    import pandapower as pp
    pp.pp_settings = {'numba': False}
    PANDAPOWER_AVAILABLE = True
except ImportError:
    PANDAPOWER_AVAILABLE = False
    print("警告: pandapower不可用，将使用简化潮流计算")


class PowerFlowCalculator:
    """潮流计算 - 基于pandapower的真实交流潮流"""

    def __init__(self, node_data: pd.DataFrame, line_data: pd.DataFrame):
        self.node_data = node_data
        self.line_data = line_data
        self.n_nodes = len(node_data)
        self.n_lines = len(line_data)
        
        # V7.0: RL-ADN电压限制 [0.95, 1.05] p.u.
        self.v_max = np.ones(self.n_nodes) * 1.05
        self.v_min = np.ones(self.n_nodes) * 0.95
        
        # RL-ADN额定参数
        self.vn_kv = 11.0
        self.s_base_mva = 1.0
        self.z_base = (self.vn_kv ** 2) * 1000.0 / (self.s_base_mva * 1000.0)
        self.nominal_slack_vm_pu = 1.0
        self.slack_vm_pu = self.nominal_slack_vm_pu
        self.slack_bus = 0
        self.ext_grid_idx = None
        
        self._build_node_connections()
        
        self.net = None
        if PANDAPOWER_AVAILABLE:
            try:
                self._build_pandapower_net()
            except Exception as e:
                print(f"pandapower网络构建失败: {e}，使用回退方法")
                self.net = None
    
    def _build_node_connections(self):
        """构建节点连接关系"""
        self.connections = {i: [] for i in range(self.n_nodes)}
        for _, line in self.line_data.iterrows():
            from_bus = int(line['FROM']) - 1
            to_bus = int(line['TO']) - 1
            r = line['R']
            x = line['X']
            self.connections[from_bus].append((to_bus, r, x))
            self.connections[to_bus].append((from_bus, r, x))
    
    def _build_pandapower_net(self):
        """使用pandapower构建配电网 - RL-ADN标准"""
        self.net = pp.create_empty_network()
        
        for i, row in self.node_data.iterrows():
            bus_idx = int(row['NODES']) - 1
            pp.create_bus(self.net, vn_kv=self.vn_kv, name=f"Bus{bus_idx+1}")
        
        # Slack bus
        slack_bus = 0
        for i, row in self.node_data.iterrows():
            if int(row['Tb']) == 1:
                slack_bus = int(row['NODES']) - 1
                break
        self.slack_bus = slack_bus
        self.ext_grid_idx = pp.create_ext_grid(
            self.net, bus=slack_bus, vm_pu=self.slack_vm_pu, va_degree=0.0
        )
        
        # 线路 - R/X直接使用欧姆值
        for _, line in self.line_data.iterrows():
            from_bus = int(line['FROM']) - 1
            to_bus = int(line['TO']) - 1
            r_ohm = line['R']
            x_ohm = line['X']
            
            pp.create_line_from_parameters(
                self.net,
                from_bus=from_bus,
                to_bus=to_bus,
                length_km=1.0,
                r_ohm_per_km=r_ohm,
                x_ohm_per_km=x_ohm,
                c_nf_per_km=0.0,
                max_i_ka=10.0
            )
        
        # 负荷占位符 (无功=0)
        self.load_indices = []
        for i in range(self.n_nodes):
            ld = pp.create_load(self.net, bus=i, p_mw=0.0, q_mvar=0.0, name=f"Load{i+1}")
            self.load_indices.append(ld)
        
        # 储能注入占位符 (无功=0)
        self.gen_indices = []
        for i in range(self.n_nodes):
            sg = pp.create_sgen(self.net, bus=i, p_mw=0.0, q_mvar=0.0, name=f"Storage{i+1}")
            self.gen_indices.append(sg)
    
    def solve(self, P_load: np.ndarray, Q_load: np.ndarray, 
              P_inject: np.ndarray = None, Q_inject: np.ndarray = None,
              max_iter: int = 30, tol: float = 1e-6) -> Tuple[np.ndarray, np.ndarray, bool, float]:
        """
        求解潮流，返回(V, theta, converged, import_power)
        import_power: 从外部电网注入的总功率(MW)
        """
        if P_inject is None:
            P_inject = np.zeros(self.n_nodes)
        if Q_inject is None:
            Q_inject = np.zeros(self.n_nodes)
        
        if PANDAPOWER_AVAILABLE and self.net is not None:
            return self._solve_pandapower(P_load, Q_load, P_inject, Q_inject)
        else:
            return self._solve_fallback(P_load, Q_load, P_inject, Q_inject, max_iter, tol)

    def set_slack_voltage(self, vm_pu: float):
        """Set the substation/slack voltage setpoint used by the next power-flow solve."""
        self.slack_vm_pu = float(np.clip(vm_pu, 0.95, 1.05))
        if self.net is not None and self.ext_grid_idx is not None:
            self.net.ext_grid.at[self.ext_grid_idx, 'vm_pu'] = self.slack_vm_pu

    def reset_slack_voltage(self):
        """Return the substation/slack voltage setpoint to the nominal value."""
        self.set_slack_voltage(self.nominal_slack_vm_pu)
    
    def _solve_pandapower(self, P_load, Q_load, P_inject, Q_inject):
        """使用pandapower求解"""
        try:
            for i in range(self.n_nodes):
                self.net.load.at[self.load_indices[i], 'p_mw'] = max(0, float(P_load[i]))
                self.net.load.at[self.load_indices[i], 'q_mvar'] = max(0, float(Q_load[i]))
            
            for i in range(self.n_nodes):
                net_inject = float(P_inject[i])
                self.net.sgen.at[self.gen_indices[i], 'p_mw'] = max(0, net_inject)
                self.net.sgen.at[self.gen_indices[i], 'q_mvar'] = max(0, float(Q_inject[i]))
            
            pp.runpp(self.net, algorithm='nr', init='flat',
                    max_iteration=30, tolerance_mva=1e-6, verbose=False, numba=False)
            
            V = self.net.res_bus.vm_pu.values.astype(np.float64)
            theta_deg = self.net.res_bus.va_degree.values
            theta = np.deg2rad(theta_deg)
            converged = True
            
            # 计算从外部电网注入的总功率
            import_power = float(self.net.res_ext_grid.p_mw.sum()) if hasattr(self.net, 'res_ext_grid') else 0.0
            
            return V, theta, converged, import_power
        except Exception as e:
            return self._solve_fallback(P_load, Q_load, P_inject, Q_inject)
    
    def _solve_fallback(self, P_load, Q_load, P_inject, Q_inject, max_iter=30, tol=1e-6):
        """回退方法: 改进的牛顿-拉夫逊法"""
        n = self.n_nodes
        
        P_net = P_inject - P_load
        Q_net = Q_inject - Q_load
        
        Y = self._build_ybus()
        G = Y.real
        B = Y.imag
        
        V = np.ones(n, dtype=np.float64)
        theta = np.zeros(n, dtype=np.float64)
        
        slack_bus = 0
        pq_buses = list(range(1, n))
        
        converged = False
        for iteration in range(max_iter):
            dP = np.zeros(n, dtype=np.float64)
            dQ = np.zeros(n, dtype=np.float64)
            P_calc_all = np.zeros(n, dtype=np.float64)
            Q_calc_all = np.zeros(n, dtype=np.float64)
            
            for i in range(n):
                P_calc = 0.0
                Q_calc = 0.0
                for j in range(n):
                    angle_diff = theta[i] - theta[j]
                    P_calc += V[i] * V[j] * (G[i,j] * np.cos(angle_diff) + B[i,j] * np.sin(angle_diff))
                    Q_calc += V[i] * V[j] * (G[i,j] * np.sin(angle_diff) - B[i,j] * np.cos(angle_diff))

                P_calc_all[i] = P_calc
                Q_calc_all[i] = Q_calc
                
                if i != slack_bus:
                    dP[i] = P_net[i] - P_calc
                    dQ[i] = Q_net[i] - Q_calc
            
            max_mismatch = max(np.max(np.abs(dP[1:])), np.max(np.abs(dQ[1:])))
            if max_mismatch < tol:
                converged = True
                break
            
            if len(pq_buses) > 0:
                n_pq = len(pq_buses)
                J_size = n_pq + n_pq
                J = np.zeros((J_size, J_size), dtype=np.float64)
                rhs = np.zeros(J_size, dtype=np.float64)
                
                for idx_i, i in enumerate(pq_buses):
                    rhs[idx_i] = dP[i]
                    rhs[n_pq + idx_i] = dQ[i]
                    P_i = P_calc_all[i]
                    Q_i = Q_calc_all[i]
                    V_i = max(float(V[i]), 1e-6)
                    
                    for idx_j, j in enumerate(pq_buses):
                        angle_diff = theta[i] - theta[j]
                        
                        if i == j:
                            J[idx_i, idx_i] = -Q_i - B[i,i] * V_i**2
                            J[idx_i, n_pq + idx_i] = P_i / V_i + G[i,i] * V_i
                            J[n_pq + idx_i, idx_i] = P_i - G[i,i] * V_i**2
                            J[n_pq + idx_i, n_pq + idx_i] = Q_i / V_i - B[i,i] * V_i
                        else:
                            J[idx_i, idx_j] = V[i] * V[j] * (G[i,j] * np.sin(angle_diff) - B[i,j] * np.cos(angle_diff))
                            J[idx_i, n_pq + idx_j] = V[i] * (G[i,j] * np.cos(angle_diff) + B[i,j] * np.sin(angle_diff))
                            J[n_pq + idx_i, idx_j] = -V[i] * V[j] * (G[i,j] * np.cos(angle_diff) + B[i,j] * np.sin(angle_diff))
                            J[n_pq + idx_i, n_pq + idx_j] = V[i] * (G[i,j] * np.sin(angle_diff) - B[i,j] * np.cos(angle_diff))
                
                try:
                    dx = np.linalg.solve(J, rhs)
                    
                    for idx_i, i in enumerate(pq_buses):
                        theta[i] += dx[idx_i]
                        V[i] += dx[n_pq + idx_i]
                        V[i] = max(0.8, min(V[i], 1.2))
                except np.linalg.LinAlgError:
                    converged = False
                    break
        
        V = np.clip(V, 0.85, 1.15)
        
        # 估算外部电网净购电功率：净负荷为正时表示从主网购电。
        import_power = max(0.0, float(np.sum(P_load) - np.sum(P_inject)))
        
        return V, theta, converged, import_power
    
    def _build_ybus(self) -> np.ndarray:
        """构建节点导纳矩阵 - R/X为欧姆值，需转为标幺值"""
        n = self.n_nodes
        Y = np.zeros((n, n), dtype=complex)
        
        for _, line in self.line_data.iterrows():
            from_bus = int(line['FROM']) - 1
            to_bus = int(line['TO']) - 1
            r_ohm = line['R']
            x_ohm = line['X']
            
            if r_ohm == 0 and x_ohm == 0:
                continue
            
            # 欧姆值转标幺值
            r_pu = r_ohm / self.z_base
            x_pu = x_ohm / self.z_base
            
            z = complex(r_pu, x_pu)
            y = 1.0 / z
            
            Y[from_bus, from_bus] += y
            Y[to_bus, to_bus] += y
            Y[from_bus, to_bus] -= y
            Y[to_bus, from_bus] -= y
        
        return Y
    
    def check_voltage_violations(self, V: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """检查电压越限"""
        v_upper_violation = V > self.v_max
        v_lower_violation = V < self.v_min
        
        v_violations = np.where(v_upper_violation | v_lower_violation)[0]
        
        v_violation_magnitude = np.zeros(self.n_nodes)
        v_violation_magnitude[v_upper_violation] = V[v_upper_violation] - self.v_max[v_upper_violation]
        v_violation_magnitude[v_lower_violation] = self.v_min[v_lower_violation] - V[v_lower_violation]
        
        return v_violations, v_violation_magnitude


class DistributionNetworkEnv:
    """配电网环境 - V7.0 (RL-ADN标准版)"""
    
    def __init__(
        self,
        node_file: str,
        line_file: str,
        time_series_file: str,
        psh_config: Optional[Dict] = None,
        bess_configs: Optional[List[Dict]] = None,
        time_step: float = 0.25,
        episode_length: int = 96,
        price_noise_std: float = 0.05,
        pv_noise_std: float = 0.03,
        enable_domain_randomization: bool = True,
        apply_domain_randomization: Optional[bool] = None,
        enable_voltage_safety: bool = True,
        voltage_safety_margin: float = 0.002,
        enable_bess_surplus_charging: bool = True,
        enable_bess_soc_neutrality: bool = True,
        bess_soc_neutrality_weight: float = 1.0,
        enable_psh_soc_neutrality: bool = True,
        psh_soc_neutrality_weight: float = 1.0,
        psh_arbitrage_weight: float = 1.0,
        bess_arbitrage_weight: float = 1.0,
        grid_cost_saving_weight: float = 0.0,
        economic_reward_weight: float = 1.0,
        safety_reward_weight: float = 1.0,
    ):
        self.node_data = pd.read_csv(node_file)
        self.line_data = pd.read_csv(line_file)
        
        self.n_nodes = len(self.node_data)
        self.time_step = time_step
        self.episode_length = episode_length
        
        self.power_flow = PowerFlowCalculator(self.node_data, self.line_data)
        
        self.time_series_data = pd.read_csv(time_series_file, parse_dates=['date_time'])
        self.time_series_data.set_index('date_time', inplace=True)
        
        self.load_data = self.time_series_data[[col for col in self.time_series_data.columns 
                                                 if col.startswith('active_power_node_')]]
        self.load_data = self.load_data / 1000.0
        
        self.renewable_data = self.time_series_data[[col for col in self.time_series_data.columns 
                                                      if col.startswith('renewable_active_power_node_')]]
        self.renewable_data = self.renewable_data / 1000.0
        
        self.renewable_data = self.renewable_data.interpolate(method='linear', limit_direction='both')
        self.renewable_data = self.renewable_data.fillna(0)
        self.load_data = self.load_data.interpolate(method='linear', limit_direction='both')
        self.load_data = self.load_data.fillna(method='ffill').fillna(method='bfill')
        
        self.price_data = self.time_series_data['price']
        self.price_data = self.price_data.interpolate(method='linear', limit_direction='both')
        self.price_data = self.price_data.fillna(self.price_data.median())
        
        self.price_noise_std = price_noise_std
        self.pv_noise_std = pv_noise_std
        self.enable_domain_randomization = enable_domain_randomization
        self.apply_domain_randomization = (
            enable_domain_randomization
            if apply_domain_randomization is None
            else bool(apply_domain_randomization)
        )
        self.enable_voltage_safety = enable_voltage_safety
        self.voltage_safety_margin = voltage_safety_margin
        self.nominal_slack_voltage = 1.0
        self.enable_bess_surplus_charging = bool(enable_bess_surplus_charging)
        self.enable_bess_soc_neutrality = bool(enable_bess_soc_neutrality)
        self.bess_soc_neutrality_weight = float(max(0.0, bess_soc_neutrality_weight))
        self.enable_psh_soc_neutrality = bool(enable_psh_soc_neutrality)
        self.psh_soc_neutrality_weight = float(max(0.0, psh_soc_neutrality_weight))
        self.psh_arbitrage_weight = float(max(0.0, psh_arbitrage_weight))
        self.bess_arbitrage_weight = float(max(0.0, bess_arbitrage_weight))
        self.grid_cost_saving_weight = float(max(0.0, grid_cost_saving_weight))
        self.economic_reward_weight = float(max(0.0, economic_reward_weight))
        self.safety_reward_weight = float(max(0.0, safety_reward_weight))
        
        self.psh_config_dict = psh_config
        self.bess_configs_list = bess_configs
        
        self._init_energy_storages(psh_config, bess_configs)
        self._setup_spaces()
        self._psh_initial_upper_energy = float(self.psh.upper_energy)
        self._bess_initial_energies = [bess.current_soc * bess.capacity for bess in self.bess_units]
        self.episode_price_sum = 0.0
        self.episode_price_count = 0
        self.episode_price_max = -np.inf
        
        self.current_step = 0
        self.current_time = 0
        self.episode_start_idx = 0
        
        self.voltage_history = []
        self.reward_history = []
        self.action_history = []
        self.renewable_consumption_history = []
        self.curtailment_history = []
        
        # V7.0: RL-ADN标准奖励参数
        self.voltage_target_pu = 1.0
        self.voltage_band_pu = 0.05
        self.voltage_penalty_scale = 600.0
        self.curtailment_penalty_scale = 20.0
        # 使用相对无储能基线的调度收益后，奖励尺度明显缩小，可保留更强学习信号。
        self.reward_scale = 20.0
        self.default_price_reference = float(self.price_data.median())

    def set_domain_randomization(self, enabled: bool):
        """在运行时切换域随机化（评估时建议关闭）。"""
        self.apply_domain_randomization = bool(enabled)
    
    def _init_energy_storages(self, psh_config: Optional[Dict], bess_configs: Optional[List[Dict]]):
        """初始化储能系统"""
        if psh_config is None:
            psh_config = {
                'unit_id': 1, 'node_id': 34,
                'rated_generation_power': 0.2, 'rated_pumping_power': 0.2,
                'upper_reservoir_capacity': 1.0, 'lower_reservoir_capacity': 1.0,
                'upper_reservoir_min': 0.1, 'lower_reservoir_min': 0.1,
                'upper_reservoir_max': 0.9, 'lower_reservoir_max': 0.9,
                'generation_efficiency': 0.90, 'pumping_efficiency': 0.90,
                'initial_upper_soc': 0.5, 'initial_lower_soc': 0.5,
                'min_daily_cycles': 2, 'max_daily_cycles': 4,
                'min_operation_duration': 8, 'max_operation_duration': 24,
            }
        
        if bess_configs is None:
            bess_configs = [
                {'unit_id': 2, 'node_id': 16, 'max_power': 0.10, 'capacity': 0.4,
                 'min_soc': 0.1, 'max_soc': 0.9, 'charge_efficiency': 0.95,
                 'discharge_efficiency': 0.95, 'initial_soc': 0.5, 'ramp_rate_limit': 1.0, 'degradation_cost': 0.0},
                {'unit_id': 3, 'node_id': 27, 'max_power': 0.10, 'capacity': 0.4,
                 'min_soc': 0.1, 'max_soc': 0.9, 'charge_efficiency': 0.95,
                 'discharge_efficiency': 0.95, 'initial_soc': 0.5, 'ramp_rate_limit': 1.0, 'degradation_cost': 0.0},
            ]
        
        self.psh = PumpedStorageUnit(**psh_config, time_step=self.time_step)
        self.bess_units = []
        for config in bess_configs:
            self.bess_units.append(BatteryEnergyStorageSystem(**config, time_step=self.time_step))
        
        self.n_bess = len(self.bess_units)
    
    def _setup_spaces(self):
        """设置状态空间"""
        psh_state_dim = len(self.psh.get_state())
        bess_state_dim = sum(len(bess.get_state()) for bess in self.bess_units)
        self.state_dim = self.n_nodes + 1 + psh_state_dim + bess_state_dim + 1
        # [psh_discrete, psh_power, bess_1, ..., bess_n]
        self.action_dim = 2 + self.n_bess
    
    def reset(self, start_idx: Optional[int] = None, reset_psh_storage: bool = False) -> np.ndarray:
        """
        重置环境 - V7.0: PSH不重置库容状态（默认）
        """
        if start_idx is None:
            max_start = len(self.load_data) - self.episode_length - 1
            self.episode_start_idx = np.random.randint(0, max(1, max_start)) if max_start > 0 else 0
        else:
            self.episode_start_idx = start_idx
        
        self.current_step = 0
        self.current_time = self.episode_start_idx
        
        # V7.1: PSH不重置库容（SOC保持），但重置日循环计数
        if reset_psh_storage:
            self.psh.reset()  # 完全重置
        else:
            self.psh.reset_daily_cycles()  # 只重置日循环计数，保持SOC
        self._psh_initial_upper_energy = float(self.psh.upper_energy)
        
        # BESS重置
        for bess in self.bess_units:
            bess.reset()
        self._bess_initial_energies = [bess.current_soc * bess.capacity for bess in self.bess_units]
        self.episode_price_sum = 0.0
        self.episode_price_count = 0
        self.episode_price_max = -np.inf
        
        self.voltage_history = []
        self.reward_history = []
        self.action_history = []
        self.renewable_consumption_history = []
        self.curtailment_history = []
        
        self.last_voltages = self._compute_voltages_no_storage()
        
        return self._get_state()
    
    def _compute_voltages_no_storage(self) -> np.ndarray:
        """运行潮流计算(无储能注入)获取节点电压"""
        self.power_flow.reset_slack_voltage()
        load_p = self.load_data.iloc[self.current_time].values[:self.n_nodes]
        renewable_p = self.renewable_data.iloc[self.current_time].values[:self.n_nodes]
        
        net_load = load_p - renewable_p
        q_load = np.zeros(self.n_nodes)
        q_inject = np.zeros(self.n_nodes)
        p_inject = np.zeros(self.n_nodes)
        
        p_load = np.maximum(0, net_load)
        p_inject_adj = np.maximum(0, -net_load)
        
        V, _, converged, _ = self.power_flow.solve(p_load, q_load, p_inject_adj, q_inject)
        
        if not converged:
            V = self.last_voltages.copy() if hasattr(self, 'last_voltages') else np.ones(self.n_nodes)
        
        return V.astype(np.float32)
    
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, Dict]:
        """执行动作"""
        self.power_flow.reset_slack_voltage()
        action = np.array(action, dtype=np.float32).flatten()
        psh_discrete = int(np.clip(action[0], 0, 2)) if action.size > 0 else int(PSHAction.STOP)
        psh_power = float(np.clip(action[1], 0.0, 1.0)) if action.size > 1 else 0.0

        bess_actions = np.zeros(self.n_bess, dtype=np.float32)
        if action.size > 2:
            n_available = min(self.n_bess, action.size - 2)
            bess_actions[:n_available] = np.clip(action[2:2 + n_available], -1.0, 1.0)

        self.action_history.append(np.concatenate(([psh_discrete, psh_power], bess_actions)))
        
        # 执行PSH动作
        psh_power_output, psh_info = self.psh.step(psh_discrete, psh_power, self.current_time)
        # V7.2: 记录PSH实际执行的动作（而非原始传入动作）
        # psh_info['discrete_action'] 已由PSH step设置为实际执行值
        
        # 获取当前时刻数据
        load_p = self.load_data.iloc[self.current_time].values[:self.n_nodes]
        renewable_p = self.renewable_data.iloc[self.current_time].values[:self.n_nodes]
        base_price = self.price_data.iloc[self.current_time]
        
        # 域随机化
        if self.enable_domain_randomization and self.apply_domain_randomization:
            pv_noise = np.random.normal(1.0, self.pv_noise_std, size=renewable_p.shape)
            renewable_p = renewable_p * np.clip(pv_noise, 0.7, 1.3)
            price_noise = np.random.normal(1.0, self.price_noise_std)
            price = base_price * max(0.5, price_noise)
        else:
            price = base_price

        self.episode_price_sum += float(price)
        self.episode_price_count += 1
        self.episode_price_max = max(float(self.episode_price_max), float(price))

        bess_actions, bess_action_correction = self._apply_bess_surplus_charging(
            requested_actions=bess_actions,
            load_p=load_p,
            renewable_p=renewable_p,
        )

        # 执行BESS动作
        bess_powers = []
        bess_socs = []
        bess_degradation_cost = 0.0
        for i, bess in enumerate(self.bess_units):
            power, soc, info = bess.step(float(bess_actions[i]))
            bess_powers.append(power)
            bess_socs.append(soc)
            bess_degradation_cost += float(info.get('degradation_cost', 0.0))
        
        total_renewable = np.sum(renewable_p)
        
        # 无功功率为0
        node_q_load = np.zeros(self.n_nodes)
        node_q_inject = np.zeros(self.n_nodes)
        
        # 调度前(无储能)
        net_load = load_p - renewable_p
        p_load_no_storage = np.maximum(0, net_load)
        p_inject_no_storage = np.maximum(0, -net_load)
        
        _, _, converged_before, import_before = self.power_flow.solve(
            p_load_no_storage, node_q_load, p_inject_no_storage, node_q_inject
        )
        
        # 调度后(有储能)
        node_p_load = np.maximum(0, net_load)
        node_p_inject = np.maximum(0, -net_load).copy()
        
        # PSH功率注入
        psh_node_idx = self.psh.node_id - 1
        if psh_node_idx < self.n_nodes:
            if psh_power_output > 0:  # 发电 -> 注入电网
                node_p_inject[psh_node_idx] += psh_power_output
            elif psh_power_output < 0:  # 抽水 -> 从电网取电
                node_p_load[psh_node_idx] += abs(psh_power_output)
        
        # BESS功率注入
        for bess, power in zip(self.bess_units, bess_powers):
            bess_node_idx = bess.node_id - 1
            if bess_node_idx < self.n_nodes:
                if power > 0:  # 放电 -> 注入电网
                    node_p_inject[bess_node_idx] += power
                elif power < 0:  # 充电 -> 从电网取电
                    node_p_load[bess_node_idx] += abs(power)
        
        # 运行潮流
        V_after, _, converged_after, import_after = self.power_flow.solve(
            node_p_load, node_q_load, node_p_inject, node_q_inject
        )

        V_after, converged_after, import_after, voltage_control_info = self._apply_voltage_safety_control(
            node_p_load,
            node_q_load,
            node_p_inject,
            node_q_inject,
            V_after,
            converged_after,
            import_after,
        )
        
        self.last_voltages = V_after.copy().astype(np.float32)
        
        # 检查电压越限
        v_violations, v_violation_mag = self.power_flow.check_voltage_violations(V_after)
        
        # 可再生能源消纳率
        total_load = np.sum(load_p)
        renewable_to_load = min(total_renewable, total_load)
        renewable_surplus = max(0, total_renewable - renewable_to_load)
        total_charge_capacity = sum(max(0, -p) for p in bess_powers) + max(0, -psh_power_output)
        renewable_to_storage = min(renewable_surplus, total_charge_capacity)
        curtailment = max(0, renewable_surplus - renewable_to_storage)
        renewable_consumed = renewable_to_load + renewable_to_storage

        psh_terminal_soc_penalty = 0.0
        psh_terminal_energy_delta_mwh = 0.0
        terminal_soc_penalty = 0.0
        terminal_soc_delta_mwh = 0.0
        terminal_energy_price = 0.0
        done = self.current_step + 1 >= self.episode_length
        if done:
            avg_price = self.episode_price_sum / max(self.episode_price_count, 1)
            if not np.isfinite(avg_price):
                avg_price = self.default_price_reference
            terminal_energy_price = max(
                0.0,
                float(self.default_price_reference),
                float(avg_price),
                float(self.episode_price_max) if np.isfinite(self.episode_price_max) else float(avg_price),
            )

            if self.enable_psh_soc_neutrality:
                initial_upper_energy = float(getattr(self, '_psh_initial_upper_energy', self.psh.upper_energy))
                current_upper_energy = float(self.psh.upper_energy)
                psh_terminal_energy_delta_mwh = current_upper_energy - initial_upper_energy
                psh_terminal_soc_penalty = (
                    -self.psh_soc_neutrality_weight
                    * float(terminal_energy_price)
                    * abs(float(psh_terminal_energy_delta_mwh))
                )

            if self.enable_bess_soc_neutrality and self.n_bess > 0:
                for i, bess in enumerate(self.bess_units):
                    initial_energy = (
                        self._bess_initial_energies[i]
                        if i < len(self._bess_initial_energies)
                        else bess.initial_soc * bess.capacity
                    )
                    current_energy = bess.current_soc * bess.capacity
                    terminal_soc_delta_mwh += current_energy - initial_energy

                terminal_soc_penalty = (
                    -self.bess_soc_neutrality_weight
                    * float(terminal_energy_price)
                    * abs(float(terminal_soc_delta_mwh))
                )

        # RL-ADN经济安全奖励：经济项统一包含储能价差收益与日末能量中性成本
        reward, reward_breakdown = self._calculate_reward_rl_adn(
            price=price,
            import_before=import_before,
            import_after=import_after,
            V=V_after,
            converged=converged_after,
            curtailment=curtailment,
            bess_degradation_cost=bess_degradation_cost,
            psh_power=psh_power_output,
            bess_powers=bess_powers,
            psh_terminal_soc_penalty=psh_terminal_soc_penalty,
            bess_terminal_soc_penalty=terminal_soc_penalty,
            terminal_energy_price=terminal_energy_price,
        )

        self.current_step += 1
        self.current_time += 1

        reward_breakdown['psh_terminal_soc_penalty'] = float(psh_terminal_soc_penalty)
        reward_breakdown['psh_terminal_energy_delta_mwh'] = float(psh_terminal_energy_delta_mwh)
        reward_breakdown['bess_terminal_soc_penalty'] = float(terminal_soc_penalty)
        reward_breakdown['bess_terminal_energy_delta_mwh'] = float(terminal_soc_delta_mwh)
        reward_breakdown['terminal_energy_price'] = float(terminal_energy_price)

        self.voltage_history.append(V_after.copy())
        self.reward_history.append(reward)
        self.renewable_consumption_history.append(renewable_consumed)
        self.curtailment_history.append(curtailment)
        
        next_state = self._get_state()
        
        info = {
            'voltage': V_after,
            'v_violations': v_violations,
            'v_violation_magnitude': np.sum(v_violation_mag),
            'v_violation_count': len(v_violations),
            'import_before': import_before,
            'import_after': import_after,
            'saved_power': import_before - import_after,
            'psh_power': psh_power_output,
            'psh_discrete_action': int(psh_info.get('discrete_action', psh_discrete)),
            'psh_requested_action': psh_discrete,
            'psh_power_ratio': psh_power,
            'psh_upper_soc': psh_info['upper_soc'],
            'psh_lower_soc': psh_info['lower_soc'],
            'psh_mode': psh_info['mode'],
            'psh_constraint_violated': psh_info.get('is_constraint_violated', False),
            'psh_operation_rule_violated': psh_info.get('is_operation_rule_violated', False),
            'psh_reservoir_limited_stop': psh_info.get('is_reservoir_limited_stop', False),
            'psh_action_modified': psh_info.get('action_modified', False),
            'psh_terminal_soc_penalty': float(psh_terminal_soc_penalty),
            'psh_terminal_energy_delta_mwh': float(psh_terminal_energy_delta_mwh),
            'terminal_energy_price': float(terminal_energy_price),
            'bess_requested_actions': bess_action_correction['requested_actions'],
            'bess_applied_actions': bess_action_correction['applied_actions'],
            'bess_powers': bess_powers,
            'bess_socs': bess_socs,
            'bess_degradation_cost': bess_degradation_cost,
            'bess_surplus_charging': bess_action_correction,
            'bess_terminal_soc_penalty': float(terminal_soc_penalty),
            'bess_terminal_energy_delta_mwh': float(terminal_soc_delta_mwh),
            'voltage_control': voltage_control_info,
            'converged': converged_after,
            'price': price,
            'base_price': base_price,
            'voltage_mean': np.mean(V_after),
            'voltage_std': np.std(V_after),
            'voltage_min': np.min(V_after),
            'voltage_max': np.max(V_after),
            'renewable_total': total_renewable,
            'renewable_consumed': renewable_consumed,
            'curtailment': curtailment,
            'load_total': np.sum(load_p),
            'reward_breakdown': reward_breakdown,
        }
        
        return next_state, reward, done, info
    
    def _get_state(self) -> np.ndarray:
        """获取当前状态"""
        voltage_norm = self.last_voltages / 1.1
        
        price = self.price_data.iloc[self.current_time]
        
        psh_state = self.psh.get_state()
        
        bess_states = []
        for bess in self.bess_units:
            bess_states.extend(bess.get_state())
        
        hour = (self.current_time % 96) / 96.0
        
        price_norm = price / 100.0
        
        state = np.concatenate([
            voltage_norm.astype(np.float32),
            [price_norm],
            psh_state,
            bess_states,
            [hour]
        ])
        
        return state

    def _apply_bess_surplus_charging(
        self,
        requested_actions: np.ndarray,
        load_p: np.ndarray,
        renewable_p: np.ndarray,
    ) -> Tuple[np.ndarray, Dict[str, object]]:
        """
        Apply a lightweight correction so BESS can absorb renewable surplus instead of idling/discharging.
        This is a safety-oriented correction layer similar in spirit to voltage safety control.
        """
        requested = np.array(requested_actions, dtype=np.float32).copy()
        applied = requested.copy()
        info: Dict[str, object] = {
            'enabled': bool(self.enable_bess_surplus_charging),
            'triggered': False,
            'renewable_surplus_mw': 0.0,
            'requested_actions': requested.tolist(),
            'applied_actions': applied.tolist(),
        }

        if not self.enable_bess_surplus_charging or self.n_bess == 0:
            return applied, info

        renewable_surplus = max(0.0, float(np.sum(renewable_p) - np.sum(load_p)))
        info['renewable_surplus_mw'] = renewable_surplus
        if renewable_surplus <= 1e-6:
            return applied, info

        remaining_surplus = renewable_surplus
        for i, bess in enumerate(self.bess_units):
            if remaining_surplus <= 1e-6:
                break
            if bess.current_soc >= bess.max_soc - 1e-6:
                continue

            max_power = max(float(bess.max_power), 1e-6)
            forced_ratio = min(1.0, remaining_surplus / max_power)
            forced_action = -forced_ratio  # negative action means charge for BESS
            applied[i] = min(applied[i], forced_action)
            remaining_surplus = max(0.0, remaining_surplus - forced_ratio * max_power)

        info['triggered'] = bool(np.any(applied < requested - 1e-6))
        info['applied_actions'] = applied.tolist()
        return applied, info

    def _apply_voltage_safety_control(
        self,
        node_p_load: np.ndarray,
        node_q_load: np.ndarray,
        node_p_inject: np.ndarray,
        node_q_inject: np.ndarray,
        V: np.ndarray,
        converged: bool,
        import_power: float,
    ) -> Tuple[np.ndarray, bool, float, Dict[str, float]]:
        """Use substation voltage regulation as a safety layer after storage dispatch."""
        lower = float(np.min(self.power_flow.v_min))
        upper = float(np.max(self.power_flow.v_max))
        info = {
            'enabled': bool(self.enable_voltage_safety),
            'activated': False,
            'slack_vm_pu': float(self.power_flow.slack_vm_pu),
            'tap_deviation': 0.0,
            'iterations': 0,
            'min_voltage_before': float(np.min(V)),
            'max_voltage_before': float(np.max(V)),
            'min_voltage_after': float(np.min(V)),
            'max_voltage_after': float(np.max(V)),
        }

        if not self.enable_voltage_safety or self.power_flow.net is None:
            return V, converged, import_power, info

        vm = self.nominal_slack_voltage
        min_v = float(np.min(V))
        max_v = float(np.max(V))

        for iteration in range(12):
            if min_v >= lower and max_v <= upper:
                break

            if min_v < lower:
                delta = (lower - min_v) + self.voltage_safety_margin
                vm = min(upper, vm + max(delta, 0.002))
            elif max_v > upper:
                delta = (max_v - upper) + self.voltage_safety_margin
                vm = max(lower, vm - max(delta, 0.002))

            self.power_flow.set_slack_voltage(vm)
            V, _, converged, import_power = self.power_flow.solve(
                node_p_load, node_q_load, node_p_inject, node_q_inject
            )
            min_v = float(np.min(V))
            max_v = float(np.max(V))
            info['activated'] = True
            info['iterations'] = iteration + 1

            if vm in (lower, upper) and (min_v < lower or max_v > upper):
                break

        info['slack_vm_pu'] = float(self.power_flow.slack_vm_pu)
        info['tap_deviation'] = abs(info['slack_vm_pu'] - self.nominal_slack_voltage)
        info['min_voltage_after'] = float(np.min(V))
        info['max_voltage_after'] = float(np.max(V))
        return V, converged, import_power, info
    
    def _calculate_reward_rl_adn(
        self,
        price,
        import_before,
        import_after,
        V,
        converged,
        curtailment: float = 0.0,
        bess_degradation_cost: float = 0.0,
        psh_power: float = 0.0,
        bess_powers: Optional[List[float]] = None,
        psh_terminal_soc_penalty: float = 0.0,
        bess_terminal_soc_penalty: float = 0.0,
        terminal_energy_price: float = 0.0,
    ) -> Tuple[float, Dict[str, float]]:
        """
        Reward = economic part + safety part.
        Economic part contains grid-cost saving, PSH/BESS arbitrage revenue,
        curtailment/degradation costs, and terminal energy-neutrality costs.

        Hard constraints (PSH operation rules, reservoir limits, voltage safety control)
        are handled by the environment, not by reward shaping.
        """
        # 1. 经济部分: 购电成本节省、储能充放电电价结算收益、弃电成本、退化成本、日末能量中性成本
        # 只奖励储能动作带来的边际收益，避免不可控负荷成本淹没学习信号。
        grid_purchase_cost_before = float(price) * float(max(0.0, import_before)) * self.time_step
        grid_purchase_cost_after = float(price) * float(max(0.0, import_after)) * self.time_step
        grid_cost_saving = grid_purchase_cost_before - grid_purchase_cost_after
        weighted_grid_cost_saving = self.grid_cost_saving_weight * grid_cost_saving
        curtailment_cost = self.curtailment_penalty_scale * float(max(0.0, curtailment)) * self.time_step
        degradation_cost = float(max(0.0, bess_degradation_cost))

        psh_gen_mwh = max(0.0, float(psh_power)) * self.time_step
        psh_pump_mwh = max(0.0, -float(psh_power)) * self.time_step
        psh_signed_energy_mwh = float(psh_power) * self.time_step
        psh_arbitrage_revenue = self.psh_arbitrage_weight * float(price) * psh_signed_energy_mwh

        if bess_powers is None:
            bess_powers = []
        bess_discharge_mwh = sum(max(0.0, float(p)) for p in bess_powers) * self.time_step
        bess_charge_mwh = sum(max(0.0, -float(p)) for p in bess_powers) * self.time_step
        bess_signed_energy_mwh = sum(float(p) for p in bess_powers) * self.time_step
        bess_arbitrage_revenue = self.bess_arbitrage_weight * float(price) * bess_signed_energy_mwh

        terminal_soc_penalty_total = float(psh_terminal_soc_penalty) + float(bess_terminal_soc_penalty)
        economic_reward = (
            weighted_grid_cost_saving
            + psh_arbitrage_revenue
            + bess_arbitrage_revenue
            + terminal_soc_penalty_total
            - curtailment_cost
            - degradation_cost
        )

        # 2. 安全部分: 只惩罚安全层后仍存在的电压越限和潮流不收敛
        voltage_violation = np.maximum(
            0.0,
            np.abs(np.asarray(V, dtype=np.float64) - self.voltage_target_pu) - self.voltage_band_pu,
        )
        voltage_penalty = -self.voltage_penalty_scale * float(np.sum(voltage_violation ** 2))
        convergence_penalty = -5.0 if not converged else 0.0
        safety_reward = voltage_penalty + convergence_penalty

        weighted_economic_reward = self.economic_reward_weight * economic_reward
        weighted_safety_reward = self.safety_reward_weight * safety_reward
        raw_reward = weighted_economic_reward + weighted_safety_reward
        reward = raw_reward / self.reward_scale
        
        if np.isnan(reward) or np.isinf(reward):
            reward = -1.0
        
        reward = float(np.clip(reward, -20.0, 20.0))
        reward_breakdown = {
            'economic_reward': float(economic_reward),
            'safety_reward': float(safety_reward),
            'economic_reward_weight': float(self.economic_reward_weight),
            'safety_reward_weight': float(self.safety_reward_weight),
            'weighted_economic_reward': float(weighted_economic_reward),
            'weighted_safety_reward': float(weighted_safety_reward),
            'grid_purchase_cost_before': float(grid_purchase_cost_before),
            'grid_purchase_cost_after': float(grid_purchase_cost_after),
            'grid_purchase_cost': float(grid_purchase_cost_after),
            'grid_cost_saving': float(grid_cost_saving),
            'grid_cost_saving_weight': float(self.grid_cost_saving_weight),
            'weighted_grid_cost_saving': float(weighted_grid_cost_saving),
            'storage_settlement_price': float(price),
            'psh_arbitrage_weight': float(self.psh_arbitrage_weight),
            'bess_arbitrage_weight': float(self.bess_arbitrage_weight),
            'psh_arbitrage_revenue': float(psh_arbitrage_revenue),
            'bess_arbitrage_revenue': float(bess_arbitrage_revenue),
            'storage_arbitrage_revenue': float(psh_arbitrage_revenue + bess_arbitrage_revenue),
            'psh_gen_mwh': float(psh_gen_mwh),
            'psh_pump_mwh': float(psh_pump_mwh),
            'psh_signed_energy_mwh': float(psh_signed_energy_mwh),
            'bess_discharge_mwh': float(bess_discharge_mwh),
            'bess_charge_mwh': float(bess_charge_mwh),
            'bess_signed_energy_mwh': float(bess_signed_energy_mwh),
            'terminal_soc_penalty_total': float(terminal_soc_penalty_total),
            'terminal_energy_price': float(terminal_energy_price),
            'psh_soc_neutrality_weight': float(self.psh_soc_neutrality_weight),
            'bess_soc_neutrality_weight': float(self.bess_soc_neutrality_weight),
            'curtailment_cost': float(curtailment_cost),
            'curtailment_penalty_scale': float(self.curtailment_penalty_scale),
            'degradation_cost': float(degradation_cost),
            'voltage_penalty': float(voltage_penalty),
            'voltage_penalty_scale': float(self.voltage_penalty_scale),
            'convergence_penalty': float(convergence_penalty),
            'reward_scale': float(self.reward_scale),
            'raw_reward': float(raw_reward),
            'scaled_reward': float(reward),
        }
        
        return reward, reward_breakdown
    
    def get_storage_states(self) -> Dict:
        """获取所有储能系统的状态"""
        states = {
            'psh': {
                'upper_soc': self.psh.upper_soc,
                'lower_soc': self.psh.lower_soc,
                'power': self.psh.current_power,
                'mode': self.psh.current_mode,
                'daily_cycles': self.psh.daily_cycle_count,
                'fatigue_factor': getattr(self.psh, 'fatigue_factor', 1.0),
            },
            'bess': []
        }
        for bess in self.bess_units:
            states['bess'].append({
                'soc': bess.current_soc,
                'power': bess.current_power,
                'total_cycled': getattr(bess, 'total_energy_cycled', 0),
            })
        return states
