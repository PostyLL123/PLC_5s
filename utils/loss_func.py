import torch
import torch.nn as nn
import torch.nn.functional as F

#2025.11.05 新增smooth项，相比原有的一阶项，看看二阶项能不能让结果更平滑
import torch
import torch.nn as nn

class custom_loss(nn.Module):
    
    def __init__(self, y_scaler, r_rmse=0.8, r_mae=0.5, r_mask1=0.8, r_mask2=0.5, r_smooth=0.4,
                 range_min=7.5, range_max=10.5, temperature=2.0):
        """
        初始化损失函数的超参数。
        
        参数:
        y_scaler: 目标变量的 StandardScaler (用于将标签还原为物理值)
        r_rmse (float): RMSE 的权重
        r_mae (float): MAE 的权重
        r_mask1 (float): 重点物理区间 (Masked) MAE 的权重
        r_mask2 (float): Trend MAE 的权重
        r_smooth (float): 平滑度 (二阶差分) 惩罚的权重
        range_min (float): 重点关注的物理风速下限 (例如 7.5 m/s)
        range_max (float): 重点关注的物理风速上限 (例如 10.5 m/s)
        temperature (float): 软边缘的平滑系数，值越大边缘越陡峭
        """
        super(custom_loss, self).__init__()
        
        # 注册权重和范围参数
        self.r_rmse = r_rmse
        self.r_mae = r_mae
        self.r_mask1 = r_mask1
        self.r_mask2 = r_mask2
        self.r_smooth = r_smooth
        self.range_min = range_min
        self.range_max = range_max
        self.temperature = temperature
        self.eps = 1e-6
        
        # 提取归一化参数，准备用于反向计算物理真实值
        self.mean = torch.tensor(y_scaler.mean_).float()
        self.std = torch.tensor(y_scaler.scale_).float()

    def forward(self, y_pred, y_true):
        # 0. 维度强制对齐防御
        if y_pred.dim() == 3: y_pred = y_pred.squeeze(-1)
        if y_true.dim() == 3: y_true = y_true.squeeze(-1)
        
        device = y_true.device

        # 1. 计算 MAE
        mae = torch.mean(torch.abs(y_true - y_pred))
        
        # 2. 计算 RMSE
        rmse = torch.sqrt(torch.mean(torch.square(y_true - y_pred)))
        
        # ==========================================
        # 3. 计算基于物理风速的 Soft Masked MAE
        # ==========================================
        # 将标准化的 y_true 还原为物理真实风速 (m/s)
        y_true_physical = y_true * self.std.to(device) + self.mean.to(device)
        
        # 构建软边缘 Mask (使用 Sigmoid 替代生硬的 >= 和 <=)
        mask_in = torch.sigmoid((y_true_physical - self.range_min) * self.temperature)
        mask_out = torch.sigmoid((self.range_max - y_true_physical) * self.temperature)
        soft_mask = mask_in * mask_out # 只有在区间内，乘积才会接近 1
        
        abs_error = torch.abs(y_true - y_pred)
        # 用 soft_mask 对 error 进行加权
        masked_mae1 = torch.mean(abs_error * soft_mask)
        
        # 4. 计算 Trend MAE (趋势 MAE，一阶差分)
        diff_y_true = y_true[:, 1:] - y_true[:, :-1]
        diff_y_pred = y_pred[:, 1:] - y_pred[:, :-1]
        trend_mae = torch.mean(torch.abs(diff_y_true - diff_y_pred))

        # 5. 计算 Smoothness Loss (平滑度惩罚，二阶差分)
        smoothness_loss = 0.0
        if y_pred.shape[1] > 2:
            pred_wind = y_pred # [Batch, SeqLen]
            true_wind = y_true
            
            # 一阶差分 [Batch, SeqLen-1]
            diff1_pred = pred_wind[:, 1:] - pred_wind[:, :-1]
            diff1_true = true_wind[:, 1:] - true_wind[:, :-1]
            
            # 二阶差分 [Batch, SeqLen-2]
            diff2_pred = diff1_pred[:, 1:] - diff1_pred[:, :-1]
            diff2_true = diff1_true[:, 1:] - diff1_true[:, :-1]
            
            smoothness_loss = torch.mean(torch.abs(diff2_true - diff2_pred))
        
        # 6. 计算加权总损失
        loss = (self.r_mae * mae + 
                self.r_rmse * rmse + 
                self.r_mask1 * masked_mae1 + 
                self.r_mask2 * trend_mae +
                self.r_smooth * smoothness_loss)
                
        return loss
    

class TrendAwareLoss(nn.Module):
    def __init__(self, alpha=1.0, beta=1.0, huber_delta=1.0):
        """
        参数:
        alpha: 数值误差的权重 (默认 1.0)
        beta:  趋势(差分)误差的权重 (建议设大一点，如 1.0 或 2.0，以强调趋势)
        huber_delta: Huber Loss 的阈值，控制对大风异常值的敏感度
        """
        super(TrendAwareLoss, self).__init__()
        self.alpha = alpha
        self.beta = beta
        self.huber_delta = huber_delta

    def forward(self, pred, target):
        """
        假设输入形状为 (Batch_Size, Sequence_Length) 或 (Batch, Seq, Features)
        """
        
        # 1. 计算基础数值误差 (使用 Huber Loss 抗大风异常值)
        # reduction='mean' 会计算平均值
        value_loss = F.huber_loss(pred, target, delta=self.huber_delta, reduction='mean')
        
        # 2. 计算一阶差分 (趋势/斜率)
        # pred[:, 1:] - pred[:, :-1] 计算的是相邻时间步的差值
        # 也就是计算 v(t) - v(t-1)
        pred_diff = pred[:, 1:] - pred[:, :-1]
        target_diff = target[:, 1:] - target[:, :-1]
        
        # 3. 计算趋势误差 (这里也可以用 L1 或 Huber)
        # 使用 L1 Loss 对趋势误差更敏感，强迫模型拟合急剧变化
        trend_loss = F.l1_loss(pred_diff, target_diff, reduction='mean')
        
        # 4. 组合损失
        total_loss = self.alpha * value_loss + self.beta * trend_loss
        
        return total_loss
    

class AdvancedTrendLoss(nn.Module):
    def __init__(self, 
                 alpha=5.0,       # 基础数值误差权重
                 beta=2000.0,        # 趋势方向惩罚权重 (Trend)
                 gamma=20.0,       # 幅度/变率误差权重 (Magnitude)
                 critical_weight=3.0, # 关键风速区 (7-12m/s) 的额外加权
                 critical_range=(7.0, 12.0)):
        super(AdvancedTrendLoss, self).__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.critical_weight = critical_weight
        self.c_min, self.c_max = critical_range

    def forward(self, pred, target):
        """
        pred, target: [Batch, SeqLen, 1] or [Batch, SeqLen]
        """
        # 1. 基础数值误差 (带关键区加权)
        # --------------------------------------------
        mse = (pred - target) ** 2
        
        # 创建权重矩阵，初始为 1
        weights = torch.ones_like(target)
        
        # 找到关键风速区 (7-12m/s)，给予更高权重
        # 理由：这个区域功率曲线最陡，风速的一点点误差都会导致功率大偏差
        mask_critical = (target >= self.c_min) & (target <= self.c_max)
        weights[mask_critical] = self.critical_weight
        
        # 计算加权 MSE
        loss_value = (mse * weights).mean()

        # 2. 变率/趋势计算 (Diff)
        # --------------------------------------------
        # 计算一阶差分: P_t - P_{t-1}
        # 注意：对于第0步，我们没有 t-1 的预测值，通常舍弃或用0填充
        # 这里我们计算 pred[:, 1:] - pred[:, :-1]
        pred_diff = pred[:, 1:] - pred[:, :-1]
        target_diff = target[:, 1:] - target[:, :-1]

        # 3. 趋势方向损失 (Trend Direction Loss)
        # --------------------------------------------
        # 核心思想：如果 target_diff * pred_diff < 0，说明方向反了
        # 使用 ReLU 让同向时 Loss=0，反向时 Loss = |diff_prod|
        # 加上一个小的 eps 防止零梯度
        trend_prod = pred_diff * target_diff
        loss_direction = F.relu(-trend_prod).mean()

        # 4. 趋势幅度损失 (Magnitude/Diff Loss)
        # --------------------------------------------
        # 这就是你想要的 "Ratio" 的另一面：希望变率的大小尽可能一致
        # 使用 L1 Loss 对齐变化的幅度
        loss_magnitude = F.l1_loss(pred_diff, target_diff)

        # 5. 总损失聚合
        
        # --------------------------------------------
        total_loss = (self.alpha * loss_value + 
                      self.beta * loss_direction + 
                      self.gamma * loss_magnitude)
        #print(f'alpha: {self.alpha * loss_value}; beta: {self.beta * loss_direction}; gamma {self.gamma * loss_magnitude}')
        return total_loss

import torch
import torch.nn as nn

import torch
import torch.nn as nn

class DistillationLoss(nn.Module):
    """
    非对称蒸馏损失函数
    支持学生和老师输出长度不一致的情况（自动切片对齐）。
    
    Formula:
    Loss = alpha * Hard_Loss(Student, True) + (1 - alpha) * Soft_Loss(Student, Teacher)
    """
    def __init__(self, alpha=0.5, base_loss_fn=None):
        super(DistillationLoss, self).__init__()
        self.alpha = alpha
        # 基础损失函数，默认使用 L1 Loss (MAE)，也可以改为 MSELoss
        self.loss_fn = base_loss_fn if base_loss_fn else nn.L1Loss()

    def forward(self, student_pred, teacher_pred, true_target):
        """
        Args:
            student_pred: [Batch, S_out, 1] (例如 5步)
            teacher_pred: [Batch, T_out, 1] (例如 14步)
            true_target:  [Batch, T_out, 1] (例如 14步，原始标签)
        Returns:
            total_loss: 混合损失
            hard_loss:  学生 vs 真实值
            soft_loss:  学生 vs 老师
        """
        # 0. 维度对齐检查 (新增修复)
        # 某些 Dataloader 或 Model 输出可能是 [Batch, Len]，而不是 [Batch, Len, 1]
        # 为了切片逻辑统一，这里强制升维到 3D
        if student_pred.dim() == 2:
            student_pred = student_pred.unsqueeze(-1)
        if teacher_pred.dim() == 2:
            teacher_pred = teacher_pred.unsqueeze(-1)
        if true_target.dim() == 2:
            true_target = true_target.unsqueeze(-1)

        # 1. 获取学生的预测步长 (e.g., 5)
        student_steps = student_pred.shape[1]
        
        # 2. 对齐：切片截取老师预测和真实标签的前 N 步
        # 老师可能预测了14步，我们只取前5步作为 Soft Target
        # 因为已经保证了都是3D张量，所以使用 [:, :steps, :] 是安全的
        teacher_soft_target = teacher_pred[:, :student_steps, :]
        true_hard_target = true_target[:, :student_steps, :]
        
        # 3. 计算 Hard Loss (学生 vs 真实值)
        # 这保证学生模型不会偏离物理事实太远
        hard_loss = self.loss_fn(student_pred, true_hard_target)
        
        # 4. 计算 Soft Loss (学生 vs 老师)
        # 学生模仿老师的"去噪"后的输出
        soft_loss = self.loss_fn(student_pred, teacher_soft_target)
        
        # 5. 加权求和
        total_loss = self.alpha * hard_loss + (1 - self.alpha) * soft_loss
        
        return total_loss, hard_loss, soft_loss

import torch
import torch.nn as nn

class DILATELoss(nn.Module):
    def __init__(self, alpha=0.5, gamma=0.01, device='cuda'):
        """
        真正的 DILATE 损失函数 (纯 PyTorch 原生实现, 适用于 L<50 的短序列)
        
        参数:
            alpha: 权重平衡系数。alpha 控制 Shape, (1-alpha) 控制 Time。
            gamma: Soft-DTW 的平滑系数。越小越接近真实的 DTW，但梯度越容易爆炸；通常取 0.01~0.1。
            device: 运算设备。
        """
        super(DILATELoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.device = device

    def soft_dtw_forward(self, D):
        """
        执行 Soft-DTW 的动态规划前向计算
        D: 距离矩阵, shape (Batch, L, L)
        """
        B, N, M = D.shape
        # 初始化 DP 矩阵 (N+1, M+1)，第一行第一列设为正无穷
        R = torch.zeros((B, N + 1, M + 1), device=self.device, dtype=D.dtype)
        R[:, 0, 1:] = 1e5
        R[:, 1:, 0] = 1e5
        R[:, 0, 0] = 0.0

        # 动态规划填充 (因为 L=14 很小，这里的双重循环在 GPU 上可以秒算)
        for i in range(1, N + 1):
            for j in range(1, M + 1):
                # r_0, r_1, r_2 对应对角线(匹配)、上方(拉伸)、左方(压缩)的累积代价
                stacked = torch.stack([
                    -R[:, i - 1, j - 1] / self.gamma,
                    -R[:, i - 1, j] / self.gamma,
                    -R[:, i, j - 1] / self.gamma
                ], dim=1)
                
                # softmin 操作： -gamma * logsumexp(-x/gamma)
                softmin_val = -self.gamma * torch.logsumexp(stacked, dim=1)
                R[:, i, j] = D[:, i - 1, j - 1] + softmin_val

        # 返回到达终点的累积代价
        return R[:, -1, -1]

    def forward(self, y_pred, y_true):
        if y_pred.dim() == 3: y_pred = y_pred.squeeze(-1)
        if y_true.dim() == 3: y_true = y_true.squeeze(-1)
        
        B, L = y_pred.shape

        # 💡 核心修复：强行局部开启梯度计算，无视外部的 torch.no_grad()
        with torch.enable_grad():
            # 1. 计算两两点对的欧式距离矩阵 D
            # 需要切断与外部的梯度联系 (如果是在训练阶段，为了让模型更新，y_pred必须保持梯度)
            # 但在这里，我们需要让 D 成为计算图的叶子节点来求导
            y_pred_detached = y_pred.detach() if not y_pred.requires_grad else y_pred
            y_true_detached = y_true.detach()

            D = (y_pred_detached.unsqueeze(2) - y_true_detached.unsqueeze(1)) ** 2
            D.requires_grad_(True)

            # 2. 计算 Shape Loss
            shape_loss_batch = self.soft_dtw_forward(D)
            shape_loss = torch.mean(shape_loss_batch)

            # 3. 计算对齐路径 A (此时 shape_loss 已经有了 grad_fn，不会再报错了)
            # 注意：在验证阶段，我们不需要 create_graph=True
            A = torch.autograd.grad(shape_loss, D, create_graph=y_pred.requires_grad)[0]

        # 4. 构建时间惩罚矩阵 Omega
        idx = torch.arange(L, device=self.device)
        omega = torch.abs(idx.unsqueeze(1) - idx.unsqueeze(0)).float()
        
        # 5. 计算 Time Loss
        time_loss_batch = torch.sum(A * omega.unsqueeze(0), dim=(1, 2))
        time_loss = torch.mean(time_loss_batch)

        total_loss = self.alpha * shape_loss + (1.0 - self.alpha) * time_loss
        return total_loss
    
class custom_loss_dilate(nn.Module):
    def __init__(self, y_scaler, r_mse=1.0, r_asym=2.0, r_dilate=1.0,
                 range_min=7.5, range_max=10.5, temperature=2.0, device='cuda:0'):
        super(custom_loss_dilate, self).__init__()
        self.r_mse = r_mse
        self.r_asym = r_asym
        self.r_dilate = r_dilate
        self.range_min = range_min
        self.range_max = range_max
        self.temperature = temperature
        
        self.mean = torch.tensor(y_scaler.mean_).float()
        self.std = torch.tensor(y_scaler.scale_).float()
        
        # 实例化 DILATE
        self.dilate_criterion = DILATELoss(alpha=0.5, gamma=0.01, device=device)

    def forward(self, y_pred, y_true):
        if y_pred.dim() == 3: y_pred = y_pred.squeeze(-1)
        if y_true.dim() == 3: y_true = y_true.squeeze(-1)
        device = y_true.device

        # 物理区间 Soft Mask (只在 7.5~10.5 狂风区发力)
        y_true_physical = y_true * self.std.to(device) + self.mean.to(device)
        mask_in = torch.sigmoid((y_true_physical - self.range_min) * self.temperature)
        mask_out = torch.sigmoid((self.range_max - y_true_physical) * self.temperature)
        soft_mask = mask_in * mask_out 

        # 1. 基础 MSE
        base_mse = torch.mean(torch.square(y_pred - y_true) * soft_mask)

        # 2. 非对称惩罚 (高估重罚)
        error = y_pred - y_true
        asym_penalty = torch.where(error > 0, self.r_asym * (error ** 2), error ** 2)
        asym_loss = torch.mean(asym_penalty * soft_mask)

        # 3. 真正的 DILATE Loss
        # 因为 DILATE 内部计算复杂，通常不在这里乘 soft_mask，而是作为全局形状约束
        dilate_loss = self.dilate_criterion(y_pred, y_true)

        return (self.r_mse * base_mse) + asym_loss + (self.r_dilate * dilate_loss)