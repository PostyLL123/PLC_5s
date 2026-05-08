import os
import numpy as np
import pandas as pd
from datetime import datetime

# ================= 配置参数 (6MW机组) =================
RATED_POWER = 6000      # 额定功率 6000kW
RATED_SPEED = 11.5      # 额定风速 11.5m/s
CUT_IN_SPEED = 3.0      # 切入风速 3.0m/s
# ===================================================

def wind_to_power_6mw(v):
    """
    将风速转换为理论功率 (6MW机组模型)
    """
    v = np.array(v)
    p = np.zeros_like(v)
    
    # 1. 爬坡区 (3 ~ 11.5m/s)
    mask_ramp = (v >= CUT_IN_SPEED) & (v < RATED_SPEED)
    p[mask_ramp] = RATED_POWER * ((v[mask_ramp] / RATED_SPEED) ** 3)
    
    # 2. 额定区 (> 11.5m/s)
    p[v >= RATED_SPEED] = RATED_POWER
    
    return p

def calculate_metrics_and_save(y_pred_tensor, y_true_tensor, cfg, epoch, mode='valid'):
    """
    计算指标 -> 追加CSV记录 -> 追加TXT日志 -> 返回处理后的数据
    注意：此函数不包含画图代码。
    """
    
    # --- 1. 数据预处理 (Tensor -> Numpy -> 反归一化) ---
    pred_np = y_pred_tensor.detach().cpu().numpy()
    true_np = y_true_tensor.detach().cpu().numpy()
    cfg.logger.info(f'f"DEBUG: true before uniform max: {true_np.max()}, min: {true_np.min()}"')
    cfg.logger.info(f'f"DEBUG: pred before uniform max: {pred_np.max()}, min: {pred_np.min()}"')
    # 降维 (Batch, Seq, 1) -> (Batch, Seq)
    if pred_np.ndim == 3: pred_np = pred_np.squeeze(-1)
    if true_np.ndim == 3: true_np = true_np.squeeze(-1)
    
    # 反归一化
    B, T = pred_np.shape
    # reshape为 (N, 1) 进行转换，再变回 (B, T)
    pred_real = cfg.y_normalizer.inverse_transform(pred_np.reshape(-1, 1)).reshape(B, T)
    true_real = cfg.y_normalizer.inverse_transform(true_np.reshape(-1, 1)).reshape(B, T)
    cfg.logger.info(f'f"DEBUG: true after uniform max: {true_real.max()}, min: {true_real.min()}"')
    cfg.logger.info(f'f"DEBUG: pred after uniform max: {pred_real.max()}, min: {pred_real.min()}"')
    # --- 2. 核心指标计算 ---
    
    # A. 基础风速精度 (Global RMSE/MAE)
    rmse_total = np.sqrt(np.mean((pred_real - true_real)**2))
    mae_total = np.mean(np.abs(pred_real - true_real))
    
    # B. 5秒响应 (前5列)
    steps_5s = min(5, T)
    rmse_5s = np.sqrt(np.mean((pred_real[:, :steps_5s] - true_real[:, :steps_5s])**2))
    
    # C. 趋势/平滑性 (Diff)
    pred_diff = np.diff(pred_real, axis=1)
    true_diff = np.diff(true_real, axis=1)
    rmse_diff = np.sqrt(np.mean((pred_diff - true_diff)**2))
    mae_diff = np.mean(np.abs(pred_diff - true_diff))
    
    # D. 功率考核 (±2% Pn)
    p_pred = wind_to_power_6mw(pred_real)
    p_true = wind_to_power_6mw(true_real)
    
    power_error_ratio = np.abs(p_pred - p_true) / RATED_POWER
    # 统计不合格率
    fail_rate = np.mean(power_error_ratio > 0.02) * 100
    
    # 关键区 (7-12m/s) 不合格率
    mask_critical = (true_real >= 7.0) & (true_real <= 12.0)
    cfg.logger.info(f"DEBUG: Critical samples count: {mask_critical.sum()}")
    if mask_critical.sum() > 0:
        fail_rate_critical = np.mean(power_error_ratio[mask_critical] > 0.02) * 100
    else:
        fail_rate_critical = 0.0

    # --- 3. 文件保存准备 ---
    analyze_dir = os.path.join(cfg.work_dir, 'analyze')
    if not os.path.exists(analyze_dir):
        os.makedirs(analyze_dir)
    
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

    # === 保存方式 A: CSV (结构化数据，方便画图分析) ===
    csv_path = os.path.join(analyze_dir, 'evaluation_history.csv')
    record = {
        'Timestamp': timestamp,
        'Epoch': epoch,
        'RMSE_Total': round(rmse_total, 4),
        'MAE_Total': round(mae_total, 4),
        'RMSE_5s': round(rmse_5s, 4),
        'Diff_RMSE': round(rmse_diff, 4),
        'Fail_Rate_All(%)': round(fail_rate, 2),
        'Fail_Rate_Critical(%)': round(fail_rate_critical, 2)
    }
    df = pd.DataFrame([record])
    
    # 追加模式 ('a')，如果是新文件则写表头
    if os.path.exists(csv_path):
        df.to_csv(csv_path, mode='a', header=False, index=False)
    else:
        df.to_csv(csv_path, mode='w', header=True, index=False)

    # === 保存方式 B: TXT (详细日志，追加模式) ===
    txt_path = os.path.join(analyze_dir, 'evaluation_log.txt')
    
    log_block = (
        f"================================================================\n"
        f"Evaluation Report | Epoch: {epoch} | Time: {timestamp}\n"
        f"----------------------------------------------------------------\n"
        f"1. [Wind Speed Accuracy]\n"
        f"   - RMSE Total : {rmse_total:.4f} m/s\n"
        f"   - MAE Total  : {mae_total:.4f} m/s\n"
        f"2. [Response Time (First 5s)]\n"
        f"   - RMSE 5s    : {rmse_5s:.4f} m/s  (Target: <0.4)\n"
        f"3. [Smoothness & Trend]\n"
        f"   - Diff RMSE  : {rmse_diff:.4f} m/s  (Target: <0.15)\n"
        f"   - Diff MAE   : {mae_diff:.4f} m/s\n"
        f"4. [Primary Frequency Regulation (Power Check)]\n"
        f"   - Overall Failure Rate (>2% Pn) : {fail_rate:.2f}%\n"
        f"   - Critical Zone Failure Rate    : {fail_rate_critical:.2f}%\n"
        f"\n" # 空一行，方便阅读
    )
    
    # 追加写入文本文件
    with open(txt_path, 'a', encoding='utf-8') as f:
        f.write(log_block)

    # 生成简短的控制台日志
    console_log = (
        f"[Eval Epoch {epoch}] RMSE: {rmse_total:.4f} | 5s-RMSE: {rmse_5s:.4f} | "
        f"Diff: {rmse_diff:.4f} | Power-Fail: {fail_rate:.2f}%"
    )
    
    # 返回处理好的数据供外部画图使用
    return console_log, pred_real, true_real, pred_diff, true_diff