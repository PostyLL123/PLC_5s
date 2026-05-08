import os
import sys
import numpy as np
import pandas as pd
import torch 
from pathlib import Path
from tqdm import tqdm

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

# --- 导入自定义模块 ---
project_root = os.path.abspath(os.path.dirname(__file__))
if project_root not in sys.path:
    sys.path.append(project_root)

from utils.commn import __mkdir__
from main.model import build_model
from utils.data_loader import get_test_dataloaders
from utils.data_normalization import load_normalizer
from utils.checkpoint import load_checkpoint

# ==============================================================================
# 万能字典转换类：打破 Hydra 结构锁定
# ==============================================================================
class DotDict(dict):
    def __getattr__(self, key):
        if key not in self:
            raise AttributeError(f"找不到配置项: {key}")
        val = self[key]
        if isinstance(val, dict):
            return DotDict(val)
        return val

    def __setattr__(self, key, value):
        self[key] = value

# =======================================================================================
# 测试辅助函数 (复用你原代码的物理逻辑)
# =======================================================================================
def load_all_time_info(data_config, logger):
    logger.info("正在动态切片获取时间戳...")
    base_dir = data_config['base_dir']
    folder_list = data_config['test_folders']
    data_suffix = data_config.get('data_suffix', 'final_selected_features.pkl')
    time_col = data_config.get('time_col', 'time')
    
    input_len = data_config.get('input_len', 60)
    output_len = data_config.get('output_len', 5)
    interval = data_config.get('interval', 5)
    
    all_base_times = []
    
    for folder in folder_list:
        file_path = os.path.join(base_dir, folder, data_suffix)
        if not os.path.exists(file_path):
            logger.warning(f"警告: 找不到数据文件 {file_path}")
            continue
            
        df = pd.read_pickle(file_path)
        
        if time_col in df.columns:
            times = df[time_col].values
        else:
            times = df.index.values
        
        total_len = len(df)
        starts = np.arange(0, total_len - (input_len + output_len) + 1, interval)
        
        for start in starts:
            t0_idx = start + input_len - 1
            all_base_times.append(times[t0_idx])
            
    if not all_base_times:
        logger.error("未能加载任何时间戳数据。请检查测试数据路径。")
        return None

    combined_times = np.array(all_base_times).reshape(-1, 1)
    logger.info(f"时间戳加载成功。切片总数: {combined_times.shape[0]}")
    return combined_times

def test_epoch(model, dataloader, cfg, device):
    model.eval()
    all_preds, all_trues = [], []
    
    pbar = tqdm(dataloader, desc="Testing Model", leave=False)
    with torch.no_grad():
        for x_batch, y_batch in pbar:
            x_batch = x_batch.to(device).float()
            y_batch = y_batch.to(device).float()
            
            raw_model = model.module if hasattr(model, 'module') else model
            if hasattr(raw_model, 'predict_autoregressive'):
                preds = raw_model.predict_autoregressive(x_batch)
            else:
                preds = raw_model(x_batch)
            
            if preds.dim() == 3: preds = preds.squeeze(-1)
            if y_batch.dim() == 3: y_batch = y_batch.squeeze(-1)
            
            all_preds.append(preds.cpu().numpy())
            all_trues.append(y_batch.cpu().numpy())

    if len(all_preds) > 0:
        return np.concatenate(all_preds, axis=0), np.concatenate(all_trues, axis=0)
    return None, None

def evaluate_predictions(y_true, y_pred, logger):
    logger.info("正在评估预测结果...")
    try:
        if y_true.ndim == 3: y_true = y_true.squeeze(-1)
        if y_pred.ndim == 3: y_pred = y_pred.squeeze(-1)

        mse = np.mean((y_pred - y_true) ** 2, axis=-1)
        rmse_score = np.mean(np.sqrt(mse))
        mae_score = np.mean(np.mean(np.abs(y_pred - y_true), axis=-1))

        y_pred_diff = np.diff(y_pred, axis=1)
        y_true_diff = np.diff(y_true, axis=1)
        diff_rmse_score = np.sqrt(np.mean((y_pred_diff - y_true_diff) ** 2))
        diff_mae_score = np.mean(np.abs(y_pred_diff - y_true_diff))
        
        logger.info(f"均方根误差 (RMSE): {rmse_score:.4f}")
        logger.info(f"平均绝对误差 (MAE): {mae_score:.4f}")
        logger.info(f"diff均方根误差 (RMSE_diff): {diff_rmse_score:.4f}")
        logger.info(f"diff平均绝对误差 (MAE_diff): {diff_mae_score:.4f}")
        
        return rmse_score, mae_score, diff_rmse_score, diff_mae_score
    except Exception as e:
        logger.error(f"评估指标时出错: {e}")
        return -1.0, -1.0, -1.0, -1.0

def save_results(y_true_unscaled, y_pred_unscaled, all_times, output_path, output_len, model_version, logger):
    logger.info("正在保存预测结果...")
    __mkdir__(output_path)
    
    try:
        y_true_flat = y_true_unscaled.squeeze(-1) if y_true_unscaled.ndim == 3 else y_true_unscaled
        y_pred_flat = y_pred_unscaled.squeeze(-1) if y_pred_unscaled.ndim == 3 else y_pred_unscaled
        index_list = all_times[:, 0]
        
        col_names = [f't{j+1}' for j in range(output_len)]
        true_df = pd.DataFrame(y_true_flat, index=index_list, columns=[f'true_{c}' for c in col_names])
        pred_df = pd.DataFrame(y_pred_flat, index=index_list, columns=[f'pred_{c}' for c in col_names])
        
        true_df.to_pickle(os.path.join(output_path, f"y_true_df_{model_version}.pkl"))
        pred_df.to_pickle(os.path.join(output_path, f"y_pred_df_{model_version}.pkl"))
        
        # 保存 csv 样本以便快速查看
        sample_size = min(100, len(true_df))
        true_df.head(sample_size).round(2).to_csv(os.path.join(output_path, f"y_true_df_{model_version}_sample.csv"))
        pred_df.head(sample_size).round(2).to_csv(os.path.join(output_path, f"y_pred_df_{model_version}_sample.csv"))

        logger.info("DataFrame (PKL/CSV) 保存成功。")

        # 生成 Summary (按样本和时间步展开)
        summary_data = []
        num_samples = y_true_unscaled.shape[0]
        for i in range(num_samples):
            base_time = all_times[i, 0] 
            for j in range(output_len):
                true_val = y_true_unscaled[i, j, 0] if y_true_unscaled.ndim == 3 else y_true_unscaled[i, j]
                pred_val = y_pred_unscaled[i, j, 0] if y_pred_unscaled.ndim == 3 else y_pred_unscaled[i, j]
                pred_time = base_time + pd.Timedelta(seconds=j+1) 
                
                summary_data.append({
                    'sample_id': i, 'base_time': base_time, 'time': pred_time,
                    'true_value': true_val, 'predicted_value': pred_val,
                    'error': pred_val - true_val, 'abs_error': abs(pred_val - true_val)
                })
        pd.DataFrame(summary_data).to_csv(os.path.join(output_path, f"summary_{model_version}.csv"), index=False)
        logger.info("Summary (CSV) 保存成功。")

        # 保存 Metrics
        r, m, dr, dm = evaluate_predictions(y_true_unscaled, y_pred_unscaled, logger)
        metrics_df = pd.DataFrame({
            'metric': ['RMSE', 'MAE', 'RMSE_diff', 'MAE_diff'],
            'value': [r, m, dr, dm]
        })
        metrics_df.to_csv(os.path.join(output_path, f"metrics_{model_version}.csv"), index=False)
        logger.info("Metrics (CSV) 保存成功。")
        
    except Exception as e:
        logger.error(f"保存结果时出错: {e}", exc_info=True)
        
    logger.info(f"--- 🏁 所有结果已保存到: {output_path} ---")

# =======================================================================================
# 🚀 主测试入口
# =======================================================================================
@hydra.main(version_base=None, config_path="configs", config_name="test")
def main(raw_cfg: DictConfig):
    cfg = DotDict(OmegaConf.to_container(raw_cfg, resolve=True))
    
    # 1. 基础设置与 Logger
    use_gpu = torch.cuda.is_available()
    device = torch.device("cuda:0" if use_gpu else "cpu")
    
    cfg.work_dir = HydraConfig.get().runtime.output_dir
    __mkdir__(cfg.work_dir)
    
    from utils.logger import create_logger
    logger = create_logger(cfg.work_dir, 'Test_Hydra')
    cfg.logger = logger
    
    logger.info(f"🚀 测试工作目录: {cfg.work_dir}")
    logger.info("当前测试配置:\n" + OmegaConf.to_yaml(raw_cfg))

    # 兼容层 (适配旧代码)
    cfg.data_config = cfg.data
    cfg.model_cfg = cfg.model

    # 2. 加载 Normalizer (使用 test.yaml 中指定的 normalizer_dir)
    logger.info(f"正在加载 Normalizer 来自: {cfg.normalizer_dir}")
    try:
        cfg.x_normalizer = load_normalizer(os.path.join(cfg.normalizer_dir, 'normalizer_x_standard.pkl'))
        cfg.y_normalizer = load_normalizer(os.path.join(cfg.normalizer_dir, 'normalizer_y_standard.pkl'))
    except Exception as e:
        logger.error(f"加载 Normalizer 失败! 请确保 test.yaml 中的 normalizer_dir 路径正确。错误: {e}")
        return

    # 3. 创建 Dataloader
    logger.info("正在创建 Test Dataloader (shuffle=False)...")
    test_loader = get_test_dataloaders(
        data_config=cfg.data_config, 
        batch_size=cfg.batch_size,
        x_normalizer=cfg.x_normalizer,
        y_normalizer=cfg.y_normalizer,
        num_workers=cfg.num_workers,
    )

    # 4. 动态获取时间戳
    all_times = load_all_time_info(cfg.data_config, logger)
    if all_times is None: return

    # 5. 动态构建模型并加载权重
    logger.info(f"正在构建模型: {cfg.model.model_name}...")
    model = build_model(cfg.model_cfg)
    
    logger.info(f"正在加载预训练权重: {cfg.eval_model}...")
    try:
        # 🌟 修复点：去掉了会报错的 map_location=device 参数
        model, _, _, _ = load_checkpoint(cfg.eval_model, model)
    except Exception as e:
        logger.error(f"权重加载失败，请检查 test.yaml 中的 eval_model 路径。错误: {e}")
        return
        
    model = model.to(device)
    logger.info("模型构建成功并已加载权重。")

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(f"✨ 模型总参数量 (Trainable): {total_params:,}")
    logger.info("模型构建成功并已加载权重。")

    # 6. 执行预测推理
    logger.info("--- 开始执行模型预测 ---")
    scaled_preds, scaled_true = test_epoch(model, test_loader, cfg, device)
    if scaled_preds is None: return

    # 7. 反归一化
    logger.info("正在进行尺度反归一化还原...")
    N, L = scaled_preds.shape
    
    unscaled_preds = cfg.y_normalizer.inverse_transform(scaled_preds.reshape(-1, 1)).reshape(N, L)
    unscaled_true = cfg.y_normalizer.inverse_transform(scaled_true.reshape(-1, 1)).reshape(N, L)
    
    unscaled_preds = np.expand_dims(unscaled_preds, axis=-1)
    unscaled_true = np.expand_dims(unscaled_true, axis=-1)

    # 8. 保存结果 (统一保存到 Hydra 工作目录的 predict 子目录下)
    test_folders = cfg.data_config.get('test_folders', ['unknown_dataset'])
    folder_name = "_".join(test_folders) 
    output_dir = os.path.join(cfg.work_dir, 'predict', folder_name)
    
    save_results(
        y_true_unscaled=unscaled_true,
        y_pred_unscaled=unscaled_preds,
        all_times=all_times,
        output_path=output_dir,
        output_len=cfg.data_config['output_len'], 
        model_version=cfg.model_cfg.model_name, 
        logger=logger
    )

if __name__ == '__main__':
    main()