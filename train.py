import os
import sys
import numpy as np
import pandas as pd
import torch 
import torch.nn as nn 
import random
import wandb
import matplotlib.pyplot as plt

import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

# 🌟 引入 Hydra 及其核心配置获取模块
import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

# --- 导入自定义模块 ---
project_root = os.path.abspath(os.path.dirname(__file__))
if project_root not in sys.path:
    sys.path.append(project_root)

from utils.commn import __mkdir__, distributed, get_local_rank, TimeCounter, EarlyStopping
from main.model import build_model, build_optimizer
from main.api.train import train_onepart, valid
from utils.data_loader import get_train_valid_dataloaders
from utils.checkpoint import save_checkpoint, load_checkpoint
from utils.evaluation import calculate_metrics_and_save
from utils.data_normalization import normalization, load_normalizer

# ==============================================================================
# 万能字典：解除 Hydra 结构锁定，兼容老代码的 cfg.xxx = obj 赋值操作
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

def config_to_dict(cfg):
    """提取基础参数供 WandB 记录"""
    conf_dict = {}
    for k, v in cfg.items():
        if isinstance(v, (int, float, str, bool, list, dict)):
            conf_dict[k] = v
    return conf_dict

# -----------------------------------------------------------------------------------------
# 画图辅助函数
# -----------------------------------------------------------------------------------------
def draw_loss(loss_all, epoch, cfg, name, val_loss_epochs=None):
    fig = plt.figure(figsize=(10, 5))
    plt.plot(range(len(loss_all)), loss_all, label='Train Loss')
    plt.plot(range(len(val_loss_epochs)), val_loss_epochs, label='Valid Loss')
    plt.legend()
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title('Training & Validation Loss')
    
    save_path = os.path.join(cfg.work_dir, 'logs', 'imgs', f'{name}_curve.png')
    __mkdir__(os.path.dirname(save_path))
    plt.savefig(save_path)
    
    if cfg.local_rank == 0 and wandb.run is not None:
        wandb.log({"Loss Curve": wandb.Image(fig), "epoch": epoch})
    plt.close(fig)

def draw_wind(y_pred, y_true, cfg, epoch):
    if torch.is_tensor(y_pred): y_pred = y_pred.detach().cpu().numpy()
    if torch.is_tensor(y_true): y_true = y_true.detach().cpu().numpy()
    
    pred_real = cfg.y_normalizer.inverse_transform(y_pred)
    true_real = cfg.y_normalizer.inverse_transform(y_true)
    
    pred_diff = np.diff(pred_real, axis=1)
    true_diff = np.diff(true_real, axis=1)
    
    flat_pred = pred_real.reshape(-1)
    flat_true = true_real.reshape(-1)
    flat_pred_diff = pred_diff.reshape(-1)
    flat_true_diff = true_diff.reshape(-1)
    
    rmse = np.sqrt(np.mean((flat_pred - flat_true) ** 2))
    mae = np.mean(np.abs(flat_pred - flat_true))
    
    fig = plt.figure(figsize=(20, 5), dpi=300)
    plt.plot(flat_pred - flat_true, color='k', label='Error (Pred - True)', alpha=0.8, linewidth=1)
    plt.plot(flat_pred_diff - flat_true_diff, color='r', label='Diff Error', alpha=0.5, linewidth=1)
    plt.legend()
    plt.title(f'Epoch {epoch} | RMSE: {rmse:.4f} | MAE: {mae:.4f}', fontsize=14, fontweight='bold')
    
    save_path = os.path.join(cfg.work_dir, 'logs', 'imgs', f'wind_epoch_{epoch}.png')
    __mkdir__(os.path.dirname(save_path))
    plt.savefig(save_path)
    
    if cfg.local_rank == 0 and wandb.run is not None:
        wandb.log({"Wind Analysis": wandb.Image(fig), "epoch": epoch})
    plt.close(fig)

# =======================================================================================
# 🚀 主函数
# =======================================================================================
@hydra.main(version_base=None, config_path="configs", config_name="train")
def main(raw_cfg: DictConfig):
    
    # 1. 转换为万能字典
    cfg = DotDict(OmegaConf.to_container(raw_cfg, resolve=True))
    
    # 🌟 2. 核心：精准获取 YAML 中配置的 hydra.run.dir
    # 这样 cfg.work_dir 就是你指定的 /home/.../output/plc_5s/... 绝对路径
    cfg.work_dir = HydraConfig.get().runtime.output_dir
    __mkdir__(cfg.work_dir)
    
    # 3. DDP 环境初始化检测
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        local_rank = int(os.environ["LOCAL_RANK"])
        global_rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        
        dist.init_process_group(backend='nccl', init_method='env://')
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
        print(f"[Rank {global_rank}] DDP 已初始化, 使用 GPU: {local_rank}")
    else:
        local_rank = 0
        global_rank = 0
        world_size = 1
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print("未检测到 DDP 环境，使用单卡模式。")

    is_master = (global_rank == 0)
    cfg.local_rank = local_rank 

    # 4. 初始化 Logger
    from utils.logger import create_logger
    logger = create_logger(cfg.work_dir, 'Train_Hydra')
    cfg.logger = logger 

    if is_master:
        logger.info(f"🚀 工作目录: {cfg.work_dir}")
        logger.info("当前实验配置:\n" + OmegaConf.to_yaml(raw_cfg))
        
        if cfg.use_wandb:
            wandb.init(project=cfg.project, name=cfg.version, config=config_to_dict(cfg))
            logger.info("WandB 初始化完成。")

    # 5. 向下兼容：暴露 data_config 和 normalizer 给你的老代码
    cfg.data_config = cfg.data
    cfg.normalizer = cfg.data.normalizer

    # 6. 数据标准化 (Normalization)
    x_scaler_path = cfg.normalizer['x']
    y_scaler_path = cfg.normalizer['y']
    
    need_normalize = not (os.path.exists(x_scaler_path) and os.path.exists(y_scaler_path))
    if getattr(cfg, 'force_normalize', False):
        need_normalize = True

    if need_normalize:
        if is_master:
            logger.info("未检测到完整的标准化文件，主进程开始计算...")
            normalization(cfg) 
        if world_size > 1:
            dist.barrier()
    else:
        if is_master: logger.info("检测到已有的标准化文件，跳过计算。")

    if is_master: logger.info("正在加载 Normalizer...")
    cfg.x_normalizer = load_normalizer(x_scaler_path)
    cfg.y_normalizer = load_normalizer(y_scaler_path)
         
    # 7. 创建 Dataloaders
    try:
        if is_master: logger.info("正在创建 Dataloaders...")
        train_loader, valid_loader = get_train_valid_dataloaders(
            data_config=cfg.data_config, 
            batch_size=cfg.batch_size, 
            x_normalizer=cfg.x_normalizer,
            y_normalizer=cfg.y_normalizer,
            num_workers=cfg.num_workers,
            pin_memory=True,
            distributed=(world_size > 1) 
        )
        if is_master: logger.info(f"Dataloaders 创建成功。训练批次数: {len(train_loader)}")
    except Exception as e:
        logger.error(f"创建 Dataloader 失败: {e}", exc_info=True)
        return

    # 8. 🧠 动态构建模型
    try:
        if is_master: logger.info(f"正在构建模型: {cfg.model.model_name}...")
        
        # 兼容你底层的模型读取逻辑
        cfg.model_cfg = cfg.model 
        # 直接使用你原生的工厂函数，切断 Hydra 的递归死循环！
        model = build_model(cfg.model_cfg)
        
        if world_size > 1:
            model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
        model.to(device)

        if is_master:
            total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            logger.info(f"模型总参数量: {total_params:,}")
            if cfg.use_wandb:
                wandb.watch(model, log="all", log_freq=100)
    except Exception as e:
        logger.error(f"构建模型失败: {e}", exc_info=True)
        return

    start_epoch = 0
    # 加载预训练逻辑
    if cfg.get('resume_model') is not None:
        model, optimizer, scheduler, plan = load_checkpoint(cfg.resume_model, model, map_location=device)
        start_epoch = plan['epoch'] if plan else 0
        if is_master: logger.info(f'从 epoch {start_epoch} 恢复训练')
    elif cfg.get('pre_model') is not None:
        model, _, _, _ = load_checkpoint(cfg.pre_model, model, map_location=device)
        if is_master: logger.info(f'已加载预训练权重: {cfg.pre_model}')

    if world_size > 1:
        model = DDP(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=False)

    # 9. 📉 动态实例化 Loss 与 Optimizer
    criterion = hydra.utils.instantiate(raw_cfg.loss, y_scaler=cfg.y_normalizer).to(device)
    optimizer, scheduler = build_optimizer(cfg, model)
    
    if is_master:
        logger.info(f"优化器: {cfg.opt_type}, 调度器: {cfg.scheduler}, 损失函数: {raw_cfg.loss._target_}")

    if cfg.use_earlystopping:
        early_stopping = EarlyStopping(patience=10, trace_func=logger.info if is_master else print)

    epoch_batch_num = len(train_loader)
    time_counter = TimeCounter(start_epoch, cfg.num_epochs, epoch_batch_num)
    time_counter.reset()

    # 10. 🐎 开始主训练循环 
    loss_epochs = []
    val_loss_epochs = []
    best_val_loss = float('inf')

    for iepoch in range(start_epoch, cfg.num_epochs):
        if world_size > 1 and hasattr(train_loader, 'sampler'):
            train_loader.sampler.set_epoch(iepoch)

        if is_master: logger.info('{:#^75}'.format(f' [Train Epoch] {iepoch} '))
            
        model, optimizer, scheduler, loss_item = train_onepart(
            cfg, model, train_loader, optimizer, scheduler, iepoch, time_counter, criterion, is_master
        )
        
        valid_loss, y_pred, y_true = valid(cfg, model, valid_loader, iepoch, criterion)

        loss_mean = np.asarray(loss_item).mean()
        val_loss_mean = np.asarray(valid_loss).mean()
        current_lr = optimizer.param_groups[0]['lr']
        
        if is_master:
            if (iepoch+1) % 1 == 0:
                draw_wind(y_pred, y_true, cfg, iepoch) 
                log_msg, _, _, _, _ = calculate_metrics_and_save(y_pred, y_true, cfg, iepoch)
                logger.info(log_msg)

            loss_epochs.append(loss_mean)
            val_loss_epochs.append(val_loss_mean)
            if len(loss_epochs) >= 3:
                draw_loss(loss_epochs, iepoch, cfg, 'Epoches', val_loss_epochs)

            logger.info(
                '[ Epoch %d ] ||| [lr: %.6f] [Loss: %.4f] [Val Loss: %.4f] |||  MaxMemory %dMB' %
                (iepoch, current_lr, loss_mean, val_loss_mean, torch.cuda.max_memory_allocated(device) / 1024 ** 2)
            )

            if val_loss_mean < best_val_loss:
                best_val_loss = val_loss_mean
                save_dir = os.path.join(cfg.work_dir, 'best_model')
                __mkdir__(save_dir)
                save_file = os.path.join(save_dir, 'best_model.pth')
                
                model_to_save = model.module if world_size > 1 else model
                save_checkpoint(save_file, model_to_save, iepoch, optimizer=optimizer, scheduler=scheduler)
                logger.info(f'✨ Best model saved at epoch {iepoch} with validation loss {best_val_loss:.4f}')

        if cfg.scheduler in ['StepLR', 'CosineLR']:
            scheduler.step()
        elif cfg.scheduler == 'RLROP':
            scheduler.step(val_loss_mean)
            
        if cfg.use_earlystopping:
            early_stopping(val_loss_mean)
            if early_stopping.early_stop:
                if is_master: logger.info("Early stopping triggered! Training stopped.")
                break 

    if is_master:
        if cfg.use_wandb: wandb.finish()
        logger.info('Training Finished!')
    
    if world_size > 1:
        dist.destroy_process_group()

if __name__ == '__main__':
    main()