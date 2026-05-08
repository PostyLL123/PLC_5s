import os
import sys

# --- 路径设置 ---
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..', '..'))
sys.path.append(project_root)
from utils.logger import create_logger

# 基础工作目录
project = 'plc_5s'
version = 'mlp-dilate-loss-5s-60step-loss-params (1 2 3) all wind sector use residual 128 8'
config_name = os.path.basename(__file__)[:-3]

work_dir = os.path.join('/home/bingxing2/home/scx9kwi/2026/PLC/output', project, version)
if not os.path.exists(work_dir):
    os.makedirs(work_dir, exist_ok=True)

local_rank = 0

class ModelCFG:

    model_name = 'mlp' 
        
    n_features: int = 12    
    input_len: int = 60    
    output_len: int = 5   
    n_labels: int = 1
    hidden_dim = 128
    num_layers = 8
    dropout = 0.1

    use_residual = True

model_cfg = ModelCFG()

# ==============================================================================
# 3. 数据与训练配置
# ==============================================================================
data_config = {
    'base_dir': '/home/bingxing2/home/scx9kwi/2026/PLC/5s_predict/data/model_input',
    'train_folders': [
        "DATA-16-20240516-0522",
        "DATA-16-20240601-0630" 
    ],
    'val_folders': [
        "DATA-16-20240514-0516",
        "DATA-16-20240523-0527"
    ],
    
    # --- 以下是新增或修改的参数 ---
    'data_suffix': 'final_selected_features.pkl',  # 你刚才保存的连续 DataFrame 文件名
    'input_len': 60,                     # 历史输入长度
    'output_len': 5,                     # 未来预测长度
    'interval': 5,                        # 滑动步长
    'target_col': 'WindSpd_mean'          # 你想要预测的目标列名 (如果是残差写 'residual')
}

# 确保 normalizer 保存路径还在
normalize_config = {
    'method':'standard',
    'feature_range_min': -1,
    'feature_range_max': 1,
    'normalizer_save_dir' : os.path.join(work_dir, 'normalizer')
}
normalizer = {
    'x': normalize_config['normalizer_save_dir'] + '/normalizer_x_standard.pkl',
    'y': normalize_config['normalizer_save_dir'] + '/normalizer_y_standard.pkl'
}
# 训练超参
start_epoch = 0
num_epochs = 80
batch_size = 8192
num_workers = 8
save_interval = 10 # 每10个epoch保存一次
display_interval = 20 # (在 train.py 中未使用, 但保留)
rand_seed = 2024


# --- 优化器设置 ---
opt_type = 'RMSprop'
learning_rate = 0.0002
weight_decay = 1e-3
scheduler = 'RLROP' # 'StepLR' 或 'CosineLR'
step_size = [50, 80] 

anneal_epochs =  100
final_tf_ratio = 0
initial_tf_ratio = 1


# --- 优化器设置 ---

use_earlystopping = True
# 标准化配置 (复用老师的标准化参数)


# Logger
logger = create_logger(work_dir, 'Train_Distill')
use_wandb = True
use_earlystopping = True
resume_model = None
pre_model = None

#loss_func
class loss:
    name = 'custom_loss'
    r_rmse = 1
    r_mae = 0
    r_mask1 = 1
    r_mask2 = 0
    r_smooth = 0
    range_min = 3.5
    range_max = 13.5
#loss_config = loss()
# 在你的 train config 文件中
class LossConfig:
    name = 'custom_dilate_loss'
    r_mse = 1       # 基础 MSE 权重 (保底)
    r_asym = 2      # 非对称惩罚权重 (针对高估/不敢跌的重罚，2~3比较合适)
    r_dilate = 3    # 形状与时间对齐损失权重 (让曲线变陡峭)
    
    # 物理区间 (只在这段狂风区加重惩罚)
    range_min = 3.0
    range_max = 15.5
    temperature = 2.0

loss_config = LossConfig()

