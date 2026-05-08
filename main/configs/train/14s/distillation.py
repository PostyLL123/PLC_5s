import os
import sys

# --- 路径设置 ---
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..', '..'))
sys.path.append(project_root)
from utils.logger import create_logger

# 基础工作目录
project = '14s'
version = 'distill_v1_mlp_student_changedata_alpha0.7'
config_name = os.path.basename(__file__)[:-3]

work_dir = os.path.join('/home/bingxing2/home/scx9kwi/posty/model_output/', project, version)
if not os.path.exists(work_dir):
    os.makedirs(work_dir, exist_ok=True)

local_rank = 0

# ==============================================================================
# 1. 蒸馏专用配置 (DistillCFG)
# ==============================================================================
class DistillCFG:
    # [重要] 老师模型权重的绝对路径 (请修改为您训练好的 Best Model 路径)
    teacher_model_path = '/home/bingxing2/home/scx9kwi/posty/model_output/14s/mamba_dec_change_data/best_model/best_model.pth'
    
    # 蒸馏权重: Loss = alpha * Hard_Loss(真实值) + (1 - alpha) * Soft_Loss(老师预测)
    # 建议 0.1 ~ 0.5。因为学生输入信息少，需要更多依赖老师的Soft Label指引
    alpha = 0.7
    
    # 学生模型只使用哪几个特征？(假设原数据14个特征，这里选6个索引)
    # 请根据 SHAP 值或经验填写，这里示例取前6个
    student_feature_indices = [0, 1, 2, 3, 4, 5] 
    
    # 老师模型的原始配置类 (用于恢复老师的网络结构)
    # 必须与老师模型训练时的参数完全一致！
    class TeacherModelCFG:
        model_name = 'mamba_decoder' # 老师的模型名
        n_features = 14
        n_labels = 1
        input_len = 120
        output_len = 14
        
        d_model = 256
        d_ff = 512
        n_hiddensize = 256
        num_heads = 4
        num_decoder_layers = 4
        num_encoder_layers = 4
        trans_dropout = 0.1
        ff_dropout = 0.1
        
        # Mamba 参数
        d_state = 16
        d_conv = 4
        expand = 2
        mamba_drop = 0.05
        teacher_forcing_ratio = 0.0
        use_last_steps=1

distill_cfg = DistillCFG()

# ==============================================================================
# 2. 学生模型配置 (ModelCFG) - 轻量化
# ==============================================================================
# 这是脚本默认读取的配置，用于构建 student_model
class ModelCFG:
    # 建议学生模型使用简单的 MLP 或者是极简的 Mamba
    # 如果您的 build_model 支持 'mlp'，请改为 'mlp'。这里假设用一个小型的 mamba/transformer
    model_name = 'mlp' 
    
    # [关键改变] 输入特征数减少，时间步减少
    n_features: int = 6    # 对应 distill_cfg.student_feature_indices 的长度
    input_len: int = 20    # 学生只看过去 20 步
    output_len: int = 5    # 学生只预测未来 5 步
    n_labels: int = 1
    
    # [模型瘦身] 参数大幅减小
    d_model: int = 64      # 维度减小 (原256)
    d_ff: int = 128        # (原512)
    n_hiddensize = 64
    num_heads = 2          # 头数减少
    num_decoder_layers = 2 # 层数减少
    num_encoder_layers = 2
    trans_dropout = 0.1
    ff_dropout = 0.1

    # Mamba 参数 (如果学生也用 Mamba)
    d_state: int = 8
    d_conv: int = 2
    expand: int = 2
    mamba_drop = 0.05
    teacher_forcing_ratio = 0.0

model_cfg = ModelCFG()

# ==============================================================================
# 3. 数据与训练配置
# ==============================================================================
data_config = {
    'base_dir': '/home/bingxing2/home/scx9kwi/posty/data/14s/16-sampled-1s',
    'train_folders': [
        "DATA-16-20240516-0522-add-feature",
        "DATA-16-20240601-0630-add-feature" 
    ],
    'val_folders': [
        "DATA-16-20240514-0516-add-feature",
        "DATA-16-20240523-0527-add-feature"
    ],
    'test_folders': [],
    'x_suffix': '_x.npy',
    'y_suffix': '_y.npy',
    #'time_info_suffix': '_time_info.pkl',
    #'time_info_key': 'output_start_times'
}

# 训练超参
start_epoch = 0
num_epochs = 80
batch_size = 512
num_workers = 64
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

# Logger
logger = create_logger(work_dir, 'Train_Distill')
use_wandb = True
use_earlystopping = True
resume_model = None
pre_model = None