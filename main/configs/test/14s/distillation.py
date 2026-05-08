import numpy as np
import pandas as pd
import os
import copy
import sys

# --- 路径设置 ---
# 添加项目根目录，以便 utils 等模块能被导入
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..', '..'))
sys.path.append(project_root)

from utils.logger import create_logger

# 基础工作目录 (所有输出将保存在这里)
# TODO: (请确认) 这是你希望的输出路径
project = '14s'
version = 'distill_v1_mlp_student_compare'
config = os.path.basename(__file__)[:-3]

work_dir = os.path.join('/home/bingxing2/home/scx9kwi/posty/model_output/', project, version)
# (确保 work_dir 存在)
if not os.path.exists(work_dir):
    os.makedirs(work_dir, exist_ok=True)
'''




'''
local_rank = 0
# --- 数据路径 ---
# (已修改) 现在使用 data_config 指定文件夹
data_config = {
    # (已修改) 使用你提供的 base_dir
    'base_dir': '/home/bingxing2/home/scx9kwi/posty/data/14s/16-sampled-1s',
    
    # TODO: (重要!) 训练和验证文件夹列表 (请使用你图片中的文件夹名),
    'train_folders': [
        "DATA-16-20240516-0522-add-feature",
        "DATA-16-20240601-0630-add-feature" 
        
    ],
    'val_folders': [
        "DATA-16-20240514-0516-add-feature",
        "DATA-16-20240523-0527-add-feature"
        
    ],
    'test_folders':[
        'DATA-16-20240511-0514-add-feature',
        
    ],
    
    # (已修改) 指定文件名后缀
    'x_suffix': '_x.npy',
    'y_suffix': '_y.npy',
    #pkl 时间信息文件的后缀
    'time_info_suffix': '_time_info.pkl',
            
    #pkl 字典中包含 Y 时间戳的键 (根据你的检查，是这个)
    'time_info_key': 'output_start_times'
}




# --- 训练设置 ---
batch_size = 512
num_workers = 64
rand_seed = 2024


# --- 优化器设置 ---
opt_type = 'adamw'


# --- 模型配置 (ModelCFG) ---
# (注意: 我已重写此类，使其参数与 EnhancedSeq2Seq 匹配)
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


model_cfg = ModelCFG()

# --- 日志记录器 Logger ---
eval_model = '/home/bingxing2/home/scx9kwi/posty/model_output/14s/' + version +  '/best_model/best_model.pth'

if eval_model is not None:
    # (这似乎是一个错字, 'result_path' 未定义, 改为 'work_dir')
    logger = create_logger(work_dir, 'test_stage_1') 
else:
    logger = create_logger(work_dir, 'Train_stage_1')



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