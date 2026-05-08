import os
import sys

# --- 路径设置 ---
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..', '..'))
sys.path.append(project_root)
from utils.logger import create_logger

# 基础工作目录 (保持与训练时一致，以便自动找到 normalizer 和 weights)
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
# 3. 测试数据配置
# ==============================================================================
data_config = {
    'base_dir': '/home/bingxing2/home/scx9kwi/2026/PLC/5s_predict/data/model_input',
    
    # 测试集文件夹 (请确认是否使用这段数据作为测试)
    'test_folders': ['DATA-16-20241001-1031'],
    
    'data_suffix': 'final_selected_features.pkl',  
    'input_len': 60,                     
    'output_len': 5,                     
    'interval': 5,                        
    'target_col': 'WindSpd_mean',
    
    # ⚡️ 专为 Test 阶段新增：指定时间列，用于 test.py 动态切片提取时间戳
    'time_col': 'time'
}

# ==============================================================================
# 4. 标准化器路径 (必须与训练时严格一致)
# ==============================================================================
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

# ==============================================================================
# 5. 测试及环境参数
# ==============================================================================
batch_size = 512
rand_seed = 2024

# ⚡️ 注意：虽然你 train 里面写了 64，但在全内存动态切片模式下，
# 测试时改为 8 或 16 速度就非常快了，写 64 反而容易引发进程堵塞报错。
num_workers = 8 

# --- 待测试的模型权重路径 ---
# 请根据你 train.py 实际保存模型的习惯进行调整。这里默认在 best_model 子文件夹下
eval_model = os.path.join(work_dir, 'best_model', 'best_model.pth')
# 如果你的代码直接将模型保存在 work_dir 根目录，请修改为:
# eval_model = os.path.join(work_dir, 'best_model.pth')

# Logger
logger = create_logger(work_dir, 'Test_MLP')