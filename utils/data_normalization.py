import os
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import StandardScaler

def normalization(cfg):
    """
    读取训练集的连续 .pkl 文件，分离 X 和 Y，拟合 StandardScaler 并保存。
    注意：为了防止数据穿越，只读取 train_folders 下的数据！
    """
    print("开始进行数据标准化 (Normalization) 的拟合...")
    
    data_cfg = cfg.data_config
    base_dir = data_cfg['base_dir']
    train_folders = data_cfg['train_folders']
    data_suffix = data_cfg['data_suffix']
    target_col = data_cfg['target_col']
    
    x_scaler = StandardScaler()
    y_scaler = StandardScaler()
    
    all_x_data = []
    all_y_data = []
    
    # 1. 遍历收集所有训练数据
    for folder in train_folders:
        file_path = os.path.join(base_dir, folder, data_suffix)
        if not os.path.exists(file_path):
            print(f"警告: 找不到训练数据 {file_path}")
            continue
            
        # 读取 DataFrame
        df = pd.read_pickle(file_path)
        
        # 提取 X (所有特征) 和 Y (目标列)
        # 保持 numpy array 格式以加速计算
        all_x_data.append(df.values.astype(np.float32))
        all_y_data.append(df[[target_col]].values.astype(np.float32)) # 保持二维 (N, 1) 供 Scaler 使用
        
    if not all_x_data:
        raise ValueError("没有找到任何训练数据，无法拟合 Normalizer！")
        
    # 2. 拼接所有训练数据并拟合 (Fit)
    print(" -> 正在合并训练数据并拟合 Scaler...")
    full_x_array = np.vstack(all_x_data)
    full_y_array = np.vstack(all_y_data)
    
    x_scaler.fit(full_x_array)
    y_scaler.fit(full_y_array)
    
    # 3. 确保存储目录存在并保存
    os.makedirs(os.path.dirname(cfg.normalizer['x']), exist_ok=True)
    os.makedirs(os.path.dirname(cfg.normalizer['y']), exist_ok=True)
    
    joblib.dump(x_scaler, cfg.normalizer['x'])
    joblib.dump(y_scaler, cfg.normalizer['y'])
    
    print(f"✅ 标准化文件已成功保存至:\n  X: {cfg.normalizer['x']}\n  Y: {cfg.normalizer['y']}")
    
    # 释放内存
    del all_x_data, all_y_data, full_x_array, full_y_array

def load_normalizer(path):
    """原有的加载函数无需改动，用 joblib 或 pickle 加载即可"""
    if os.path.exists(path):
        return joblib.load(path)
    else:
        raise FileNotFoundError(f"找不到 Normalizer 文件: {path}")