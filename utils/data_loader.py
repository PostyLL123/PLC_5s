import torch
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler 
import pandas as pd
import numpy as np
import os
import gc

class WindSpeedDataset(Dataset):
    """
    单文件连续时序全量加载 + 动态滑动切片 (Zero-Redundancy RAM-Optimized)
    """
    def __init__(self, base_dir, folder_list, data_suffix, x_normalizer, y_normalizer, 
                 input_len=120, output_len=14, interval=5, target_col='WindSpd_mean', feature_indices=None):
        
        self.input_len = input_len
        self.output_len = output_len
        self.interval = interval
        
        # 存放每个文件的全量连续 Tensor
        self.data_blocks_X = []
        self.data_blocks_Y = []
        
        # 存放所有合法的切片索引：(文件块的索引, 该文件内的起始行号)
        self.valid_indices = []
        self.feature_indices = feature_indices
        
        total_valid_samples = 0
        
        for block_idx, folder in enumerate(folder_list):
            file_path = os.path.join(base_dir, folder, data_suffix)
            if not os.path.exists(file_path):
                continue
                
            # 1. 读取连续数据的 DataFrame
            df = pd.read_pickle(file_path)
            
            # 2. 分离特征 (X) 和 目标 (Y)
            X_raw = df.values.astype(np.float32)
            Y_raw = df[[target_col]].values.astype(np.float32) # 保持 (N, 1)
            
            # 3. 内存中极速归一化
            if x_normalizer:
                X_raw = x_normalizer.transform(X_raw)
            if y_normalizer:
                Y_raw = y_normalizer.transform(Y_raw)
            if self.feature_indices is not None:
                X_raw = X_raw[:, self.feature_indices]
                
            # 4. 存入内存块
            self.data_blocks_X.append(torch.from_numpy(X_raw))
            self.data_blocks_Y.append(torch.from_numpy(Y_raw))
            
            # 5. 计算当前文件的合法滑动窗口
            total_len = len(df)
            window_size = input_len + output_len
            starts = np.arange(0, total_len - window_size + 1, interval)
            
            for start in starts:
                self.valid_indices.append((block_idx, start))
                
            total_valid_samples += len(starts)
            
            # 释放 pandas 对象，防止 OOM
            del df
            gc.collect()

    def __len__(self):
        return len(self.valid_indices)

    def __getitem__(self, index):
        # 1. 查表：当前切片属于哪个文件，以及起始位置
        block_idx, start_idx = self.valid_indices[index]
        
        # 2. 计算切片边界
        end_x = start_idx + self.input_len
        end_y = end_x + self.output_len
        
        # 3. 实时切出张量
        X_seq = self.data_blocks_X[block_idx][start_idx : end_x]
        # Y_seq 截取并压缩掉最后一个维度，变成形状 (output_len,) 以适配 Loss 函数
        Y_seq = self.data_blocks_Y[block_idx][end_x : end_y].squeeze(-1) 
        
        return X_seq, Y_seq


def get_train_valid_dataloaders(
    data_config, batch_size, x_normalizer, y_normalizer, 
    num_workers=0, pin_memory=True, distributed=False
):
    # 解析参数，增加默认值兜底防报错
    input_len = data_config.get('input_len', 120)
    output_len = data_config.get('output_len', 14)
    interval = data_config.get('interval', 5)
    target_col = data_config.get('target_col', 'WindSpd_mean')
    data_suffix = data_config.get('data_suffix', 'processed_data.pkl')
    feature_indices = data_config.get('feature_indices', None)

    train_dataset = WindSpeedDataset(
        base_dir=data_config['base_dir'],
        folder_list=data_config['train_folders'],
        data_suffix=data_suffix, 
        x_normalizer=x_normalizer,
        y_normalizer=y_normalizer,
        input_len=input_len,
        output_len=output_len,
        interval=interval,
        target_col=target_col,
        feature_indices=feature_indices
    )
    
    if distributed:
        train_sampler = DistributedSampler(train_dataset, shuffle=True)
        train_shuffle = False
    else:
        train_sampler = None
        train_shuffle = True

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=train_shuffle, 
        num_workers=num_workers, pin_memory=pin_memory, sampler=train_sampler
    )
    
    val_dataset = WindSpeedDataset(
        base_dir=data_config['base_dir'],
        folder_list=data_config['val_folders'],
        data_suffix=data_suffix,
        x_normalizer=x_normalizer,
        y_normalizer=y_normalizer,
        input_len=input_len,
        output_len=output_len,
        interval=interval,
        target_col=target_col,
        feature_indices=feature_indices
    )
    
    if distributed:
        val_sampler = DistributedSampler(val_dataset, shuffle=False)
    else:
        val_sampler = None

    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False, 
        num_workers=num_workers, pin_memory=pin_memory, sampler=val_sampler
    )
    
    return train_loader, val_loader


def get_test_dataloaders(
    data_config, batch_size, x_normalizer, y_normalizer, 
    num_workers=0, pin_memory=True
):
    input_len = data_config.get('input_len', 120)
    output_len = data_config.get('output_len', 14)
    interval = data_config.get('interval', 5)
    target_col = data_config.get('target_col', 'WindSpd_mean')
    data_suffix = data_config.get('data_suffix', 'processed_data.pkl')
    feature_indices = data_config.get('feature_indices', None)

    test_dataset = WindSpeedDataset(
        base_dir=data_config['base_dir'],
        folder_list=data_config['test_folders'],
        data_suffix=data_suffix,
        x_normalizer=x_normalizer,
        y_normalizer=y_normalizer,
        input_len=input_len,
        output_len=output_len,
        interval=interval,
        target_col=target_col,
        feature_indices=feature_indices
    )

    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False, 
        num_workers=num_workers, pin_memory=pin_memory
    )
    
    return test_loader