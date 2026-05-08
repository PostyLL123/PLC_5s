import torch
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler
import numpy as np
import os
import bisect

class WindSpeedDataset(Dataset):
    """
    内存高效版的风速预测数据集 (Lazy Loading)。
    数据在 __getitem__ 时才从磁盘读取，极大降低内存占用。
    """
    def __init__(self, base_dir, folder_list, x_suffix, y_suffix, x_normalizer, y_normalizer, device=None):
        print(f"正在初始化数据集 (Lazy Loading mode)...")
        
        self.x_normalizer = x_normalizer
        self.y_normalizer = y_normalizer
        
        # 存储文件信息的列表：[{'x_path': str, 'y_path': str, 'count': int, 'start_idx': int}, ...]
        self.file_info = []
        # 用于快速定位索引属于哪个文件的累积计数列表
        self.cumulative_sizes = []
        
        total_samples = 0
        
        for folder in folder_list:
            x_filename = folder + x_suffix
            y_filename = folder + y_suffix
            
            x_file_path = os.path.join(base_dir, folder, x_filename)
            y_file_path = os.path.join(base_dir, folder, y_filename)
            
            try:
                # 使用 mmap_mode='r' 只是为了快速读取 shape，不加载数据进内存
                # 注意：这里我们假设文件存在且格式正确
                if not os.path.exists(x_file_path) or not os.path.exists(y_file_path):
                     print(f"  -> 警告: 文件缺失 {folder}。跳过。")
                     continue

                # 仅读取头部信息获取形状
                x_shape = np.load(x_file_path, mmap_mode='r').shape
                y_shape = np.load(y_file_path, mmap_mode='r').shape
                
                # 验证样本数
                if x_shape[0] != y_shape[0]:
                    print(f"  -> 警告: {folder} 中 X({x_shape[0]}) 和 Y({y_shape[0]}) 样本数不匹配! 跳过。")
                    continue
                
                count = x_shape[0]
                
                # 记录文件元数据
                self.file_info.append({
                    'x_path': x_file_path,
                    'y_path': y_file_path,
                    'count': count,
                    'start_idx': total_samples # 该文件在全局索引中的起始位置
                })
                
                total_samples += count
                self.cumulative_sizes.append(total_samples)
                
            except Exception as e:
                print(f"  -> 初始化读取 {folder} 时出错: {e}。跳过。")

        self.total_length = total_samples
        
        if self.total_length == 0:
            raise RuntimeError("未能成功索引任何数据! 请检查路径配置。")

        print("数据索引构建完毕。")
        print(f"  总样本数: {self.total_length}")
        print(f"  加载文件数: {len(self.file_info)}")

    def __len__(self):
        return self.total_length

    def __getitem__(self, index):
        # 1. 找到该 index 属于哪个文件
        # bisect_right 可以在累积列表中快速找到位置
        file_idx = bisect.bisect_right(self.cumulative_sizes, index)
        
        # 边界修正：bisect返回的是插入点，如果正好是分界线需要处理
        if file_idx >= len(self.file_info):
            file_idx = len(self.file_info) - 1
        if index < self.file_info[file_idx]['start_idx']: 
            # 这种情况通常发生在 index 正好等于某个 cumulative_size 时，bisect_right 会指向下一个，
            # 但实际上索引属于上一个文件（因为索引是从0开始的）
            # 不过由于 bisect_right 的特性和 index < total_samples 的前提，
            # index 应该总是小于 cumulative_sizes[file_idx] 且 >= cumulative_sizes[file_idx-1]
            # 这里做一个简单修正以防万一
             file_idx -= 1

        file_data = self.file_info[file_idx]
        
        # 2. 计算在该文件内部的相对索引
        local_idx = index - file_data['start_idx']
        
        # 3. 使用 mmap 读取具体的那一行数据 (Disk I/O 发生在这里)
        # mmap_mode='r' 允许我们将文件视为数组，但只读取访问的部分
        x_sample = np.load(file_data['x_path'], mmap_mode='r')[local_idx]
        y_sample = np.load(file_data['y_path'], mmap_mode='r')[local_idx]
        
        # 4. 数据拷贝 (因为 mmap 返回的是只读视图，如果后续需要修改或由 torch 处理，最好 copy 一份)
        x_sample = x_sample.copy()
        y_sample = y_sample.copy()
        
        # 5. 归一化处理 (Transform)
        # 注意：sklearn 的 scaler 通常期望 (N, Features) 的 2D 输入
        # 如果 x_sample 是 1D (Features,)，需要 reshape 成 (1, Features) 再变回来
        if self.x_normalizer:
            # 假设 x_sample 维度是 (Features,) 或 (Seq_len, Features)
            # 根据你的数据维度调整。这里假设是简单的 (Features,) 或 scaler 支持的格式
            if x_sample.ndim == 1:
                x_sample = self.x_normalizer.transform(x_sample.reshape(1, -1)).flatten()
            else:
                # 如果是时序数据 (Seq, Feat)，通常 scaler 只能处理 2D，需要特殊处理
                # 这里假设你的 normalizer 可以直接处理或者数据已经是平铺的
                # 简单起见，按标准 2D 处理：
                orig_shape = x_sample.shape
                x_sample = self.x_normalizer.transform(x_sample.reshape(-1, orig_shape[-1])).reshape(orig_shape)

        if self.y_normalizer:
            if y_sample.ndim == 1:
                y_sample = self.y_normalizer.transform(y_sample.reshape(1, -1)).flatten()
            else:
                orig_shape = y_sample.shape
                y_sample = self.y_normalizer.transform(y_sample.reshape(-1, orig_shape[-1])).reshape(orig_shape)
        
        # 6. 转为 Tensor
        return torch.tensor(x_sample, dtype=torch.float32), torch.tensor(y_sample, dtype=torch.float32)

def get_train_valid_dataloaders(
    data_config,
    batch_size, 
    x_normalizer,
    y_normalizer,
    num_workers=0, # 建议设置为 4 或 8，因为现在有磁盘IO
    pin_memory=True,
    distributed=False 
):
    """
    创建训练和验证 Dataloaders。
    """
    
    # 1. 创建训练数据集
    train_dataset = WindSpeedDataset(
        base_dir=data_config['base_dir'],
        folder_list=data_config['train_folders'],
        x_suffix=data_config['x_suffix'],
        y_suffix=data_config['y_suffix'],
        x_normalizer=x_normalizer,
        y_normalizer=y_normalizer,
    )
    
    # 配置训练集 Sampler
    if distributed:
        train_sampler = DistributedSampler(train_dataset, shuffle=True)
        train_shuffle = False 
    else:
        train_sampler = None
        train_shuffle = True

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=train_shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        sampler=train_sampler
    )
    
    # 2. 创建验证数据集
    val_dataset = WindSpeedDataset(
        base_dir=data_config['base_dir'],
        folder_list=data_config['val_folders'],
        x_suffix=data_config['x_suffix'],
        y_suffix=data_config['y_suffix'],
        x_normalizer=x_normalizer,
        y_normalizer=y_normalizer
    )
    
    # 配置验证集 Sampler
    if distributed:
        val_sampler = DistributedSampler(val_dataset, shuffle=False)
    else:
        val_sampler = None

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False, 
        num_workers=num_workers,
        pin_memory=pin_memory,
        sampler=val_sampler
    )
    
    print("\nDataloaders 创建成功。")
    return train_loader, val_loader

def get_test_dataloaders(
    data_config,
    batch_size, 
    x_normalizer,
    y_normalizer,
    num_workers=0,
    pin_memory = True
):
    test_dataset = WindSpeedDataset(
        base_dir=data_config['base_dir'],
        folder_list=data_config['test_folders'],
        x_suffix=data_config['x_suffix'],
        y_suffix=data_config['y_suffix'],
        x_normalizer=x_normalizer,
        y_normalizer=y_normalizer,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False, 
        num_workers=num_workers,
        pin_memory=pin_memory
    )
    
    print("\nDataloaders 创建成功。")
    return test_loader