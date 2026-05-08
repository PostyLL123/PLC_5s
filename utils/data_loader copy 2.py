import torch
from torch.utils.data import Dataset, DataLoader
# NOTE: 1. 导入 DistributedSampler
from torch.utils.data.distributed import DistributedSampler 
import numpy as np
import os

class WindSpeedDataset(Dataset):
    """
    用于风速预测的自定义PyTorch数据集。
    """
    def __init__(self, base_dir, folder_list, x_suffix, y_suffix, x_normalizer, y_normalizer, device=None):
        print(f"正在从基础目录 '{base_dir}' 加载数据文件夹...")
        
        all_x_data = []
        all_y_data = []
        
        for folder in folder_list:
            x_filename = folder + x_suffix
            y_filename = folder + y_suffix
            
            x_file_path = os.path.join(base_dir, folder, x_filename)
            y_file_path = os.path.join(base_dir, folder, y_filename)
            
            # print(f"  -> 正在加载: {folder}/{x_filename} 和 {folder}/{y_filename}")
            try:
                x_data = np.load(x_file_path)
                y_data = np.load(y_file_path)
                
                # 验证样本数
                if x_data.shape[0] != y_data.shape[0]:
                    print(f"  -> 警告: 文件夹 {folder} 中的 X 和 Y 样本数不匹配! 跳过此文件夹。")
                    continue
                    
                all_x_data.append(x_data)
                all_y_data.append(y_data)
                
            except FileNotFoundError as e:
                print(f"  -> 错误: 找不到文件! {e}。跳过此文件夹。")
            except Exception as e:
                print(f"  -> 加载 {folder} 时出错: {e}。跳过此文件夹。")

        if not all_x_data or not all_y_data:
            raise RuntimeError("未能成功加载任何数据! 请检查 config 中的 'data_config' 路径。")

        # 将所有加载的数据连接成一个大数组
        combined_x = np.concatenate(all_x_data, axis=0)
        combined_y = np.concatenate(all_y_data, axis=0)
        scaled_x = x_normalizer.transform(combined_x)
        scaled_y = y_normalizer.transform(combined_y)
        
        # 将 Numpy 数组转换为 PyTorch 张量
        self.X = torch.tensor(scaled_x, dtype=torch.float32)
        self.Y = torch.tensor(scaled_y, dtype=torch.float32)
        
        # 验证样本数是否匹配
        if self.X.shape[0] != self.Y.shape[0]:
            raise ValueError(f"X 和 Y 的样本数不匹配! "
                             f"X 有 {self.X.shape[0]} 个样本, "
                             f"Y 有 {self.Y.shape[0]} 个样本。")

        print("数据加载完毕。")
        print(f"  输入 X 形状: {self.X.shape}")
        print(f"  目标 Y 形状: {self.Y.shape}")
        print(f"  总样本数: {self.X.shape[0]}")

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, index):
        return self.X[index], self.Y[index]

# NOTE: 2. 修改函数参数，增加 distributed=False
def get_train_valid_dataloaders(
    data_config,
    batch_size, 
    x_normalizer,
    y_normalizer,
    num_workers=0,
    pin_memory=True,
    distributed=False 
):
    """
    创建训练和验证 Dataloaders。
    增加 distributed 参数以支持多卡训练。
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
    
    # NOTE: 3. 配置训练集 Sampler
    if distributed:
        # 多卡模式：使用 DistributedSampler，它会自动将数据分片
        train_sampler = DistributedSampler(train_dataset, shuffle=True)
        train_shuffle = False # 使用 Sampler 时，DataLoader 的 shuffle 必须为 False
    else:
        # 单卡模式：不使用 Sampler，直接让 DataLoader shuffle
        train_sampler = None
        train_shuffle = True

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=train_shuffle, # NOTE: 这里使用变量
        num_workers=num_workers,
        pin_memory=pin_memory,
        sampler=train_sampler  # NOTE: 传入 sampler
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
    
    # NOTE: 4. 配置验证集 Sampler
    if distributed:
        # 验证集通常不需要 shuffle，但也需要 sampler 来分片数据(或者只在主卡验证)
        val_sampler = DistributedSampler(val_dataset, shuffle=False)
    else:
        val_sampler = None

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False, 
        num_workers=num_workers,
        pin_memory=pin_memory,
        sampler=val_sampler # NOTE: 传入 sampler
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
    # 测试集通常不需要多卡并行跑，或者在单卡上跑即可，暂不修改
    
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