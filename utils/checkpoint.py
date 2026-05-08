import os
import torch
import torch.nn as nn
from collections import OrderedDict

from .commn import get_rank



def __mkdir__(file_name):
    dir_name = os.path.dirname(file_name)
    if not os.path.exists(dir_name):
        try:
            os.makedirs(dir_name)
        except:
            pass

def save_checkpoint(file_name, model, epoch, optimizer=None, scheduler=None):

    __mkdir__(file_name)
    save_dict = OrderedDict()
    if get_rank() == 0:
        if hasattr(model, 'module'):
            model = model.module
        save_dict['model'] = model.state_dict()
        save_dict['plan'] = dict(epoch=epoch)
        if optimizer is not None:
            save_dict['optimizer'] = optimizer.state_dict()
        if scheduler is not None:
            save_dict['scheduler'] = scheduler.state_dict()
        torch.save(save_dict, file_name)


def load_checkpoint(checkpoint_path, model, optimizer=None, scheduler=None):
    # 加载checkpoint
    if hasattr(model, 'module'):
        model = model.module
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    # 获取模型的参数
    checkpoint_model_keys = [ikey for ikey in checkpoint['model'].keys()]
    # check = checkpoint['model']
    model_dict = model.state_dict()
    check_ = OrderedDict()
    for num, (k, v) in enumerate(model_dict.items()):
        if k != checkpoint_model_keys[num]:
            print('stop')
        check_[k] = checkpoint['model'][checkpoint_model_keys[num]]
    model.load_state_dict(check_)
    # 获取优化器的参数
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint['optimizer'])
    # 获取调度器的参数
    if scheduler is not None:
        scheduler.load_state_dict(checkpoint['scheduler'])

    if 'plan' in checkpoint:
        plan = checkpoint['plan']
    else:
        plan = None

    return model, optimizer, scheduler, plan


def load_checkpoint_fine_tuning(checkpoint_path, model, optimizer=None, scheduler=None):
    # 1. 加载 checkpoint 文件
    print(f"Loading checkpoint from {checkpoint_path} ...")
    checkpoint = torch.load(checkpoint_path, map_location='cpu')

    # 处理 DDP 的 module 前缀 (保持你原来的逻辑)
    if hasattr(model, 'module'):
        model_to_load = model.module
    else:
        model_to_load = model
        
    # 2. 【核心修改】直接加载模型权重，开启 strict=False
    # PyTorch 会自动忽略新加的 LayerNorm (它会随机初始化)
    # 也会自动加载能匹配上的 Encoder 和 Mamba 参数
    state_dict = checkpoint['model']
    msg = model_to_load.load_state_dict(state_dict, strict=False)
    
    print("====== 模型加载报告 ======")
    print(f"缺失的键 (新加的层，将随机初始化): {msg.missing_keys}")
    print(f"多余的键 (旧模型有但新模型没有的): {msg.unexpected_keys}")
    print("==========================")

    # 3. 【重要】优化器和调度器处理
    # 因为你修改了模型结构（加了层），参数数量变了。
    # 旧的 optimizer 状态无法匹配新的参数列表，强行加载会报错。
    # 建议：如果是微调结构，直接放弃旧的 optimizer，使用新的 LR 重新开始。
    
    if optimizer is not None:
        print("警告: 检测到模型结构变化，已跳过 Optimizer 的加载，将使用新初始化的优化器。")
        # optimizer.load_state_dict(checkpoint['optimizer']) # <--- 注释掉这行
        
    if scheduler is not None:
        print("警告: 已跳过 Scheduler 加载，重新开始计数。")
        # scheduler.load_state_dict(checkpoint['scheduler']) # <--- 注释掉这行

    # 处理 plan (保持你原来的逻辑)
    if 'plan' in checkpoint:
        plan = checkpoint['plan']
    else:
        plan = None

    return model, plan