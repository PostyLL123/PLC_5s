import os
import subprocess

# ==========================================
# ⚙️ Hydra 自动化流水线配置区
# ==========================================
# 1. 你想测试的数据月份/文件夹列表 (保持不变)
TEST_FOLDERS = [
    
    #'DATA-16-20240901-0930',
    'DATA-16-20240511-0514',
    #'DATA-16-20240601-0630',
    #'DATA-16-20240701-0731',
    #'DATA-16-20240801-0831',
    #'DATA-16-20241001-1031'
]

# 2. 🌟 核心修改：模型字典
# 因为 Hydra 输出常带有时间戳，最稳妥的方式是直接给出要对比的各个模型的绝对路径。
# 键(Key): 模型的简称 (将传给画图脚本做 label)
# 值(Value): 包含权重路径和 normalizer 路径的字典
MODELS_TO_TEST = {
    "4 feature 128 8": {
        "eval_model": "/home/bingxing2/home/scx9kwi/2026/PLC/output/plc_5s/4 feature 128 8/best_model/best_model.pth",
        "normalizer_dir": "/home/bingxing2/home/scx9kwi/2026/PLC/output/plc_5s/4 feature 128 8/normalizer"
    },
    #"baseline_12feature": {
        #"eval_model": "/home/bingxing2/home/scx9kwi/2026/PLC/output/plc_5s/mlp-baseline-yyy/best_model/best_model.pth",
        #"normalizer_dir": "/home/bingxing2/home/scx9kwi/2026/PLC/output/plc_5s/mlp-baseline-yyy/normalizer"
    #}
}

# 3. 核心文件路径
# 请确认你的新工程目录名字，如果是 5s_predict_hydra 请修改这里
PROJECT_ROOT = '/home/bingxing2/home/scx9kwi/2026/PLC/5s_predict_hydra' 
TEST_SCRIPT = 'test.py'  # 使用相对路径即可，因为下面 cwd 会切换
PLOT_SCRIPT = 'analyze/event_plot_compare.py'

if __name__ == "__main__":
    print("🚀 开始执行 基于 Hydra 的 批量推理与对比绘图流水线...")
    
    for folder in TEST_FOLDERS:
        print(f"\n{'='*50}")
        print(f"📂 当前处理数据期间: {folder}")
        print(f"{'='*50}")
        
        for model_name, paths in MODELS_TO_TEST.items():
            print(f"\n▶ 正在处理模型: {model_name}")
            
            eval_model = paths['eval_model']
            norm_dir = paths['normalizer_dir']
            
            # 🌟 魔法在此：利用 Hydra 的命令行参数覆盖 (Overrides)
            # 注意：列表传递给 Hydra 时，外层要用双引号，里面用单引号包围字符串
            cmd = (
                f"python {TEST_SCRIPT} "
                f"data.test_folders=\"['{folder}']\" "
                f"eval_model=\"{eval_model}\" "
                f"normalizer_dir=\"{norm_dir}\" "
                f"version=\"{model_name}\" " # 可选：把输出文件夹打上别名标签
            )
            
            print(f"⏳ 正在执行推理:\n {cmd}")
            
            # 执行预测
            process = subprocess.run(cmd, shell=True, cwd=PROJECT_ROOT)
            if process.returncode != 0:
                print(f"❌ 模型 {model_name} 推理执行失败，跳过。")
                continue
                
        # 3. 调用画图脚本
        print(f"\n🎨 当前月份所有模型推理完毕，开始执行对比绘图...")
        models_str = ",".join(MODELS_TO_TEST.keys())
        plot_cmd = f"python {PLOT_SCRIPT} --folder {folder} --models \"{models_str}\""
        
        print(f"⏳ 正在执行绘图命令: {plot_cmd}")
        subprocess.run(plot_cmd, shell=True, cwd=PROJECT_ROOT)
        
    print("\n🎉 全流水线任务圆满完成！")