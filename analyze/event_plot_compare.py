import os
import glob
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from pathlib import Path

# ==============================================================================
# ⚙️ 全局配置区
# ==========================================
# 解决画图中文乱码
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 1. 1Hz 物理分析数据的基础路径 (你提供的路径)
DATA_BASE_DIR = '/home/bingxing2/home/scx9kwi/posty/data/14s/16-unzip'

# 2. 模型预测结果的基础路径 (你刚才指定的 output/plc_5s)
PREDICT_BASE_DIR = '/home/bingxing2/home/scx9kwi/2026/PLC/output/plc_5s'

# 3. 关注的异常事件标志位
EVENT_TYPES = [
    '风速下降异常标志位', 
    '风速上升异常标志位'
]

# 画图时截取事件前后的缓冲时间 (秒)
BUFFER_SEC = 60 

# 为不同模型预设对比颜色和线型
COLOR_PALETTE = ['red', 'blue', 'green', 'purple', 'orange']
LINE_STYLES = ['--', '-.', ':', '--', '-.']

# ==============================================================================
# 🛠️ 核心功能函数
# ==============================================================================
def parse_args():
    parser = argparse.ArgumentParser(description='绘制多模型在极端事件下的对比预测图')
    parser.add_argument('--folder', type=str, required=True, help='数据文件夹名 (例如: DATA-16-20240601-0630)')
    parser.add_argument('--models', type=str, required=True, help='逗号分隔的模型version列表')
    return parser.parse_args()

def load_and_stitch_predictions(version_name, folder_name):
    """读取模型在特定数据集下的 summary.csv 并拼接成连续时序"""
    # 路径拼接: output/plc_5s/模型版本/predict/数据集名字/
    predict_dir = os.path.join(PREDICT_BASE_DIR, version_name, 'predict', folder_name)
    
    # 自动寻找以 summary 开头的 csv 文件
    csv_files = glob.glob(os.path.join(predict_dir, 'summary_*.csv'))
    
    if not csv_files:
        print(f"⚠️ 找不到模型预测结果，路径不存在或为空: {predict_dir}")
        return None
        
    summary_path = csv_files[0]
    print(f"📄 找到预测文件: {summary_path}")
    
    df = pd.read_csv(summary_path, parse_dates=['time'])
    # 把每 5s 的重叠预测值取平均，连成一条连续的线
    stitched_df = df.groupby('time')['predicted_value'].mean().reset_index().set_index('time')
    return stitched_df

def plot_events(folder_name, model_versions):
    # ---------------------------------------------------------
    # 1. 加载 1Hz 真实物理数据 (背景真相)
    # ---------------------------------------------------------
    # 兼容你的双层文件夹结构 (DATA-16-xxx/DATA-16-xxx/1hz_complex_wind_analyzed.pkl)
    pkl_path = os.path.join(DATA_BASE_DIR, folder_name, folder_name, '1hz_complex_wind_analyzed.pkl')
    if not os.path.exists(pkl_path):
        # 兼容单层文件夹结构
        pkl_path = os.path.join(DATA_BASE_DIR, folder_name, '1hz_complex_wind_analyzed.pkl')
    
    if not os.path.exists(pkl_path):
        print(f"❌ 找不到 1Hz 背景数据: {pkl_path}")
        return

    print(f"\n📥 正在加载 1Hz 物理分析数据: {pkl_path}")
    plc_df = pd.read_pickle(pkl_path)
    
    # ---------------------------------------------------------
    # 2. 加载所有需要对比的模型预测曲线
    # ---------------------------------------------------------
    preds_dict = {}
    for i, version in enumerate(model_versions):
        stitched_df = load_and_stitch_predictions(version, folder_name)
        if stitched_df is not None:
            preds_dict[version] = {
                'data': stitched_df,
                'color': COLOR_PALETTE[i % len(COLOR_PALETTE)],
                'style': LINE_STYLES[i % len(LINE_STYLES)]
            }

    if not preds_dict:
        print("❌ 所有模型均未找到预测数据，跳过绘图。")
        return

    # ---------------------------------------------------------
    # 3. 扫描并绘制异常事件
    # ---------------------------------------------------------
    for event in EVENT_TYPES:
        if event not in plc_df.columns:
            continue
            
        # 寻找标志位从 False 变 True (1) 和 True 变 False (-1) 的瞬间
        is_event = plc_df[event].astype(int)
        diff = is_event.diff().fillna(0)
        starts = plc_df.index[diff == 1].tolist()
        ends = plc_df.index[diff == -1].tolist()
        
        if not starts:
            print(f"💡 数据段 [{folder_name}] 中未发生 [{event}] 事件。")
            continue
            
        print(f"\n🎯 发现 {len(starts)} 次 [{event}]，开始绘制对比图...")
        
        # 建立输出文件夹 (保存在你要求的 output/plc_5s/模型名/event/数据集名/事件名 目录下)
        primary_model = model_versions[0]
        event_out_dir = Path(PREDICT_BASE_DIR) / primary_model / 'event' / folder_name / event
        os.makedirs(event_out_dir, exist_ok=True)
        
        for i in range(len(starts)):
            ev_start = starts[i]
            # 防止标志位在文件末尾没有闭合
            ev_end = ends[i] if i < len(ends) else plc_df.index[-1]
            
            plot_start = ev_start - pd.Timedelta(seconds=BUFFER_SEC)
            plot_end = ev_end + pd.Timedelta(seconds=BUFFER_SEC)
            
            bg_df = plc_df.loc[plot_start:plot_end]
            if bg_df.empty: continue
            
            plt.figure(figsize=(14, 6))
            
            # --- 绘制黑色的真实风速线 ---
            v_wind_col = '.st_WindSpdOut.Glv.WindSpd.r3sAvg' 
            plt.plot(bg_df.index, bg_df[v_wind_col], color='black', linewidth=2.5, label='True Wind Speed (1Hz)')
            
            # --- 叠加各个模型的预测线 ---
            for v_name, m_info in preds_dict.items():
                m_df = m_info['data'].loc[plot_start:plot_end]
                if not m_df.empty:
                    # 简化图例名称，避免太长挡住曲线
                    short_name = v_name[:25] + "..." if len(v_name) > 25 else v_name
                    plt.plot(m_df.index, m_df['predicted_value'], 
                             color=m_info['color'], linestyle=m_info['style'], 
                             linewidth=2, label=f'Pred: {short_name}')
            
            # --- 高亮标志位触发的时间段 (红色蒙版) ---
            plt.axvspan(ev_start, ev_end, color='red', alpha=0.15, label=f'{event} Trigger Zone')
            
            # 装饰图表
            plt.title(f'{event} Comparison @ {ev_start.strftime("%Y-%m-%d %H:%M:%S")}', fontsize=15, fontweight='bold')
            plt.ylabel('Wind Speed (m/s)', fontsize=12)
            plt.grid(True, linestyle=':', alpha=0.6)
            plt.legend(loc='upper right', ncol=2)
            
            plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%H:%M:%S'))
            plt.xticks(rotation=0)
            
            # 存图
            filename = f"Event_{i+1:03d}_{ev_start.strftime('%d_%H%M%S')}.png"
            plt.savefig(event_out_dir / filename, dpi=150, bbox_inches='tight')
            plt.close()
            
        print(f"✅ [{event}] 的对比图已全部保存至: \n   -> {event_out_dir}")

if __name__ == "__main__":
    args = parse_args()
    # 将逗号分隔的字符串解析为列表
    models_list = [m.strip() for m in args.models.split(',')]
    plot_events(args.folder, models_list)