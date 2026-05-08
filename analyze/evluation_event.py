import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import os
import matplotlib.dates as mdates

plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def calculate_max_drop_and_rise(trajectory):
    """
    极速计算 14 秒序列中的最大下降幅度和最大上升幅度。
    这完美复刻了 PLC 中 "Max 发生在 Min 之前" (下降) 和 "Min 发生在 Max 之前" (上升) 的机理。
    """
    # 计算累积最大值和最小值
    running_max = np.maximum.accumulate(trajectory)
    running_min = np.minimum.accumulate(trajectory)
    
    # 最大下降：之前的最高点减去当前的低点
    max_drop = np.max(running_max - trajectory)
    # 最大上升：当前的高点减去之前的最低点
    max_rise = np.max(trajectory - running_min)
    
    return max_drop, max_rise

def evaluate_event_classification(summary_csv_path, threshold=5.0, output_dir='eval_reports'):
    """
    将连续风速预测转化为事件预警分类，计算召回率、漏报率等核心工业指标。
    """
    os.makedirs(output_dir, exist_ok=True)
    print(f"📥 正在加载预测数据并重组为矩阵: {summary_csv_path}")
    
    df = pd.read_csv(summary_csv_path, parse_dates=['base_time', 'time'])
    df['horizon'] = (df['time'] - df['base_time']).dt.total_seconds().astype(int)
    
    # 巧妙利用 pivot 将长表转为 (N_samples, 14) 的矩阵，极大提升计算速度
    true_matrix = df.pivot(index='base_time', columns='horizon', values='true_value').dropna().values
    pred_matrix = df.pivot(index='base_time', columns='horizon', values='predicted_value').dropna().values
    base_times = df.pivot(index='base_time', columns='horizon', values='true_value').dropna().index
    
    print(f"⚙️ 正在使用物理机理阈值 ({threshold} m/s) 扫描 {len(base_times)} 个时间窗口...")
    
    # 初始化事件标志位 (0: 无事件, 1: 下降异常, 2: 上升异常)
    # 这里为了图表直观，我们重点评估最致命的 "风速下降异常" (二分类: 0或1)
    y_true_drop_event = np.zeros(len(base_times))
    y_pred_drop_event = np.zeros(len(base_times))
    
    for i in range(len(base_times)):
        true_drop, _ = calculate_max_drop_and_rise(true_matrix[i])
        pred_drop, _ = calculate_max_drop_and_rise(pred_matrix[i])
        
        if true_drop >= threshold: y_true_drop_event[i] = 1
        if pred_drop >= threshold: y_pred_drop_event[i] = 1

    # ==============================================================================
    # 1. 定量化指标计算 (混淆矩阵)
    # ==============================================================================
    cm = confusion_matrix(y_true_drop_event, y_pred_drop_event)
    TN, FP, FN, TP = cm.ravel() if cm.size == 4 else (cm[0,0], 0, 0, 0)
    
    # 核心工业指标
    recall = TP / (TP + FN) if (TP + FN) > 0 else 0           # 召回率 (真报警被抓住的概率)
    miss_rate = FN / (TP + FN) if (TP + FN) > 0 else 0        # 漏报率 (最致命的指标)
    precision = TP / (TP + FP) if (TP + FP) > 0 else 0        # 准确率 (报了警之后，确实是真警报的概率)
    false_alarm_rate = FP / (FP + TN) if (FP + TN) > 0 else 0 # 误报率 (狼来了的频率)
    
    print("\n" + "="*50)
    print("🚨 极端风速下降事件 - 预警能力诊断报告")
    print("="*50)
    print(f"总样本数 (滑动窗口): {len(base_times)}")
    print(f"真实发生异常次数    : {int(TP + FN)}")
    print(f"模型发出警报次数    : {int(TP + FP)}")
    print("-" * 50)
    print(f"✅ 成功命中 (TP)    : {TP}")
    print(f"❌ 致命漏报 (FN)    : {FN}  --> 漏报率 (Miss Rate)     : {miss_rate*100:.2f}%")
    print(f"🐺 虚假误报 (FP)    : {FP}  --> 误报率 (False Alarm)   : {false_alarm_rate*100:.2f}%")
    print(f"🎯 预警召回率(Recall): {recall*100:.2f}%  (控制工程师最看重)")
    print(f"🔫 预警精确率(Prec.) : {precision*100:.2f}% (越高说明模型越不乱叫)")
    print("="*50)

    # ==============================================================================
    # 2. 可视化：混淆矩阵热力图
    # ==============================================================================
    plt.figure(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, annot_kws={"size": 16},
                xticklabels=['Predict Normal', 'Predict Drop Alarm'], 
                yticklabels=['True Normal', 'True Drop Alarm'])
    plt.title('Alarm Trigger Confusion Matrix', fontsize=15)
    plt.ylabel('Ground Truth', fontsize=12)
    plt.xlabel('Model Prediction', fontsize=12)
    plt.savefig(os.path.join(output_dir, '05_alarm_confusion_matrix.png'), dpi=150, bbox_inches='tight')
    plt.close()

    # ==============================================================================
    # 3. 可视化：时序预警对齐图 (Gannt Chart Style Timeline)
    # 选择真实发生异常最密集的一段时间进行展示
    # ==============================================================================
    print("正在生成: 预警事件时序对齐总览图...")
    results_df = pd.DataFrame({
        'time': base_times,
        'true_alarm': y_true_drop_event,
        'pred_alarm': y_pred_drop_event
    }).set_index('time')
    
    # 找到报警最密集的那一天/几小时
    if results_df['true_alarm'].sum() > 0:
        # 寻找包含最多 1 的 2小时窗口
        rolling_alarms = results_df['true_alarm'].rolling('2H').sum()
        peak_time = rolling_alarms.idxmax()
        zoom_start = peak_time - pd.Timedelta(hours=2)
        zoom_end = peak_time + pd.Timedelta(minutes=30)
        
        zoom_df = results_df.loc[zoom_start:zoom_end]
        
        plt.figure(figsize=(15, 4))
        # 用不同高度的竖线模拟“警报灯”亮起
        plt.vlines(zoom_df[zoom_df['true_alarm'] == 1].index, ymin=0, ymax=0.8, color='black', linewidth=2, label='True Event Triggered', alpha=0.7)
        plt.vlines(zoom_df[zoom_df['pred_alarm'] == 1].index, ymin=0.2, ymax=1.0, color='red', linewidth=2, label='Predicted Event Triggered', alpha=0.5)
        
        plt.title(f'Alarm Timeline Alignment (Zoomed to Peak Event Period: {zoom_start.strftime("%H:%M")} to {zoom_end.strftime("%H:%M")})', fontsize=14)
        plt.yticks([0.4, 0.9], ['True Alarms', 'Predicted Alarms'], fontsize=12)
        plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%H:%M:%S'))
        plt.grid(True, axis='x', linestyle=':', alpha=0.6)
        plt.legend(loc='upper right')
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, '06_alarm_timeline_alignment.png'), dpi=150)
        plt.close()
    else:
        print("💡 当前数据集中无真实报警事件，跳过时序对齐图生成。")

# 运行脚本
if __name__ == "__main__":
    summary_csv = "/home/bingxing2/home/scx9kwi/2026/PLC/output/plc_5s/mlp-dilate-loss-5s-60step/predict/summary_mlp.csv"
    evaluate_event_classification(summary_csv_path=summary_csv, threshold=5.0)