import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import matplotlib.dates as mdates

# 解决 Matplotlib 中文显示乱码问题 (如果你的服务器没有黑体，可以注释掉这部分，图表会显示英文)
#plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans'] 
#plt.rcParams['axes.unicode_minus'] = False 

def generate_evaluation_dashboard(summary_csv_path, plc_pkl_path=None, output_dir='eval_reports'):
    """
    全面分析 14s 风速预测模型性能，并生成可视化图表。
    """
    os.makedirs(output_dir, exist_ok=True)
    print(f"正在读取预测数据: {summary_csv_path}")
    
    # 1. 加载并预处理数据
    df = pd.read_csv(summary_csv_path, parse_dates=['base_time', 'time'])
    
    # 计算预测步长 (Horizon, 1 到 14 秒)
    df['horizon'] = (df['time'] - df['base_time']).dt.total_seconds().astype(int)
    
    # ==============================================================================
    # 维度一：宏观全局误差分布 (误差直方图)
    # ==============================================================================
    print("正在生成: 1. 全局误差分布直方图...")
    global_rmse = np.sqrt((df['error']**2).mean())
    global_mae = df['abs_error'].mean()
    
    plt.figure(figsize=(10, 6))
    sns.histplot(df['error'], bins=100, kde=True, color='royalblue')
    plt.axvline(0, color='red', linestyle='--', linewidth=2, label='Zero Error')
    plt.title(f'Global Prediction Error Distribution\nOverall RMSE: {global_rmse:.4f} | MAE: {global_mae:.4f}', fontsize=14)
    plt.xlabel('Error (Predicted - True) [m/s]', fontsize=12)
    plt.ylabel('Frequency', fontsize=12)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig(os.path.join(output_dir, '01_global_error_distribution.png'), dpi=150, bbox_inches='tight')
    plt.close()

    # ==============================================================================
    # 维度二：误差跟随步长衰减分析 (Error Decay by Horizon)
    # ==============================================================================
    print("正在生成: 2. 误差随步长衰减折线图...")
    horizon_metrics = df.groupby('horizon').apply(
        lambda x: pd.Series({
            'RMSE': np.sqrt((x['error']**2).mean()),
            'MAE': x['abs_error'].mean()
        })
    ).reset_index()

    plt.figure(figsize=(10, 6))
    plt.plot(horizon_metrics['horizon'], horizon_metrics['RMSE'], marker='o', linestyle='-', color='darkred', label='RMSE', linewidth=2.5)
    plt.plot(horizon_metrics['horizon'], horizon_metrics['MAE'], marker='s', linestyle='-', color='darkblue', label='MAE', linewidth=2.5)
    plt.title('Prediction Error Decay over 14-Second Horizon', fontsize=14)
    plt.xlabel('Prediction Horizon (Seconds into the future)', fontsize=12)
    plt.ylabel('Error (m/s)', fontsize=12)
    plt.xticks(range(1, 15))
    plt.grid(True, linestyle=':', alpha=0.7)
    plt.legend(fontsize=12)
    plt.savefig(os.path.join(output_dir, '02_error_decay_by_horizon.png'), dpi=150, bbox_inches='tight')
    plt.close()

    # ==============================================================================
    # 维度三：趋势(斜率)捕捉能力定向评估 (Scatter Plot for Slopes)
    # ==============================================================================
    print("正在生成: 3. 趋势(一阶差分)捕捉能力散点图...")
    # 按样本分组，计算 14 秒内的逐秒变化率
    df_sorted = df.sort_values(by=['sample_id', 'time'])
    df_sorted['true_diff'] = df_sorted.groupby('sample_id')['true_value'].diff()
    df_sorted['pred_diff'] = df_sorted.groupby('sample_id')['predicted_value'].diff()
    
    # 丢弃第一步 (没有差值) 的数据，并在 -2 到 2 m/s/s 范围内进行随机抽样展示 (防止点太密)
    diff_df = df_sorted.dropna(subset=['true_diff', 'pred_diff'])
    sample_diff = diff_df.sample(n=min(20000, len(diff_df)), random_state=42)

    plt.figure(figsize=(8, 8))
    plt.scatter(sample_diff['true_diff'], sample_diff['pred_diff'], alpha=0.15, color='purple', s=10)
    
    # 画对角线 (完美预测线)
    limits = [-2, 2]
    plt.plot(limits, limits, color='red', linestyle='--', linewidth=2, label='Perfect Alignment (y=x)')
    
    # 画象限分割线
    plt.axhline(0, color='black', linewidth=1)
    plt.axvline(0, color='black', linewidth=1)
    
    plt.title('Trend Capture Ability (Step-to-Step Wind Speed Change)', fontsize=14)
    plt.xlabel('True Wind Speed Change $\Delta V_{true}$ (m/s)', fontsize=12)
    plt.ylabel('Predicted Wind Speed Change $\Delta V_{pred}$ (m/s)', fontsize=12)
    plt.xlim(limits); plt.ylim(limits)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.savefig(os.path.join(output_dir, '03_trend_capture_scatter.png'), dpi=150, bbox_inches='tight')
    plt.close()

    # ==============================================================================
    # 维度四：V型风 靶向追踪与可视化 (需结合 PLC 逻辑分析结果)
    # ==============================================================================
    if plc_pkl_path and os.path.exists(plc_pkl_path):
        print("正在生成: 4. V型风 特定工况靶向评估图...")
        plc_df = pd.read_pickle(plc_pkl_path)
        
        # 找出发生 V型风 的时间点
        v_wind_times = plc_df[plc_df['V型风识别标志位'] == True].index
        
        # 找出 summary 中 base_time 与 V型风 触发时间重合的样本
        # 这代表：就在 V型风 发生的那一刻，模型做出的 14 秒未来预测
        v_samples = df[df['base_time'].isin(v_wind_times)]
        
        if not v_samples.empty:
            unique_sample_ids = v_samples['sample_id'].unique()
            print(f"🎯 成功匹配到 {len(unique_sample_ids)} 次 V型风 事件的预测记录。")
            
            # 挑选前 3 个最典型的 V型风 样本画图
            plot_ids = unique_sample_ids[:3]
            fig, axes = plt.subplots(len(plot_ids), 1, figsize=(12, 4 * len(plot_ids)))
            if len(plot_ids) == 1: axes = [axes]
                
            for i, sid in enumerate(plot_ids):
                ax = axes[i]
                sample_data = df[df['sample_id'] == sid].sort_values('time')
                base_t = sample_data['base_time'].iloc[0]
                
                # 画出 14 秒的预测轨迹 vs 真实轨迹
                ax.plot(sample_data['time'], sample_data['true_value'], marker='o', color='black', linewidth=2.5, label='True Wind Speed')
                ax.plot(sample_data['time'], sample_data['predicted_value'], marker='X', color='red', linestyle='--', linewidth=2.5, label='Predicted Wind Speed')
                
                # 提取 PLC 逻辑中该时间段的前后上下文风速，作为背景参考 (截取前后 20 秒)
                context_start = base_t - pd.Timedelta(seconds=10)
                context_end = sample_data['time'].max() + pd.Timedelta(seconds=5)
                context_df = plc_df.loc[context_start:context_end]
                
                if not context_df.empty:
                    ax.plot(context_df.index, context_df['.st_WindSpdOut.Glv.WindSpd.r3sAvg'], color='gray', alpha=0.4, label='Past Context Wind')
                    
                    # 💡 蒙版高亮：PLC 真实处于 V型风 触发状态的时间区间
                    triggered_context = context_df[context_df['V型风识别标志位'] == True]
                    if not triggered_context.empty:
                        ax.axvspan(triggered_context.index.min(), triggered_context.index.max(), color='red', alpha=0.15, label='PLC V-Shape Trigger Zone')

                # 计算该样本的特定误差
                s_rmse = np.sqrt((sample_data['error']**2).mean())
                s_mae = sample_data['abs_error'].mean()
                
                ax.set_title(f"V-Shape Targeting @ {base_t.strftime('%H:%M:%S')} (Subset RMSE: {s_rmse:.2f} | MAE: {s_mae:.2f})", fontsize=13)
                ax.set_ylabel("Wind Speed (m/s)")
                ax.legend(loc='upper right')
                ax.grid(True, linestyle=':', alpha=0.6)
                ax.xaxis.set_major_formatter(mdates.DateFormatter('%H:%M:%S'))
                
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, '04_v_shape_targeted_tracking.png'), dpi=150, bbox_inches='tight')
            plt.close()
        else:
            print("⚠️ 在预测结果中没有找到与 V型风 触发时刻完全重合的 base_time 样本。")
    else:
        print("⏭️ 未提供 PLC 分析文件路径，跳过 V型风 靶向评估。")

    print(f"\n✅ 所有评估图表已生成完毕！请查看 '{output_dir}' 文件夹。")

# ==========================================
# 执行分析
# ==========================================
if __name__ == "__main__":
    # 请替换为你真实的 summary_mlp.csv 路径
    summary_csv = "/home/bingxing2/home/scx9kwi/2026/PLC/output/plc_5s/mlp-dilate-loss-5s-60step/predict/summary_mlp.csv"
    
    # 如果你有之前用 PLC 逻辑分析出来的 pkl 文件，填在这里；如果没有，填 None
    plc_analyzed_pkl = None
    
    generate_evaluation_dashboard(
        summary_csv_path=summary_csv,
        plc_pkl_path=plc_analyzed_pkl,
        output_dir="/home/bingxing2/home/scx9kwi/2026/PLC/output/plc_5s/mlp-dilate-loss-5s-60step/predict/eval_reports"
    )