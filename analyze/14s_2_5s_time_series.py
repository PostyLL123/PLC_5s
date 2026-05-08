import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# 解决 Matplotlib 中文显示
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def load_and_stitch_data(summary_csv_path, max_lead_time_seconds=5):
    """
    加载 summary.csv，过滤出前 max_lead_time_seconds 秒的预测，并将它们拼接成连续曲线
    假设数据中包含: time (具体时间), base_time (预测起报时间), true_value, predicted_value
    """
    print(f"📥 正在加载数据: {summary_csv_path}")
    df = pd.read_csv(summary_csv_path, parse_dates=['time', 'base_time'])
    
    # 新增逻辑：计算预测步长（秒）
    # lead_time 表示该数据点是基准时间之后的第几秒的预测
    df['lead_time'] = (df['time'] - df['base_time']).dt.total_seconds()
    
    # 过滤：只保留前 5s 的输出 (lead_time <= 5 且 > 0)
    print(f"✂️ 正在截取前 {max_lead_time_seconds}s 的模型输出...")
    df_filtered = df[(df['lead_time'] > 0) & (df['lead_time'] <= max_lead_time_seconds)]
    
    # 将截取后的 5s 预测按真实的发生时间(time)进行排序和去重合并
    df_stitched = df_filtered.groupby('time').agg({
        'true_value': 'mean',
        'predicted_value': 'mean'
    }).reset_index().sort_values('time')
    
    return df_stitched

def generate_interactive_plotly(df, output_dir):
    """
    方案一：生成可以自由缩放的交互式 HTML 网页
    """
    print("🌐 正在生成交互式 Plotly HTML 报告...")
    fig = go.Figure()

    # 添加真实风速线
    fig.add_trace(go.Scatter(
        x=df['time'], y=df['true_value'],
        mode='lines', name='真实风速 (True)',
        line=dict(color='black', width=2)
    ))

    # 添加预测风速线
    fig.add_trace(go.Scatter(
        x=df['time'], y=df['predicted_value'],
        mode='lines', name='预测风速 (Pred)',
        line=dict(color='red', width=2, dash='dot')
    ))

    fig.update_layout(
        title='连续 5s 步长风速预测时序图 (截取自14s模型，框选放大查看细节)',
        xaxis_title='时间',
        yaxis_title='风速 (m/s)',
        hovermode='x unified', # 悬停时同时显示两根线的值
        template='plotly_white',
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01)
    )

    # 启用下方的时间拖动条 (Range Slider)
    fig.update_xaxes(rangeslider_visible=True)

    html_path = os.path.join(output_dir, 'interactive_continuous_series_14s_to_5s.html')
    fig.write_html(html_path)
    print(f"✅ 交互式报告已生成: {html_path}")

def generate_chunked_static_plots(df, output_dir, chunk_minutes=30):
    """
    方案二：将超长时序切分为固定时间段 (如每30分钟一张图)，批量保存
    """
    print(f"📸 正在生成静态切片图 (每 {chunk_minutes} 分钟一张)...")
    chunk_dir = os.path.join(output_dir, 'time_chunks')
    os.makedirs(chunk_dir, exist_ok=True)

    fixed_start_str = "2024-05-11 23:26:29" 
    start_time = pd.to_datetime(fixed_start_str)
    end_time = df['time'].max()
    
    current_time = start_time
    chunk_idx = 1
    
    while current_time < end_time:
        next_time = current_time + pd.Timedelta(minutes=chunk_minutes)
        
        # 截取当前视窗的数据
        mask = (df['time'] >= current_time) & (df['time'] < next_time)
        chunk_df = df[mask]
        
        if not chunk_df.empty:
            plt.figure(figsize=(15, 5))
            plt.plot(chunk_df['time'], chunk_df['true_value'], color='black', label='True Wind Speed', linewidth=1.5)
            plt.plot(chunk_df['time'], chunk_df['predicted_value'], color='red', linestyle='--', label='Predicted Wind Speed', linewidth=1.5)
            
            plt.title(f'Wind Speed Prediction ({current_time.strftime("%H:%M:%S")} to {next_time.strftime("%H:%M:%S")})', fontsize=14)
            plt.ylabel('Wind Speed (m/s)')
            plt.grid(True, linestyle=':', alpha=0.6)
            plt.legend(loc='upper right')
            
            # 格式化 X 轴时间
            plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%H:%M:%S'))
            plt.xticks(rotation=0)
            
            # 计算这段时间内的 RMSE 并在图上标出
            rmse = np.sqrt(np.mean((chunk_df['true_value'] - chunk_df['predicted_value'])**2))
            plt.text(0.01, 0.95, f'Segment RMSE: {rmse:.2f}', transform=plt.gca().transAxes, 
                     fontsize=12, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
            
            filename = f"chunk_{chunk_idx:03d}_{current_time.strftime('%H%M')}_to_{next_time.strftime('%H%M')}.png"
            plt.savefig(os.path.join(chunk_dir, filename), dpi=150, bbox_inches='tight')
            plt.close()
            
        current_time = next_time
        chunk_idx += 1
        
    print(f"✅ 静态切片图已批量生成并存入: {chunk_dir}")

if __name__ == "__main__":
    # 替换为 14s 模型的 summary.csv 路径
    summary_csv = "/home/bingxing2/home/scx9kwi/posty/model_output/14s/transformer_encoder_trans_enc change data/predict/DATA-16-20240511-0514-add-feature/summary_transformer_encoder.csv"
    
    # 输出路径建议加一个标识，防止和原来的 5s 模型混淆
    output_base_dir = "/home/bingxing2/home/scx9kwi/2026/PLC/output/plc_14s_to_5s/mlp-dilate-loss/predict/analyze"
    os.makedirs(output_base_dir, exist_ok=True)
    
    # 1. 加载并拼接连续数据 (此时默认过滤保留前 5s)
    df_continuous = load_and_stitch_data(summary_csv, max_lead_time_seconds=5)
    
    # 2. 生成交互式网页
    generate_interactive_plotly(df_continuous, output_base_dir)
    
    # 3. 生成分段静态快照
    generate_chunked_static_plots(df_continuous, output_base_dir, chunk_minutes=15)