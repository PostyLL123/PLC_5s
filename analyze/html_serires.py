import pandas as pd
import json
import os
import numpy as np
import argparse
import importlib
import sys

# --- 路径与环境配置 ---
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(project_root)

# 💡 时间过滤配置 (如果不限制，设为 None)
# 建议每次导出一个特定工况段或一两天的全量数据，防止 HTML 文件过大导致浏览器崩溃
START_TIME = '2024-05-11 00:00:00'
END_TIME = '2024-05-14 23:59:59'

def parse_args():
    parser = argparse.ArgumentParser(description='Generate Interactive HTML Report for 14s Predictions')
    parser.add_argument('--configs', type=str, default='mlp', help='configs of model')
    parser.add_argument('--project', type=str, default='14s', help='project name')
    args = parser.parse_args()
    
    module_name = f'main.configs.test.{args.project}.{args.configs}'
    try:
        xconfig = importlib.import_module(module_name)
    except ImportError:
        print(f"!! 错误: 无法加载配置文件: {module_name} !!")
        sys.exit(1)
        
    # 我们直接去 predict 文件夹里找刚刚生成的 pkl 文件
    model_name = xconfig.model_cfg.model_name
    predict_dir = os.path.join(xconfig.work_dir, 'predict')
    
    args.TRUE_PKL = os.path.join(predict_dir, f'y_true_df_{model_name}.pkl')
    args.PRED_PKL = os.path.join(predict_dir, f'y_pred_df_{model_name}.pkl')
    args.OUTPUT_HTML = os.path.join(predict_dir, f'interactive_report_{model_name}.html')
    args.output_len = xconfig.model_cfg.output_len # 默认 14
    
    return args

def create_interactive_html_report(args, start_time=None, end_time=None):
    print(f"📥 正在加载预测数据...\nTrue: {args.TRUE_PKL}\nPred: {args.PRED_PKL}")

    try:
        true_df = pd.read_pickle(args.TRUE_PKL)
        pred_df = pd.read_pickle(args.PRED_PKL)
        
        # 将真实值和预测值合并到一个 DataFrame 中
        data = pd.merge(true_df, pred_df, left_index=True, right_index=True)
        data = data.replace({np.nan: None})
    except Exception as e:
        print(f"❌ 读取数据失败: {e}")
        return

    # 转换索引并过滤时间
    data.index = pd.to_datetime(data.index)
    original_len = len(data)
    
    if start_time:
        data = data[data.index >= pd.to_datetime(start_time)]
    if end_time:
        data = data[data.index <= pd.to_datetime(end_time)]
        
    filtered_len = len(data)
    print(f"✂️ 时间过滤完成: {original_len} 行 -> {filtered_len} 行")
    if filtered_len == 0:
        print("⚠️ 过滤后无数据，请检查 START_TIME 和 END_TIME。")
        return

    # 构建指标描述符
    metric_descriptors = [{"id": "wind_speed", "label": "瞬时风速预测 (m/s)", "y_label": "Wind Speed (m/s)"}]
    
    # 动态生成 1 到 output_len (14) 的步长列表
    steps = list(range(1, args.output_len + 1)) 
    parsed_data = []
    
    print("⏳ 正在解析数据行为 JSON 格式...")
    for i, (index, row) in enumerate(data.iterrows()):
        try:
            ts_str = index.strftime('%Y-%m-%d %H:%M:%S')
            
            # 提取未来 14 秒的值
            true_cols = [f'true_t{t}' for t in steps]
            pred_cols = [f'pred_t{t}' for t in steps]
            
            metrics_dict = {
                "wind_speed": {
                    "true": row[true_cols].values.tolist(),
                    "pred": row[pred_cols].values.tolist()
                }
            }

            parsed_data.append({
                "originalIndex": i,
                "timestamp": ts_str,
                "day": index.strftime('%Y-%m-%d'),
                "hour": index.strftime('%H'),
                "minute": index.strftime('%M'),
                "second": index.strftime('%S'),
                "metrics": metrics_dict
            })
        except Exception as e:
            continue

    print("📦 正在序列化 JSON 并生成 HTML...")
    json_data = json.dumps(parsed_data)
    json_metrics = json.dumps(metric_descriptors, ensure_ascii=False)

    # ==============================================================================
    # HTML 前端模板 (纯净版，专为时序预测优化)
    # ==============================================================================
    html_template = f"""
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>全风况 14s 预测交互报告</title>
    <script src="https://cdn.tailwindcss.com"></script>
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <style>
        body {{ font-family: 'Inter', sans-serif; background-color: #f3f4f6; }}
        .select-filter {{
            min-width: 80px; padding: 0.5rem; border-radius: 0.375rem;
            border: 1px solid #D1D5DB; background-color: white;
            box-shadow: 0 1px 2px 0 rgba(0,0,0,0.05); margin: 0 0.5rem 0.5rem 0;
        }}
        .nav-btn {{
            padding: 0.5rem 1.2rem; border-radius: 0.375rem; font-weight: 600;
            color: white; background-color: #3B82F6; cursor: pointer;
            transition: background-color 0.2s; margin: 0 0.25rem 0.5rem 0;
        }}
        .nav-btn:hover {{ background-color: #2563EB; }}
        .nav-btn:disabled {{ background-color: #9CA3AF; cursor: not-allowed; }}
    </style>
</head>
<body class="p-4 sm:p-8">
    <div class="max-w-6xl mx-auto bg-white shadow-xl rounded-xl p-6 border border-gray-100">
        <h1 class="text-3xl font-bold text-gray-800 mb-2 text-center">全风况 14s 预测逐秒回放系统</h1>
        <p class="text-center text-gray-500 mb-6">可随意拖动时间轴，观察模型在平稳与突变工况下的跟随能力</p>
        
        <div id="chart-controls" class="mb-6 flex flex-wrap items-center justify-center bg-gray-50 p-4 rounded-lg">
            <select id="metric-select" class="select-filter hidden"></select> <label class="font-medium text-gray-700 mr-2 mb-2">时间轴定位:</label>
            <select id="day-select" class="select-filter"></select>
            <select id="hour-select" class="select-filter"></select>
            <select id="minute-select" class="select-filter"></select>
            <select id="timestamp-select" class="select-filter"></select>
            
            <div class="ml-4 border-l border-gray-300 pl-4">
                <button id="prev-btn" class="nav-btn"> &lt; 倒退一秒</button>
                <button id="next-btn" class="nav-btn">前进一秒 &gt; </button>
            </div>
        </div>
        
        <div class="w-full h-[500px]">
            <canvas id="windSpeedChart"></canvas>
        </div>
    </div>

    <script>
        const parsedData = {json_data};
        const allMetrics = {json_metrics};
        const outputLen = {args.output_len};
        
        let chart;
        const labels = Array.from({{ length: outputLen }}, (_, i) => `未来第 ${{i + 1}} 秒`);
        
        const metricSelect = document.getElementById('metric-select');
        const daySelect = document.getElementById('day-select');
        const hourSelect = document.getElementById('hour-select');
        const minuteSelect = document.getElementById('minute-select');
        const timestampSelect = document.getElementById('timestamp-select');
        const prevBtn = document.getElementById('prev-btn');
        const nextBtn = document.getElementById('next-btn');

        function getUniqueValues(arr, key) {{ return [...new Set(arr.map(item => item[key]))].sort(); }}
        function populateSelect(selectEl, options, suffix = '') {{
            const currentVal = selectEl.value;
            selectEl.innerHTML = ''; 
            options.forEach(option => {{
                const optionEl = document.createElement('option');
                optionEl.value = option;
                optionEl.textContent = `${{option}}${{suffix}}`;
                selectEl.appendChild(optionEl);
            }});
            if (options.includes(currentVal)) selectEl.value = currentVal;
        }}

        function updateButtonState(currentIndex) {{
            prevBtn.disabled = (currentIndex <= 0);
            nextBtn.disabled = (currentIndex >= parsedData.length - 1);
        }}

        function drawChart(dataIndex) {{
            if (dataIndex == null || !parsedData[dataIndex]) return;
            
            const data = parsedData[dataIndex];
            const metricData = data.metrics['wind_speed'];
            
            const ctx = document.getElementById('windSpeedChart').getContext('2d');
            if (chart) chart.destroy();

            chart = new Chart(ctx, {{
                type: 'line',
                data: {{
                    labels: labels,
                    datasets: [
                        {{
                            label: '真实风速 (Ground Truth)',
                            data: metricData.true,
                            borderColor: '#111827', // 纯黑色
                            backgroundColor: 'rgba(17, 24, 39, 0.1)',
                            borderWidth: 3,
                            pointRadius: 4,
                            pointBackgroundColor: '#111827',
                            tension: 0.1,
                            spanGaps: true
                        }},
                        {{
                            label: '模型预测 (Prediction)',
                            data: metricData.pred,
                            borderColor: '#EF4444', // 红色
                            borderDash: [5, 5], // 虚线
                            borderWidth: 3,
                            pointRadius: 4,
                            pointBackgroundColor: 'white',
                            pointBorderColor: '#EF4444',
                            pointBorderWidth: 2,
                            tension: 0.1,
                            spanGaps: true
                        }}
                    ]
                }},
                options: {{
                    responsive: true,
                    maintainAspectRatio: false,
                    interaction: {{ mode: 'index', intersect: false }},
                    plugins: {{
                        legend: {{ position: 'top', labels: {{ font: {{ size: 14, weight: 'bold' }} }} }},
                        title: {{
                            display: true,
                            text: `基准时间 (起步点): ${{data.timestamp}}`,
                            font: {{ size: 18, family: 'Inter' }},
                            padding: {{ top: 10, bottom: 20 }}
                        }},
                        tooltip: {{
                            backgroundColor: 'rgba(0,0,0,0.8)',
                            titleFont: {{ size: 14 }},
                            bodyFont: {{ size: 14 }},
                            padding: 12
                        }}
                    }},
                    scales: {{
                        x: {{ grid: {{ display: false }} }},
                        y: {{ 
                            title: {{ display: true, text: 'Wind Speed (m/s)', font: {{ size: 14 }} }},
                            grid: {{ borderDash: [2, 4], color: '#E5E7EB' }}
                        }}
                    }}
                }}
            }});
            updateButtonState(dataIndex);
        }}

        function updateSelectorsAndChart(newIndex) {{
            if (newIndex < 0 || newIndex >= parsedData.length) return; 
            const data = parsedData[newIndex];
            daySelect.value = data.day;
            updateHourOptions(); hourSelect.value = data.hour;
            updateMinuteOptions(); minuteSelect.value = data.minute;
            updateTimestampOptions(false); timestampSelect.value = newIndex; 
            drawChart(newIndex);
        }}
        
        function updateHourOptions() {{
            const daysData = parsedData.filter(d => d.day === daySelect.value);
            populateSelect(hourSelect, getUniqueValues(daysData, 'hour'), '时');
            updateMinuteOptions(); 
        }}

        function updateMinuteOptions() {{
            const hoursData = parsedData.filter(d => d.day === daySelect.value && d.hour === hourSelect.value);
            populateSelect(minuteSelect, getUniqueValues(hoursData, 'minute'), '分');
            updateTimestampOptions(true); 
        }}

        function updateTimestampOptions(drawOnComplete = true) {{
            const minsData = parsedData.filter(d => 
                d.day === daySelect.value && d.hour === hourSelect.value && d.minute === minuteSelect.value
            );
            
            const currentVal = timestampSelect.value;
            timestampSelect.innerHTML = '';
            minsData.forEach(data => {{
                const optionEl = document.createElement('option');
                optionEl.value = data.originalIndex;
                optionEl.textContent = `${{data.second}}秒`;
                timestampSelect.appendChild(optionEl);
            }});

            if (minsData.some(d => d.originalIndex == currentVal)) timestampSelect.value = currentVal;
            
            if (timestampSelect.options.length > 0) {{
                if (!timestampSelect.value) timestampSelect.selectedIndex = 0;
                if (drawOnComplete) drawChart(parseInt(timestampSelect.value));
            }} else {{
                if(chart) chart.destroy();
                updateButtonState(-1);
            }}
        }}

        window.onload = function() {{
            if (parsedData && parsedData.length > 0) {{
                daySelect.addEventListener('change', updateHourOptions);
                hourSelect.addEventListener('change', updateMinuteOptions);
                minuteSelect.addEventListener('change', () => updateTimestampOptions(true));
                timestampSelect.addEventListener('change', (e) => drawChart(parseInt(e.target.value)));

                prevBtn.addEventListener('click', () => updateSelectorsAndChart(parseInt(timestampSelect.value) - 1));
                nextBtn.addEventListener('click', () => updateSelectorsAndChart(parseInt(timestampSelect.value) + 1));

                populateSelect(daySelect, getUniqueValues(parsedData, 'day'), '');
                updateHourOptions();
            }} else {{
                document.getElementById('chart-controls').innerHTML = "<p class='text-red-500 font-bold'>未能加载数据，请检查 Python 过滤区间。</p>";
            }}
        }};
    </script>
</body>
</html>
"""

    try:
        with open(args.OUTPUT_HTML, 'w', encoding='utf-8') as f:
            f.write(html_template)
        print("\n🎉 === 报告生成成功 === 🎉")
        print(f"📁 保存路径: {os.path.abspath(args.OUTPUT_HTML)}")
        print("💡 请直接下载该文件，并在本地使用 Chrome 或 Edge 浏览器打开。")
    except Exception as e:
        print(f"❌ 写入 HTML 失败: {e}")

if __name__ == "__main__":
    args = parse_args()
    create_interactive_html_report(args, START_TIME, END_TIME)