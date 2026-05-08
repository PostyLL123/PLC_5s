import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import random
from dataclasses import dataclass

# Try importing Mamba, provide a clear error if missing
try:
    import sklearn
    from mamba_ssm import Mamba
except ImportError:
    print("错误: 未找到 mamba_ssm 库。请先安装: pip install mamba-ssm")
    print("注意: 该库仅支持 Linux + NVIDIA GPU 环境")
    exit()

# --- 1. Positional Encoding (保留) ---
# 虽然 Mamba 对位置不敏感，但在混合架构中，保留 PE 有助于后续的 Attention 层理解位置关系
class PositionalEncoding(nn.Module):
    def __init__(self, sequence_length, d_model, **kwargs):
        super(PositionalEncoding, self).__init__(**kwargs)
        self.sequence_length = sequence_length
        self.d_model = d_model
        pos_encoding = self.create_positional_encoding(sequence_length, d_model)
        self.register_buffer('pos_encoding', pos_encoding)

    def create_positional_encoding(self, seq_len, d_model):
        pos_enc = torch.zeros(seq_len, d_model)
        position = torch.arange(0, seq_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pos_enc[:, 0::2] = torch.sin(position * div_term)
        pos_enc[:, 1::2] = torch.cos(position * div_term)
        return pos_enc.unsqueeze(0)

    def forward(self, x):
        return x + self.pos_encoding[:, :x.size(1), :]

# --- 2. Attention Modules (保留完全不动) ---
class EnhancedMultiHeadAttention(nn.Module):
    # ... (保持你原本的代码不变) ...
    def __init__(self, d_model, num_heads, dropout_rate=0.1):
        super(EnhancedMultiHeadAttention, self).__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.d_model = d_model
        self.num_heads = num_heads
        self.depth = d_model // num_heads
        self.wq = nn.Linear(d_model, d_model)
        self.wk = nn.Linear(d_model, d_model)
        self.wv = nn.Linear(d_model, d_model)
        self.dense = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout_rate)

    def split_heads(self, x, batch_size):
        x = x.view(batch_size, -1, self.num_heads, self.depth)
        return x.permute(0, 2, 1, 3)

    def scaled_dot_product_attention(self, q, k, v, mask):
        matmul_qk = torch.matmul(q, k.transpose(-2, -1))
        dk = torch.tensor(k.shape[-1], dtype=torch.float32)
        scaled_attention_logits = matmul_qk / torch.sqrt(dk)
        if mask is not None:
            scaled_attention_logits += (mask * -1e9)
        attention_weights = F.softmax(scaled_attention_logits, dim=-1)
        output = torch.matmul(attention_weights, v)
        return output, attention_weights
    
    def forward(self, v, k, q, mask=None):
        batch_size = q.size(0)
        q = self.wq(q)
        v = self.wv(v)
        k = self.wk(k)
        q = self.split_heads(q, batch_size)
        k = self.split_heads(k, batch_size)
        v = self.split_heads(v, batch_size)
        scaled_attention, attention_weights = self.scaled_dot_product_attention(q, k, v, mask)
        scaled_attention = scaled_attention.permute(0, 2, 1, 3).contiguous()
        concat_attention = scaled_attention.view(batch_size, -1, self.d_model)
        output = self.dense(concat_attention)
        output = self.dropout(output)
        return output, attention_weights

class BahdanauAttention(nn.Module):
    # ... (保持你原本的代码不变) ...
    def __init__(self, hidden_size, dropout_rate=0.1):
        super(BahdanauAttention, self).__init__()
        self.W1 = nn.Linear(hidden_size, hidden_size)
        self.W2 = nn.Linear(hidden_size, hidden_size)
        self.V = nn.Linear(hidden_size, 1)
        self.dropout = nn.Dropout(dropout_rate)

    def forward(self, query, values):
        query_with_time_axis = query.unsqueeze(1) 
        score = self.V(torch.tanh(self.W1(values) + self.W2(query_with_time_axis)))
        attention_weights = F.softmax(score, dim=1)
        attention_weights = self.dropout(attention_weights)
        context_vector = attention_weights * values
        context_vector = torch.sum(context_vector, dim=1)
        return context_vector, attention_weights

# --- 3. NEW: Mamba Encoder ---
# 【关键修改】这里用 Mamba 替换了原来的 LSTM Encoder
class MambaEncoder(nn.Module):
    def __init__(self, n_features, n_hiddensize, num_layers, 
                 use_positional_encoding, input_len, 
                 d_state=16, d_conv=4, expand=2): # Mamba 特有参数
        super(MambaEncoder, self).__init__()
        
        self.use_positional_encoding = use_positional_encoding
        self.input_projection = nn.Linear(n_features, n_hiddensize)
        
        if self.use_positional_encoding:
            self.pos_encoding = PositionalEncoding(input_len, n_hiddensize)

        # Mamba Backbone
        self.layers = nn.ModuleList([])
        for _ in range(num_layers):
            self.layers.append(
                Mamba(
                    d_model=n_hiddensize, # Model dimension (D)
                    d_state=d_state,      # SSM state expansion (N)
                    d_conv=d_conv,        # Local convolution width
                    expand=expand,        # Block expansion factor (E)
                )
            )
        
        self.norm = nn.LayerNorm(n_hiddensize) # Mamba 通常输出需要归一化

    def forward(self, x):
        # x: [Batch, Seq_Len, Features]
        
        # 1. Projection
        x = self.input_projection(x) # -> [B, L, D]

        # 2. Positional Encoding (Optional but recommended for hybrid)
        if self.use_positional_encoding:
            x = self.pos_encoding(x)

        # 3. Mamba Forward (Residual connections usually handled inside Mamba block or manually)
        # Mamba block forward is x = block(x)
        for layer in self.layers:
            # Mamba 官方库内部实现了残差连接，但通常我们外部再加一层稳健一点，或者直接串联
            # 这里采用直接串联，因为 mamba_ssm 内部通常已经优化好了
             x = layer(x) + x # 显式残差连接

        x = self.norm(x)
        
        # Mamba 只返回所有时间步的 output: [B, L, D]
        # 它不返回 LSTM 那样的 (h, c) tuple
        return x

# --- 4. The Main Seq2Seq Model ---
class Model(nn.Module):
    def __init__(self, cfg, **kwargs):
        super(Model, self).__init__(**kwargs)

        if cfg.n_hiddensize % cfg.num_attention_heads != 0:
            raise ValueError('n_hiddensize must be divisible by num_attention_heads')

        self.output_len = cfg.output_len
        self.n_labels = cfg.n_labels
        self.n_hiddensize = cfg.n_hiddensize
        self.num_decoder_layers = cfg.num_decoder_layers
        self.input_len = cfg.input_len
        
        # --- Encoder 替换为 Mamba ---
        self.encoder = MambaEncoder(
            n_features=cfg.n_features, 
            n_hiddensize=cfg.n_hiddensize, 
            num_layers=cfg.num_encoder_layers,
            use_positional_encoding=cfg.use_positional_encoding,
            input_len=cfg.input_len,
            # Mamba configs (可以放到 cfg 里，这里先硬编码默认值)
            d_state=16, d_conv=4, expand=2
        )
        
        # --- Bridge Layers (关键新增) ---
        # 用于将 Mamba 的最后一个输出投影为 Decoder LSTM 的初始 h 和 c
        self.bridge_h = nn.Linear(cfg.n_hiddensize, cfg.n_hiddensize)
        self.bridge_c = nn.Linear(cfg.n_hiddensize, cfg.n_hiddensize)

        # --- Decoder Components (保持不变) ---
        self.decoder_cell = self._build_decoder_step_cell(
            cfg.n_labels, cfg.n_hiddensize, cfg.num_attention_heads, cfg.num_decoder_layers,
            cfg.attention_dropout, cfg.lstm_dropout, cfg.use_layer_norm, cfg.use_residual
        )
        
        # 保留 cal_trend
        self.cal_trend = self.cal_trend
        print(f'Mamba-Hybrid S2S model initialized.')

    # (保持 cal_trend 不变)
    def cal_trend(self, x):
        # ... (此处省略，代码完全复用你原来的) ...
        device = x.device
        dtype = x.dtype
        batch_size = x.shape[0]
        n_trend_steps = min(8, self.input_len)
        y_vals = x[:, -n_trend_steps:, 0].to(dtype) 
        last_value = x[:, -1, 0]
        if n_trend_steps > 1:
            x_vals = torch.arange(n_trend_steps, device=device, dtype=dtype)
            x_mean = x_vals.mean()
            y_mean = y_vals.mean(dim=1, keepdim=True)
            x_dev = x_vals - x_mean
            y_dev = y_vals - y_mean
            numerator = torch.sum(x_dev * y_dev, dim=1)
            denominator = torch.sum(x_dev ** 2)
            slope = numerator / (denominator + 1e-9)
        else:
            slope = torch.zeros(batch_size, device=device, dtype=dtype)
        future_steps = torch.arange(1, self.output_len + 1, device=device, dtype=dtype).unsqueeze(0)
        slope = slope.unsqueeze(1)
        last_value = last_value.unsqueeze(1)
        predicted_values = last_value + slope * future_steps
        decoder_input = torch.zeros(batch_size, self.output_len, self.n_labels, device=device, dtype=dtype)
        decoder_input[:, :, 0] = predicted_values
        return decoder_input

    # (保持 _build_decoder_step_cell 不变)
    def _build_decoder_step_cell(self, n_labels, n_hiddensize, num_attention_heads, num_decoder_layers,
                                 attention_dropout, lstm_dropout, use_layer_norm, use_residual):
        layers = {}
        layers['lstm_layers'] = nn.ModuleList([
            nn.LSTMCell(
                input_size=n_labels if i == 0 else n_hiddensize,
                hidden_size=n_hiddensize
            ) for i in range(num_decoder_layers)
        ])
        layers['attention'] = BahdanauAttention(n_hiddensize, attention_dropout)
        if num_attention_heads > 1:
            layers['multi_head_attention'] = EnhancedMultiHeadAttention(n_hiddensize, num_attention_heads, attention_dropout)
        layers['dropout_layers'] = nn.ModuleList([nn.Dropout(lstm_dropout) for _ in range(num_decoder_layers)])
        if use_layer_norm:
            layers['norm_layers'] = nn.ModuleList([nn.LayerNorm(n_hiddensize) for _ in range(num_decoder_layers)])
        layers['output_layer'] = nn.Linear(n_hiddensize*2, n_labels)
        layers['config'] = nn.Module()
        layers['config'].use_layer_norm = use_layer_norm
        layers['config'].use_residual = use_residual
        layers['config'].num_attention_heads = num_attention_heads
        return nn.ModuleDict(layers)
    
    # --- 核心修改：Forward 逻辑 ---
    def forward(self, encoder_input, decoder_input, teacher_forcing_ratio=0):
        # 1. Mamba Encoder 前向传播
        # encoder_output: [Batch, Seq_Len, d_model]
        encoder_output = self.encoder(encoder_input)
        batch_size = encoder_input.size(0)

        # 2. Bridge: 初始化 Decoder 状态
        # 取 Mamba 最后一个时间步的特征
        final_feature = encoder_output[:, -1, :] # [Batch, d_model]
        
        # 投影生成 Decoder LSTM 的初始 h 和 c
        # shape: [Batch, d_model]
        init_h = torch.tanh(self.bridge_h(final_feature))
        init_c = torch.tanh(self.bridge_c(final_feature))
        
        # 复制到每一层 Decoder Layer
        decoder_states = [(init_h, init_c)] * self.num_decoder_layers

        # 3. 开始 Decoder 循环 (逻辑几乎不变)
        outputs = []
        current_input = encoder_input[:, -1, :self.n_labels]

        for t in range(self.output_len):
            lstm_input = current_input

            for i, (lstm_cell, dropout) in enumerate(zip(self.decoder_cell['lstm_layers'], self.decoder_cell['dropout_layers'])):
                residual = lstm_input
                h, c = lstm_cell(lstm_input, decoder_states[i])
                decoder_states[i] = (h, c)

                if self.decoder_cell.config.use_residual and i > 0:
                    h = h + residual
                if self.decoder_cell.config.use_layer_norm:
                    h = self.decoder_cell['norm_layers'][i](h)
                
                lstm_input = dropout(h)

            query = lstm_input
            
            # Attention Mechanism: Decoder Query 对 Mamba Encoder Outputs 做注意力
            # 这允许 Decoder "回顾" Mamba 提取的整个历史特征
            context_vector, _ = self.decoder_cell['attention'](query, encoder_output)
            
            if self.decoder_cell.config.num_attention_heads > 1:
                q = query.unsqueeze(1)
                mha_context, _ = self.decoder_cell['multi_head_attention'](encoder_output, encoder_output, q)
                context_vector = (mha_context.squeeze(1) + context_vector) / 2
            
            combined = torch.cat((query, context_vector), dim=1)
            output = self.decoder_cell['output_layer'](combined)

            if i == 0:
                output = (output + current_input)/2
            
            outputs.append(output.unsqueeze(1))

            use_teacher_forcing = random.random() < teacher_forcing_ratio
            if use_teacher_forcing:
                if t + 1 < self.output_len:
                    current_input = decoder_input[:, t, :]
            else:
                current_input = output.detach()

        return torch.cat(outputs, dim=1)
    
    @torch.no_grad()
    def predict_autoregressive(self, x, initial_input_method='last_encoder'):
        self.eval() 
        
        # 1. Mamba Encoder
        encoder_output = self.encoder(x)
        
        # 2. Bridge
        final_feature = encoder_output[:, -1, :]
        init_h = torch.tanh(self.bridge_h(final_feature))
        init_c = torch.tanh(self.bridge_c(final_feature))
        decoder_states = [(init_h, init_c)] * self.num_decoder_layers

        batch_size = x.shape[0]

        # Init Input
        if initial_input_method == 'zeros':
            current_step_input = torch.zeros((batch_size, self.n_labels), device=x.device)
        elif initial_input_method == 'last_encoder':
            current_step_input = x[:, -1, :self.n_labels]
        elif initial_input_method == 'trend':
            trend_input = self.cal_trend(x)
            current_step_input = trend_input[:, 0, :]
        else: 
            raise NotImplementedError

        predictions = []

        for t in range(self.output_len):
            lstm_input = current_step_input

            for i, (lstm_cell, dropout) in enumerate(zip(self.decoder_cell['lstm_layers'], self.decoder_cell['dropout_layers'])):
                residual = lstm_input
                h, c = lstm_cell(lstm_input, decoder_states[i])
                decoder_states[i] = (h, c)

                if self.decoder_cell.config.use_residual and i > 0:
                    h = h + residual
                if self.decoder_cell.config.use_layer_norm:
                    h = self.decoder_cell['norm_layers'][i](h)
                
                lstm_input = dropout(h)

            query = lstm_input
            
            # Attention on Mamba Outputs
            context_vector, _ = self.decoder_cell['attention'](query, encoder_output)
            
            if self.decoder_cell.config.num_attention_heads > 1:
                q = query.unsqueeze(1)
                mha_context, _ = self.decoder_cell['multi_head_attention'](encoder_output, encoder_output, q)
                context_vector = (mha_context.squeeze(1) + context_vector) / 2
            
            combined = torch.cat((query, context_vector), dim=1)
            output = self.decoder_cell['output_layer'](combined)
            
            predictions.append(output.unsqueeze(1))
            current_step_input = output 

        return torch.cat(predictions, dim=1)

# --- 5. Test Block ---
if __name__ == '__main__':
    print("测试 Mamba-Hybrid Seq2Seq 模型...")
    
    @dataclass
    class Config:
        n_features: int = 9
        n_labels: int = 1
        input_len: int = 144
        output_len: int = 14
        batch_size: int = 32
        n_hiddensize = 128
        num_attention_heads = 4
        num_decoder_layers = 4
        num_encoder_layers = 4 # Mamba 层数
        lstm_dropout = 0.2
        attention_dropout = 0.2
        use_layer_norm = True
        use_residual = True
        use_positional_encoding = True
        device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cfg = Config()
    
    if cfg.device.type == 'cpu':
        print("警告: 检测到 CPU 环境。Mamba 需要 GPU 才能运行。代码将报错。")

    try:
        model = Model(cfg).to(cfg.device)

        # 打印参数量
        total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"模型总参数量: {total_params:,}")
        
        test_encoder_input = torch.rand(cfg.batch_size, cfg.input_len, cfg.n_features).to(cfg.device)
        test_decoder_target = torch.rand(cfg.batch_size, cfg.output_len, cfg.n_labels).to(cfg.device)
        
        # Test Forward
        model.train()
        output_train = model(test_encoder_input, test_decoder_target)
        print(f"训练模式输出形状: {output_train.shape}")
        
        # Test Autoregressive
        model.eval()
        predictions = model.predict_autoregressive(test_encoder_input, initial_input_method='trend')
        print(f"预测输出形状 (trend): {predictions.shape}")
        
    except Exception as e:
        print(f"\n错误信息: {e}")
        import traceback
        traceback.print_exc()