import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
import math
import random

# ==========================================
# 1. Config (补全了缺失的参数)
# ==========================================
class Config:
    n_features: int = 9
    n_labels: int = 1
    input_len: int = 144
    output_len: int = 14
    batch_size: int = 32
    
    # Transformer & Model Params
    d_model: int = 128
    d_ff: int = 512       # 之前漏了
    n_hiddensize = 128
    num_heads = 4
    num_decoder_layers = 2 # 建议先从2层开始试
    num_encoder_layers = 2
    
    # Dropouts
    lstm_dropout = 0.2
    trans_drop = 0.1
    ff_dropout = 0.1
    
    teacher_forcing_ratio = 0.5 # 之前漏了
    device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==========================================
# 2. Components
# ==========================================
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(pos * div_term)
        pe[:, 1::2] = torch.cos(pos * div_term)
        
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x: [Batch, Seq_Len, d_model]
        # 切片截取对应长度
        return x + self.pe[:, :x.size(1)]

class FeedForward(nn.Module):
    def __init__(self, d_model, d_ff, dropout=0.1):
        super(FeedForward, self).__init__()
        self.ff1 = nn.Linear(d_model, d_ff)
        self.ff2 = nn.Linear(d_ff, d_model)
        self.activate = nn.ReLU()
        self.dropout = nn.Dropout(dropout) # 【修正】nn.Dropout

    def forward(self, x):
        x = self.ff1(x)
        x = self.activate(x)
        x = self.dropout(x)
        x = self.ff2(x)
        return x

class MultiheadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super(MultiheadAttention, self).__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_head = d_model // num_heads

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.fc_out = nn.Linear(d_model, d_model)

    def forward(self, x, context=None):
        batch_size = x.size(0)
        
        # Q 来自 x
        q = self.W_q(x).view(batch_size, -1, self.num_heads, self.d_head).permute(0, 2, 1, 3)
        
        # K, V 判断来源
        if context is None:
            source_for_kv = x
        else:
            source_for_kv = context
            
        k = self.W_k(source_for_kv).view(batch_size, -1, self.num_heads, self.d_head).permute(0, 2, 1, 3)
        v = self.W_v(source_for_kv).view(batch_size, -1, self.num_heads, self.d_head).permute(0, 2, 1, 3)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)
        attn_weights = F.softmax(scores, dim=-1)
        
        attn = torch.matmul(attn_weights, v).permute(0, 2, 1, 3).contiguous().view(batch_size, -1, self.d_model)
        return self.fc_out(attn)

class TransformerEncoderLayer(nn.Module):
    def __init__(self, d_model, d_ff, num_heads, layer_dropout, ff_dropout):
        super(TransformerEncoderLayer, self).__init__()
        self.MultiheadAttention = MultiheadAttention(d_model, num_heads)
        self.FF = FeedForward(d_model, d_ff, ff_dropout)
        
        # 【修正】nn.LayerNorm (大写)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model) # 【修正】这里必须是 d_model，不是 d_ff
        
        # 【修正】nn.Dropout (大写)
        self.dropout1 = nn.Dropout(layer_dropout)
        self.dropout2 = nn.Dropout(ff_dropout)

    def forward(self, x):
        # Attention part
        res = x
        x = self.MultiheadAttention(x)
        x = self.dropout1(x)
        x = self.norm1(x + res)
        
        # Feed Forward part
        res = x
        x = self.FF(x)
        x = self.dropout2(x)
        x = self.norm2(x + res)
        return x 

class TransformerEncoder(nn.Module):
    def __init__(self, num_layers, d_model, num_heads, d_ff, layer_dropout=0.1, ff_dropout=0.1):
        super(TransformerEncoder, self).__init__()
        self.pe = PositionalEncoding(d_model)
        self.layers = nn.ModuleList([
            TransformerEncoderLayer(d_model, d_ff, num_heads, layer_dropout, ff_dropout) 
            for _ in range(num_layers)
        ])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        x = self.pe(x)
        for layer in self.layers:
            x = layer(x)
        x = self.norm(x)
        return x        

# ==========================================
# 3. Decoder
# ==========================================
class LSTMDecoder(nn.Module):
    def __init__(self, n_labels, d_model, num_heads, num_layers, lstm_dropout):
        super(LSTMDecoder, self).__init__()
        self.num_layers = num_layers # 【修正】必须保存 num_layers 供 Model 调用
        
        self.input_proj = nn.Linear(n_labels, d_model)
        self.lstm_layers = nn.ModuleList([nn.LSTMCell(d_model, d_model) for _ in range(num_layers)])
        self.cross_attn = MultiheadAttention(d_model, num_heads)
        self.norm = nn.LayerNorm(d_model)
        self.output_proj = nn.Linear(d_model*2, n_labels)
        self.dropout = nn.Dropout(lstm_dropout)

    # 【建议】改名为 forward_step 以免混淆，不过叫 forward 也可以
    def forward(self, input_step, states, encoder_output):
        x = self.input_proj(input_step)
        x = self.dropout(x)

        layer_input = x
        states_new = []
        
        # LSTM 循环
        for i, cell in enumerate(self.lstm_layers):
            state = states[i]
            h_new, c_new = cell(layer_input, state)
            states_new.append((h_new, c_new))
            layer_input = h_new

        last_h = layer_input
        
        # Cross Attention
        query = last_h.unsqueeze(1)
        context_vector = self.cross_attn(query, context=encoder_output)
        context_vector = self.norm(context_vector).squeeze(1) # 加个 norm 更稳
        
        combined = torch.cat((last_h, context_vector), dim=1)
        prediction = self.output_proj(combined)

        return prediction, states_new

# ==========================================
# 4. Main Model
# ==========================================
class Model(nn.Module):
    def __init__(self, cfg):
        super(Model, self).__init__()
        # 直接从 cfg 读取属性，不假设 cfg 内部还有 model_cfg

        cfg = cfg.model_cfg
        self.output_len = cfg.output_len
        self.n_labels = cfg.n_labels
        
        # 【修正】从 config 读取
        self.teacher_forcing_ratio = cfg.teacher_forcing_ratio

        self.input_project = nn.Linear(cfg.n_features, cfg.d_model)
        # 1. Encoder
        self.encoder = TransformerEncoder(
            num_layers=cfg.num_encoder_layers,
            d_model=cfg.d_model,
            num_heads=cfg.num_heads,
            d_ff=cfg.d_ff,
            layer_dropout=cfg.trans_drop,
            ff_dropout=cfg.ff_dropout
        )
        
        # 2. Bridge 
        self.bridge_h = nn.Linear(cfg.d_model, cfg.d_model)
        self.bridge_c = nn.Linear(cfg.d_model, cfg.d_model)
        
        # 3. Decoder 
        self.decoder = LSTMDecoder(
            n_labels=cfg.n_labels,
            d_model=cfg.d_model,
            num_heads=cfg.num_heads,
            num_layers=cfg.num_decoder_layers,
            lstm_dropout=cfg.lstm_dropout
        )

    def forward(self, encoder_input, decoder_target=None): # 默认 target 为 None
        batch_size = encoder_input.size(0)
        device = encoder_input.device

        encoder_input = self.input_project(encoder_input)
        # A. Encoder
        encoder_output = self.encoder(encoder_input)
        
        # B. Bridge
        last_enc_output = encoder_output[:, -1, :] 
        
        # 加 tanh 更好，符合 LSTM state 分布
        h_init = torch.tanh(self.bridge_h(last_enc_output))
        c_init = torch.tanh(self.bridge_c(last_enc_output))

        decoder_states = [] # 【修正】拼写错误 fixed (sates -> states)
        for i in range(self.decoder.num_layers):
            decoder_states.append((h_init, c_init))

        # C. Decoder Loop
        # 【修正】outputs 已经是 tensor 了，不需要最后 cat
        outputs = torch.zeros(batch_size, self.output_len, self.n_labels).to(device)
        decoder_input = encoder_input[:, -1, -self.n_labels:]

        for t in range(self.output_len):
            prediction, decoder_states = self.decoder(
                decoder_input,
                decoder_states,
                encoder_output
            )
            
            outputs[:, t, :] = prediction

            # Teacher Forcing
            if decoder_target is not None and random.random() < self.teacher_forcing_ratio:
                decoder_input = decoder_target[:, t, :]
            else:
                decoder_input = prediction

        return outputs # 【修正】直接返回


if __name__ == "__main__":
    # 1. 初始化配置
    class Config:
        n_features: int = 9
        n_labels: int = 1
        input_len: int = 144
        output_len: int = 14
        batch_size: int = 32
        
        # Transformer & Model Params
        d_model: int = 128
        d_ff: int = 512       # 之前漏了
        n_hiddensize = 128
        num_heads = 4
        num_decoder_layers = 2 # 建议先从2层开始试
        num_encoder_layers = 2
        
        # Dropouts
        lstm_dropout = 0.2
        trans_drop = 0.1
        ff_dropout = 0.1
        
        teacher_forcing_ratio = 0.5 # 之前漏了
        device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = Config()
    
    # ---------------------------------------------------------
    # ⚠️ 临时修正：为了让代码能跑通
    # 你的 Model 目前缺少一个把 9维特征 变成 128维(d_model) 的层。
    # 所以这里我暂时把输入特征设为 128，模拟已经投影过的数据。
    # (真正的修复方法请看代码下方的"重要提示")
    
    # ---------------------------------------------------------

    print(f"正在初始化模型... (Device: {cfg.device})")
    
    # 2. 实例化模型
    model = Model(cfg).to(cfg.device)
    
    # 打印参数量 (可选)
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"模型总参数量: {num_params:,}")

    # 3. 构造虚拟数据 (Dummy Data)
    # 输入: [Batch=32, Seq_Len=144, Features=128]
    dummy_input = torch.randn(
        cfg.batch_size, 
        cfg.input_len, 
        cfg.n_features
    ).to(cfg.device)
    
    # 目标: [Batch=32, Output_Len=14, Labels=1] (用于 Teacher Forcing)
    dummy_target = torch.randn(
        cfg.batch_size, 
        cfg.output_len, 
        cfg.n_labels
    ).to(cfg.device)

    print("\n------------------------------------------------")
    print("开始测试前向传播 (Forward Pass)...")
    print(f"输入形状: {dummy_input.shape}")
    print(f"目标形状: {dummy_target.shape}")

    # 4. 测试场景 A: 训练模式 (提供 target，启用 Teacher Forcing)
    print("\n[Mode 1] 训练模式 (With Target):")
    try:
        output_train = model(dummy_input, decoder_target=dummy_target)
        print(f"✅ 输出形状: {output_train.shape}")
        
        # 验证输出形状是否符合 [32, 14, 1]
        expected_shape = (cfg.batch_size, cfg.output_len, cfg.n_labels)
        assert output_train.shape == expected_shape, f"形状不匹配! 期望 {expected_shape}, 实际 {output_train.shape}"
        
    except Exception as e:
        print(f"❌ 训练模式报错: {e}")
        import traceback
        traceback.print_exc()

    # 5. 测试场景 B: 预测模式 (无 target，纯自回归)
    print("\n[Mode 2] 推理模式 (No Target):")
    try:
        output_infer = model(dummy_input, decoder_target=None)
        print(f"✅ 输出形状: {output_infer.shape}")
        assert output_infer.shape == expected_shape
        
    except Exception as e:
        print(f"❌ 推理模式报错: {e}")

    print("\n------------------------------------------------")
    print("测试结束。如果不报错，说明模型结构逻辑已通。")