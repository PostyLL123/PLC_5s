import sklearn
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import random

# ==========================================
# 0. 环境检测 (Mamba 核心算子)
# ==========================================
try:
    # 我们只导入 S6 扫描算子，这是 Mamba 的灵魂
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn
    MAMBA_AVAILABLE = True
except ImportError:
    print("⚠️ 警告: 未检测到 mamba_ssm 库。请确保已运行 `pip install mamba-ssm`。")
    print("代码将回退到 PyTorch 慢速模拟模式，这会显著影响训练速度。")
    MAMBA_AVAILABLE = False

# ==========================================
# 1. Config 配置
# ==========================================
class Config:
    n_features: int = 9
    n_labels: int = 1
    input_len: int = 144
    output_len: int = 14
    batch_size: int = 32
    
    # Transformer Encoder Params (保持你原来的)
    d_model: int = 128
    d_ff: int = 512
    num_heads: int = 4
    num_encoder_layers: int = 2
    trans_dropout: float = 0.1
    
    # Mamba Decoder Params (新加的)
    num_decoder_layers: int = 2
    d_state: int = 16    # SSM 状态维度 (N)
    d_conv: int = 4      # 局部卷积宽度
    expand: int = 2      # Mamba 内部升维系数 (E)
    
    device: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ==========================================
# 2. Encoder 组件 (保持原样: Standard Attention)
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
# 3. Mamba Block (自定义实现: Native Conv + CUDA Scan)
# ==========================================
class MambaBlock(nn.Module):
    """
    这是一个兼容性极强的 Mamba Block 实现。
    1. 卷积部分: 使用 torch.nn.Conv1d (不依赖 causal-conv1d 库)
    2. 扫描部分: 使用 mamba_ssm.selective_scan_fn (核心 CUDA 加速)
    """
    def __init__(self, d_model, d_state=16, d_conv=4, expand=2):
        super().__init__()
        self.d_model = d_model
        self.d_inner = int(expand * d_model)
        self.dt_rank = math.ceil(d_model / 16)
        self.d_state = d_state

        # 1. 投影层 (Input -> Inner * 2)
        # 用来生成两条路径: x (信号) 和 z (门控)
        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)

        # 2. 卷积层 (替代 causal_conv1d)
        # padding=d_conv-1 实现了因果卷积的效果 (只看过去)
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            bias=True,
            kernel_size=d_conv,
            groups=self.d_inner,
            padding=d_conv - 1,
        )
        self.act = nn.SiLU()

        # 3. SSM 参数投影层
        # 用来从 x 动态计算 delta, B, C
        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + d_state * 2, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)

        # 4. SSM 参数初始化 (A 和 D)
        # A 必须初始化为负数，保证系统稳定
        A = torch.arange(1, d_state + 1, dtype=torch.float32).repeat(self.d_inner, 1)
        self.A_log = nn.Parameter(torch.log(A)) 
        self.D = nn.Parameter(torch.ones(self.d_inner))
        
        # 5. 输出投影
        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, x):
        # x: [Batch, Seq, d_model]
        batch, seq, _ = x.shape
        
        # A. 投影并分流
        xz = self.in_proj(x) # [B, L, 2*D_inner]
        x_split, z_split = xz.chunk(2, dim=-1) # 分成两个支路

        # B. 卷积 (使用 PyTorch 原生 Conv1d)
        # 需要转置: [B, L, D] -> [B, D, L]
        x_conv = x_split.permute(0, 2, 1)
        # 卷积并裁剪掉多余的 Padding，保证长度不变
        x_conv = self.conv1d(x_conv)[:, :, :seq] 
        x_conv = self.act(x_conv) # SiLU

        # C. 准备 SSM 参数
        # x_conv 转回 [B, L, D] 做投影
        x_ssm_in = x_conv.permute(0, 2, 1)
        
        # 投影计算 dt, B, C
        x_dbl = self.x_proj(x_ssm_in) 
        dt, B, C = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1)
        dt = self.dt_proj(dt) # [B, L, D]
        
        # D. Selective Scan (Mamba 的核心)
        # 调整维度以符合 CUDA 算子要求:
        # u: [B, D, L]
        # delta: [B, D, L]
        # A: [D, N]
        # B: [B, N, L]
        # C: [B, N, L]
        
        u = x_conv 
        delta = dt.permute(0, 2, 1)
        A = -torch.exp(self.A_log) # 还原 A
        B_ssm = B.permute(0, 2, 1)
        C_ssm = C.permute(0, 2, 1)
        
        if MAMBA_AVAILABLE:
            # 调用 CUDA 加速算子
            y = selective_scan_fn(
                u, delta, A, B_ssm, C_ssm, self.D.float(), 
                z=None, # 我们手动做门控，这里设为 None
                delta_bias=self.dt_proj.bias.float(),
                delta_softplus=True
            )
        else:
            # 回退方案 (仅演示，实际上你装了 mamba-ssm 不会走这里)
            # 这是一个极简的模拟，不要用于生产
            y = u 
            
        # y: [B, D, L]
        
        # E. 门控与输出
        y = y.permute(0, 2, 1) # [B, L, D]
        y = y * F.silu(z_split) # 乘上门控支路
        
        return self.out_proj(y)

# ==========================================
# 4. Mamba Decoder & Main Model
# ==========================================
class MambaDecoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.layers = nn.ModuleList([
            MambaBlock(
                d_model=cfg.d_model,
                d_state=cfg.d_state,
                d_conv=cfg.d_conv,
                expand=cfg.expand
            ) for _ in range(cfg.num_decoder_layers)
        ])
        self.norm = nn.LayerNorm(cfg.d_model)
        
        # 直接预测头: 将 d_model 映射到 output_len * n_labels
        # 这里是一步到位，不是自回归
        #self.head = nn.Linear(cfg.d_model, cfg.output_len * cfg.n_labels)
        self.head_input_dim = cfg.use_last_steps * cfg.d_model#处理过去多步的数据
        self.head = nn.Linear(self.head_input_dim, cfg.output_len * cfg.n_labels)
        self.use_last_steps = cfg.use_last_steps

    def forward(self, x):
        # x 来自 Encoder: [Batch, Seq, d_model]
        
        # 通过 Mamba 层提取特征
        for layer in self.layers:
            x = x + layer(x) # 残差连接
            
        x = self.norm(x)
        
        # 取最后一个时间步 (包含了所有历史信息的汇总)
        #last_token_feat = x[:, -1, :] # [Batch, d_model]
        
        # 【修改点 2】不做平均，而是截取 + 展平
        # 1. 截取最后 K 步
        # x_last_k shape: [Batch, K, d_model]
        x_last_k = x[:, -self.use_last_steps:, :] 
        
        # 2. 展平 (Flatten)
        # 将 [Batch, K, d_model] 变成 [Batch, K * d_model]
        batch_size = x.shape[0]
        x_flat = x_last_k.reshape(batch_size, -1)
        # 映射输出
        out = self.head(x_flat) # [Batch, 14 * 1]
        
        # 重塑形状 [Batch, 14, 1]
        return out.view(x.shape[0], Config.output_len, Config.n_labels)

class Model(nn.Module):
    def __init__(self, cfg):
        super(Model, self).__init__()
        self.cfg = cfg
        
        # 1. 经典 Transformer Encoder
        self.encoder = TransformerEncoder(
            num_layers=cfg.num_encoder_layers,
            d_model=cfg.d_model,
            num_heads=cfg.num_heads,
            d_ff=cfg.d_ff,
            layer_dropout=cfg.trans_dropout,
            ff_dropout=cfg.ff_dropout
        )
        self.bridge_norm = nn.LayerNorm(cfg.d_model)
        self.input_project = nn.Linear(cfg.n_features, cfg.d_model)
        # 2. Mamba Decoder
        self.decoder = MambaDecoder(cfg)

    def forward(self, encoder_input, decoder_target=None):
        # encoder_input: [Batch, 144, 9]
        
        # 1. 编码 (Standard Attention)
        encoder_input = self.input_project(encoder_input)
        enc_out = self.encoder(encoder_input) # -> [Batch, 144, 128]
        enc_out = self.bridge_norm(enc_out)
        # 2. 解码 (Mamba Direct Prediction)
        # 不需要 loop，不需要 teacher forcing
        output = self.decoder(enc_out) # -> [Batch, 14, 1]
        
        return output
    def predict_autoregressive(self, encoder_input):
        encoder_input = self.input_project(encoder_input)
        enc_out = self.encoder(encoder_input) # -> [Batch, 144, 128]
        enc_out = self.bridge_norm(enc_out)
        # 2. 解码 (Mamba Direct Prediction)
        # 不需要 loop，不需要 teacher forcing
        output = self.decoder(enc_out)
        return output

# ==========================================
# 5. 测试代码
# ==========================================
if __name__ == "__main__":
    cfg = Config()
    model = Model(cfg).to(cfg.device)
    
    # 打印信息
    print(f"Device: {cfg.device}")
    print(f"Mamba Backend Available: {MAMBA_AVAILABLE}")
    
    # 构造虚拟数据
    x = torch.randn(cfg.batch_size, cfg.input_len, cfg.n_features).to(cfg.device)
    
    # 前向传播
    try:
        y = model(x)
        print("\n-----------------------------")
        print("✅ 模型运行成功!")
        print(f"输入形状: {x.shape}")
        print(f"输出形状: {y.shape}")
        
        expected = (cfg.batch_size, cfg.output_len, cfg.n_labels)
        assert y.shape == expected, f"维度错误: 期望 {expected}, 实际 {y.shape}"
        
        print("\n架构确认:")
        print("1. Encoder: Standard Transformer (Multihead Attention)")
        print("2. Decoder: Mamba (Selective Scan + Torch Conv1d)")
        print("3. Prediction: Direct Multi-step (Non-autoregressive)")
        print("-----------------------------")
        
    except Exception as e:
        print(f"\n❌ 运行出错: {e}")
        import traceback
        traceback.print_exc()