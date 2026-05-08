import torch
import torch.nn as nn

class Model(nn.Module):
    def __init__(self, cfg):
        super(Model, self).__init__()
        
        # 兼容性处理
        if hasattr(cfg, 'model_cfg'):
            model_cfg = cfg.model_cfg
        else:
            model_cfg = cfg
            
        self.input_len = getattr(model_cfg, 'input_len')
        self.output_len = getattr(model_cfg, 'output_len')
        
        # 💡 这里的 n_features 必须和你的 FINAL_SELECTED_FEATURES 数量一致！
        # 我们上面精简出来的特征是 12 个，所以默认值给 12
        self.n_features = getattr(model_cfg, 'n_features') 
        self.n_labels = getattr(model_cfg, 'n_labels')
        
        # MLP 参数
        hidden_dim = getattr(model_cfg, 'hidden_dim')
        num_layers = getattr(model_cfg, 'num_layers')
        dropout_prob = getattr(model_cfg, 'dropout')
        
        # 2. 计算展平后的输入维度: Time * Features (120 * 12 = 1440)
        self.input_flat_dim = self.input_len * self.n_features
        self.output_flat_dim = self.output_len * self.n_labels
        
        self.use_residual = model_cfg.use_residual
        
        # 3. 构建网络层
        layers = []
        
        # --- 输入层 (Input -> Hidden) ---
        layers.append(nn.Linear(self.input_flat_dim, hidden_dim))
        layers.append(nn.ReLU())
        if dropout_prob > 0:
            layers.append(nn.Dropout(dropout_prob))
        
        # --- 中间隐层 (Hidden -> Hidden) ---
        for _ in range(num_layers - 2):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.ReLU())
            if dropout_prob > 0:
                layers.append(nn.Dropout(dropout_prob))
            
        # --- 输出层 (Hidden -> Output) ---
        layers.append(nn.Linear(hidden_dim, self.output_flat_dim))
        
        self.net = nn.Sequential(*layers)
        
        print(f"[MLP Model Init] In: {self.input_flat_dim} ({self.input_len}x{self.n_features}) -> Hidden: {hidden_dim} x {num_layers} -> Out: {self.output_flat_dim}")

    def forward(self, x, decoder_target=None):
        """
        Args:
            x: [Batch, Input_Len, N_Features]
        Returns:
            out: [Batch, Output_Len] (当 n_labels=1 时)
        """
        B, L, F = x.shape
        
        last_observed_wind = x[:, -1, 0]

        if F != self.n_features:
            raise ValueError(f"模型配置的特征数为 {self.n_features}，但实际传入的特征数为 {F}！请检查 config 设置。")

        x_flat = x.reshape(B, -1)
        
        out_flat = self.net(x_flat)

        out = out_flat.reshape(B, self.output_len, self.n_labels)

        base_wind = last_observed_wind.unsqueeze(1).unsqueeze(2)

        if self.use_residual:
            final_pred = base_wind + out
        else:
            final_pred = out
        
        if self.n_labels == 1:
            final_pred = final_pred.squeeze(-1)
            
        return final_pred
    