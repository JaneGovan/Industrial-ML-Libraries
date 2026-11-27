import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiHeadSelfAttention(nn.Module):
    def __init__(self, embed_dim, num_heads, training=False):
        super().__init__()
        assert embed_dim % num_heads == 0
        self.qkv_proj = nn.Linear(embed_dim, 3 * embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.num_heads = num_heads
        self.training = training

    def forward(self, x):
        batch_size, seq_len, _ = x.shape
        # 1. 一次性投影得到 Q, K, V
        qkv = self.qkv_proj(x).reshape(batch_size, seq_len, 3, self.num_heads, -1).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        attn_output = F.scaled_dot_product_attention(
            q, k, v, 
            is_causal=True,
            dropout_p=0.1 if self.training else 0.0
        )
        attn_output = attn_output.transpose(1, 2).reshape(batch_size, seq_len, -1)
        return self.out_proj(attn_output)
    
    
class ModelABC:
    def train(self, x_train, y_train, **kwargs):
        raise NotImplementedError("train method is not implemented")
    def evaluate(self, x_val, y_val, **kwargs):
        raise NotImplementedError("evaluate method is not implemented")
    def predict(self, x_test, **kwargs):
        raise NotImplementedError("predict method is not implemented")
    def load_model(self, model_path, **kwargs):
        raise NotImplementedError("load_model method is not implemented")
    def save_model(self, model_path, **kwargs):
        raise NotImplementedError("save_model method is not implemented")
