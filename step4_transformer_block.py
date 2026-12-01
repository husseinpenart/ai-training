import torch
import torch.nn as nn
import torch.nn.functional as F


class SingleHeadCausalSelfAttention(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.d_model = d_model
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x):
        B, T, C = x.shape  # Batch, Time (طول توکن‌ها), Channel (بعد مدل)

        Q = self.q_proj(x)
        K = self.k_proj(x)
        V = self.v_proj(x)

        # محاسبه نمرات توجه
        scores = torch.matmul(Q, K.transpose(-2, -1)) / (C ** 0.5)

        # ماسک علّی (نگاه نکردن به آینده)
        causal_mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(causal_mask, float("-inf"))

        weights = F.softmax(scores, dim=-1)
        output = torch.matmul(weights, V)
        return output


class TransformerBlock(nn.Module):
    def __init__(self, d_model, hidden_dim):
        super().__init__()
        # ۱. نرمال‌سازی اول
        self.ln1 = nn.LayerNorm(d_model)
        # ۲. اتنشن
        self.attn = SingleHeadCausalSelfAttention(d_model)
        # ۳. نرمال‌سازی دوم
        self.ln2 = nn.LayerNorm(d_model)
        # ۴. لایه MLP (تفکر و پردازش عمیق)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),  # تابع فعال‌ساز مدرن ترنسفرمرها
            nn.Linear(hidden_dim, d_model)
        )

    def forward(self, x):
        # ساختار Pre-LN (دقیقاً مثل مدل‌های مدرن)
        # اتصال میانبر اول (Residual 1)
        x = x + self.attn(self.ln1(x))
        # اتصال میانبر دوم (Residual 2)
        x = x + self.mlp(self.ln2(x))
        return x


# --- تست عملی بلوک ---
print("🧱 در حال تست یک بلوک کامل ترنسفرمر ساخته عمو حسین...")
torch.manual_seed(42)

# فرضا ۲ تا جمله، هر جمله ۴ تا توکن، هر توکن ۸ تا بعد
d_model = 8
hidden_dim = 32  # لایه میانی MLP معمولاً ۴ برابر بزرگتره
x = torch.randn(2, 4, d_model)

block = TransformerBlock(d_model=d_model, hidden_dim=hidden_dim)
out = block(x)

print(f"ابعاد ورودی:  {x.shape}")
print(f"ابعاد خروجی: {out.shape}")
print("\nتست موفق بود؟", "بله! ابعاد ورودی و خروجی کاملاً منطبق است." if x.shape == out.shape else "خیر!")
