import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadCausalSelfAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        # باید مطمئن شیم بعد مدل بر تعداد سرها بخش‌پذیره (مثلاً 16 تقسیم بر 4 = 4)
        assert d_model % num_heads == 0, "d_model باید بر num_heads بخش‌پذیر باشد!"

        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads  # سهم هر کارآگاه از اطلاعات

        # لایه‌های Q, K, V برای کل مدل
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)

        # لایه نهایی که نظر همه کارآگاه‌ها رو با هم ترکیب می‌کنه
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x):
        B, T, C = x.shape  # Batch, طول جمله, d_model

        # ۱. ساخت Q, K, V و تقسیم کردنشون بین کارآگاه‌ها (Heads)
        # تغییر شکل از [B, T, C] به [B, num_heads, T, head_dim]
        Q = self.q_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.k_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.v_proj(x).view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        # ۲. محاسبه توجه برای هر کارآگاه به صورت موازی!
        scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.head_dim ** 0.5)

        # ماسک علّی (تقلب ممنوع!)
        causal_mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(causal_mask, float("-inf"))

        weights = F.softmax(scores, dim=-1)
        attn_output = torch.matmul(weights, V)  # شکل: [B, num_heads, T, head_dim]

        # ۳. چسباندن دوباره خروجی کارآگاه‌ها به هم و برگشت به شکل [B, T, C]
        attn_output = attn_output.transpose(1, 2).contiguous().view(B, T, C)

        return self.out_proj(attn_output)


# --- تست عملی Multi-Head Attention ---
print("🕵️‍♂️ در حال راه‌اندازی تیم ۴ نفره کارآگاه‌های Attention...")
torch.manual_seed(42)

d_model = 16
num_heads = 4  # ۴ تا سر (هر سر ۴ تا عدد می‌بینه)
x = torch.randn(2, 5, d_model)  # ۲ تا جمله، هر کدوم ۵ تا توکن

mha = MultiHeadCausalSelfAttention(d_model=d_model, num_heads=num_heads)
out = mha(x)

print(f"ابعاد ورودی:  {x.shape}")
print(f"ابعاد خروجی: {out.shape}")
print(f"تعداد پارامترهای قابل آموزش این لایه: {sum(p.numel() for p in mha.parameters())}")
