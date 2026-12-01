import torch
import torch.nn as nn
import torch.nn.functional as F


# ۱. همون بلوک ترنسفرمر قبلی خودت (بدون تغییر!)
class SingleHeadCausalSelfAttention(nn.Module):
    def __init__(self, d_model):
        super().__init__()
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x):
        B, T, C = x.shape
        Q, K, V = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / (C ** 0.5)
        causal_mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(causal_mask, float("-inf"))
        weights = F.softmax(scores, dim=-1)
        return torch.matmul(weights, V)


class TransformerBlock(nn.Module):
    def __init__(self, d_model, hidden_dim):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = SingleHeadCausalSelfAttention(d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, d_model)
        )

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


# ۲. کل مغز مدل (Mini-GPT)
class MiniGPT(nn.Module):
    def __init__(self, vocab_size, d_model, max_len):
        super().__init__()
        # الف) دفترچه شخصیت کلمات (Token Embedding)
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        # ب) شماره صندلی کلمات در جمله (Position Embedding)
        self.position_embedding = nn.Embedding(max_len, d_model)
        # ج) اتاق فکر (همون بلوک خودت!)
        self.block = TransformerBlock(d_model=d_model, hidden_dim=d_model * 4)
        # د) مرتب‌سازی نهایی و بلندگوی اعلام کلمه بعدی (LM Head)
        self.ln_final = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size)

    def forward(self, idx):
        B, T = idx.shape  # B: تعداد جملات، T: طول جمله

        # ساخت شماره صندلی‌ها: [0, 1, 2, ...]
        positions = torch.arange(0, T, device=idx.device)

        # ترکیب «شخصیت کلمه» + «شماره صندلی»
        x = self.token_embedding(idx) + self.position_embedding(positions)

        # عبور از اتاق فکر
        x = self.block(x)
        x = self.ln_final(x)

        # تبدیل به امتیاز برای کل کلمات لغت‌نامه (Logits)
        logits = self.lm_head(x)
        return logits


# --- تست عملی مینی‌مدل ---
print("🤖 در حال روشن کردن موتور Mini-GPT عمو حسین...")
torch.manual_seed(42)

vocab_size = 50  # فرض کن کل زبان ما فقط ۵۰ تا کلمه داره!
d_model = 16  # پرونده شخصیت هر کلمه ۱۶ تا عدد باشه
max_len = 10  # حداکثر طول جمله ۱۰ تا کلمه باشه

model = MiniGPT(vocab_size=vocab_size, d_model=d_model, max_len=max_len)

# یک جمله فرضی با ۴ کلمه (شماره‌های کلمات: ۵، ۱۲، ۳، ۲۹)
sample_input = torch.tensor([[5, 12, 3, 29]])

# مدل جمله رو می‌خونه و برای هر کلمه، حدس میزنه کلمه بعدی چیه!
logits = model(sample_input)

print(f"ورودی مدل (۴ تا کلمه): {sample_input.shape}")
print(f"خروجی مدل (Logits):    {logits.shape}")

# بیایید ببینیم مدل برای کلمه آخر (29)، کدوم کلمه از ۵۰ کلمه رو حدس زده؟
last_token_logits = logits[0, -1, :]  # امتیاز ۵۰ کلمه برای جایگاه آخر
predicted_id = torch.argmax(last_token_logits).item()

print(f"\n🎯 حدس فعلی مدل (قبل از آموزش) برای کلمه بعدی: شماره {predicted_id}")
