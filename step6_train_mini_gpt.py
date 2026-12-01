import torch
import torch.nn as nn
import torch.nn.functional as F


# --- همان معماری زنگ پنجم ---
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


class MiniGPT(nn.Module):
    def __init__(self, vocab_size, d_model, max_len):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(max_len, d_model)
        self.block = TransformerBlock(d_model=d_model, hidden_dim=d_model * 4)
        self.ln_final = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size)

    def forward(self, idx):
        B, T = idx.shape
        positions = torch.arange(0, T, device=idx.device)
        x = self.token_embedding(idx) + self.position_embedding(positions)
        x = self.block(x)
        x = self.ln_final(x)
        return self.lm_head(x)


# --- بخش جدید: ساخت لغت‌نامه کوچک و آموزش! ---
torch.manual_seed(42)

# ۱. یک جمله ساده فارسی
words = ["عمو", "حسین", "با", "پایتورچ", "هوش", "مصنوعی", "می‌سازد"]
word_to_id = {w: i for i, w in enumerate(words)}
id_to_word = {i: w for i, w in enumerate(words)}

# تبدیل جمله به عدد: [0, 1, 2, 3, 4, 5, 6]
data = torch.tensor([word_to_id[w] for w in words])

# ورودی (X): از "عمو" تا "مصنوعی"
# هدف (Y): از "حسین" تا "می‌سازد" (یعنی هر کلمه باید کلمه بعدی‌اش رو حدس بزنه!)
X = data[:-1].unsqueeze(0)  # شکل: [1, 6]
Y = data[1:].unsqueeze(0)  # شکل: [1, 6]

# ۲. ساخت مدل و ابزار آموزش (Optimizer)
model = MiniGPT(vocab_size=len(words), d_model=16, max_len=10)
optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)

print("🎓 شروع کلاس درس Mini-GPT...")
for step in range(201):
    # الف) حدس مدل
    logits = model(X)  # شکل: [1, 6, 7]

    # ب) محاسبه میزان خطا (Loss)
    loss = F.cross_entropy(logits.view(-1, len(words)), Y.view(-1))

    # ج) صفر کردن گرادیان قبلی + محاسبه گرادیان جدید + آپدیت وزن‌ها
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if step % 50 == 0:
        print(f"دور {step:3d} | میزان خطا (Loss): {loss.item():.4f}")

# --- تست تولید متن بعد از آموزش! ---
print("\n✨ بیایید مدل رو امتحان کنیم! بهش می‌گیم: 'عمو حسین'")
test_tokens = [word_to_id["عمو"], word_to_id["حسین"]]

for _ in range(5):  # ۵ تا کلمه بعدی رو خودش تولید کنه
    inp = torch.tensor([test_tokens])
    with torch.no_grad():
        logits = model(inp)
    # برداشتن محتمل‌ترین کلمه بعدی
    next_id = torch.argmax(logits[0, -1, :]).item()
    test_tokens.append(next_id)

generated_sentence = " ".join([id_to_word[i] for i in test_tokens])
print(f"🗣️ خروجی مدل: {generated_sentence}")
