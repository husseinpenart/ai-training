import torch
import torch.nn.functional as F

print("🧩 در حال ساخت مکانیزم Attention با دستان پرتوان عمو حسین...")

# فرض کنیم یه جمله ۳ کلمه‌ای داریم، طول شناسنامه هر کلمه هم فقط ۴ تا عدده (خیلی ساده!)
# شکل داده: [تعداد جمله: 1, تعداد توکن: 3, بعد: 4]
torch.manual_seed(42) # برای اینکه اعداد تصادفی من و تو دقیقاً مثل هم بشه
X = torch.randn(1, 3, 4)

print("ورودی ما (۳ تا توکن با بعد ۴):")
print(X)

# مرحله ۱: ساخت Q و K و V
# در دنیای واقعی این‌ها لایه‌های خطی (nn.Linear) هستند، فعلاً فرض می‌کنیم ساخته شدن:
# هر لایه، ۴ عدد ورودی را به ۴ عدد تازه تبدیل می‌کند
query_layer = torch.nn.Linear(4, 4, bias=False)
key_layer = torch.nn.Linear(4, 4, bias=False)
value_layer = torch.nn.Linear(4, 4, bias=False)

Q = query_layer(X)
K = key_layer(X)
V = value_layer(X)


# مرحله ۲: ضرب سوال در کلید (Q * K^T)
# می‌خوایم ببینیم هر کلمه چقدر به کلمات دیگه ربط داره
# transpose(-2, -1) یعنی دو بعد آخر ماتریس K رو جابجا کن تا بشه ضربش کرد
d_k = Q.shape[-1] # عدد ۴
scores = torch.matmul(Q, K.transpose(-2, -1)) / (d_k ** 0.5)
causal_mask = torch.triu(
    torch.ones(scores.shape[-2:], dtype=torch.bool),
    diagonal=1
)
scores = scores.masked_fill(causal_mask, float("-inf"))
print("\n۱. نمرات خام ارتباط کلمات با هم (Scores):")
print(scores)

# مرحله ۳: تبدیل به درصد (Softmax)
# یعنی جمع ردیف‌ها بشه ۱ (۱۰۰ درصد)
weights = F.softmax(scores, dim=-1)

print("\n۲. ماتریس توجه (Attention Weights) - کی چقدر حواسش به کیه:")
print(weights)

# مرحله ۴: ضرب در ارزش‌ها (V)
output = torch.matmul(weights, V)

print("\n۳. خروجی نهایی غنی‌شده با هوشِ کلمات کناری:")
print(output.shape)
print(output)
