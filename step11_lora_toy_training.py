import torch
import torch.nn as nn

print("👨‍🏫 سلام عمو حسین! کلاس درس عملی LoRA شروع شد...")

# ۱. کتاب بزرگ و سنگین (لایه اصلی مدل با ۱۰۲۴ مغز/نورون)
# فرض کن این لایه از قبل آموزش دیده و فارسی بلد نیست!
base_layer = nn.Linear(1024, 1024)

# 🔒 قفل زدن به کتاب اصلی (دیگه هیچ ادیتی بهش نمی‌زنیم تا خراب نشه)
base_layer.weight.requires_grad = False
base_layer.bias.requires_grad = False


# ۲. ساختن همون دفترچه یادداشت جیبی (کلاس LoRA)
class LoRALayer(nn.Module):

  def __init__(self, original_layer, rank=4):
    super().__init__()
    self.original = original_layer

    # ورودی و خروجی مدل ۱۰۲۴ تاست
    # دفترچه ما فقط ۴ تا برگه لاغر داره! (rank=4)
    # برگه اول: فشرده‌سازی اطلاعات (از ۱۰۲۴ به ۴)
    self.A = nn.Parameter(torch.randn(1024, rank) * 0.01)
    # برگه دوم: باز کردن اطلاعات به حالت اول (از ۴ به ۱۰۲۴)
    self.B = nn.Parameter(torch.zeros(rank, 1024))

  def forward(self, x):
    # الف) حرف کتاب اصلی (دقیقاً همون دستوری که قبلاً بلد بود)
    main_result = self.original(x)

    # ب) یادداشت کوچک ما در دفترچه (فوت‌وفن جدید)
    lora_result = x @ self.A @ self.B

    # ج) جواب نهایی = دستور اصلی + یادداشت کمکی
    return main_result + lora_result


# ۳. وصل کردن دفترچه به لایه مدل
lora_model = LoRALayer(base_layer, rank=4)

# ورودی تستی (مثلاً ورودی کلمه یا جمله)
x = torch.randn(1, 1024)

# هدف ما: ما می‌خوایم خروجی این ورودی، همه عدداش نزدیک به عدد ۵ باشه!
target = torch.full((1, 1024), 5.0)

# ۴. وضع اول کار (قبل از آموزش دفترچه)
with torch.no_grad():
  first_output = lora_model(x)
  first_loss = nn.functional.mse_loss(first_output, target)
print(f"❌ خطای مدل قبل از خوندن دفترچه: {first_loss.item():.4f}")

# ۵. یاد دادن به دفترچه! (معلم فقط به ماتریس‌های A و B نمره می‌ده)
optimizer = torch.optim.AdamW([lora_model.A, lora_model.B], lr=0.05)

print("\n📝 در حال مشق نوشتن توی دفترچه LoRA...")
for step in range(50):
  optimizer.zero_grad()
  output = lora_model(x)
  loss = nn.functional.mse_loss(output, target)
  loss.backward()  # خطا فقط میره تو A و B، چون کتاب قفله!
  optimizer.step()

print(f"✅ خطای مدل بعد از یادگیری LoRA: {loss.item():.4f}")
print(
    f"🔒 آیا وزن کتاب اصلی دست خورد؟ {(base_layer.weight.grad is None)} (True یعنی حتی ۱ پیکسل هم تکون نخورده!)"
)
