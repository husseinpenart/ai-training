import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    def __init__(self, in_features, out_features, rank=4, alpha=8):
        super().__init__()

        # ۱. لایه اصلی (همون لایه سنگین مدل قبلی)
        self.original_layer = nn.Linear(in_features, out_features, bias=False)

        # قفل کردن لایه اصلی (Freeze): پایتورچ نباید برای این لایه گرادیان حساب کنه!
        self.original_layer.weight.requires_grad = False

        # ۲. دو ماتریس لاغر LoRA: A و B
        self.lora_A = nn.Parameter(torch.randn(in_features, rank) * 0.01)  # با اعداد خیلی ریز پر میشه
        self.lora_B = nn.Parameter(torch.zeros(rank, out_features))  # اولش صفر مطلقه تا اثری نذاره

        # ضریب اسکیلینگ (مقیاس): برای اینکه شدت اثرگذاری LoRA رو کنترل کنیم
        self.scaling = alpha / rank

    def forward(self, x):
        # خروجی لایه اصلی که بدون تغییر مونده:
        original_output = self.original_layer(x)

        # مسیر فرعی LoRA:
        # ورودی ابتدا ضرب در A میشه، بعد نتیجه ضرب در B میشه
        # فرمول: x -> (x * A) * B
        lora_output = (x @ self.lora_A @ self.lora_B) * self.scaling

        # خروجی نهایی جمع دو مسیره:
        return original_output + lora_output


# --- بیایید در عمل تستش کنیم ---
if __name__ == "__main__":
    print("🚀 در حال تست مکانیزم LoRA عمو حسین...\n")

    in_dim, out_dim = 1024, 1024
    rank = 4

    # ساخت لایه
    lora_layer = LoRALinear(in_dim, out_dim, rank=rank)

    # شمارش تعداد کل پارامترها در برابر پارامترهای قابل آموزش
    total_params = sum(p.numel() for p in lora_layer.parameters())
    trainable_params = sum(p.numel() for p in lora_layer.parameters() if p.requires_grad)

    print(f"📊 کل پارامترهای این لایه:       {total_params:,}")
    print(f"🎯 پارامترهای فعال برای آموزش: {trainable_params:,}")
    print(f"📉 درصد پارامترهای آموزش‌گیرنده: {100 * trainable_params / total_params:.2f}%\n")

    # یک بردار ورودی تست (مثلاً ۲ تا کلمه با بعد ۱۰۲۴)
    test_input = torch.randn(2, in_dim)
    output = lora_layer(test_input)

    print(f"ابعاد ورودی: {test_input.shape}")
    print(f"ابعاد خروجی: {output.shape}")
    print("✅ با موفقیت بدون تغییر در ابعاد عبور کرد!")
