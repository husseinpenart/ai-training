import torch
from transformers import AutoModelForCausalLM

model_path = r"D:\training_models\smolLm2-1.7B"

print("🕵️‍♂️ در حال باز کردن درِ کاپوت SmolLM2-1.7B... یه لحظه صبر کن!")

# بارگذاری تمیز و بدون دردسر روی CPU
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    dtype=torch.float32
)

# چاپ ساختار لایه به لایه
print("\n--- نقشه مهندسی مدل (Model Architecture) ---")
print(model)

print("\n--- مشخصات فنی کلیدی ---")
config = model.config
print(f"تعداد لایه‌ها (Blocks): {config.num_hidden_layers}")
print(f"بعد مدل (d_model): {config.hidden_size}")
print(f"تعداد سرهای توجه (Heads): {config.num_attention_heads}")
print(f"اندازه لغت‌نامه (Vocab): {config.vocab_size}")
