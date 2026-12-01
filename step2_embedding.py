import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

model_path = r"D:\training_models\smolLm2-1.7B"

# تشخیص کارت گرافیک (اگر کودا داری بره رو GPU، وگرنه CPU)
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"🚀 موتور قراره روی چی روشن بشه؟ {device.upper()}")

print("🎒 در حال بارگذاری مغز مدل... یه قلپ چایی بخور!")
tokenizer = AutoTokenizer.from_pretrained(model_path)

# بدون device_map لود می‌کنیم و دستی می‌فرستیم رو دستگاه
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    dtype=torch.float16 if device == "cuda" else torch.float32
).to(device)

# یک کلمه تستی
text = "سلام"
inputs = tokenizer(text, return_tensors="pt").to(device)

print(f"\nتوکن‌های ورودی: {inputs.input_ids}")

# گرفتن لایه Embedding
embed_layer = model.get_input_embeddings()

# تبدیل به بردار
with torch.no_grad():
    token_vectors = embed_layer(inputs.input_ids)

print("\n--- نتیجه ایستگاه دوم (Embedding) ---")
print(f"ابعاد خروجی (Shape): {token_vectors.shape}")
print(f"معنی: [{token_vectors.shape[0]} تا جمله, {token_vectors.shape[1]} تا توکن, {token_vectors.shape[2]} بعدِ شناسنامه]")

print("\n۵ تا عدد اول از شناسنامه اولین توکن:")
print(token_vectors[0, 0, :5])
