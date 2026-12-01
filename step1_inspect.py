import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

# مسیر پوشه مدلت روی درایو D
model_path = r"D:\training_models\smolLm2-1.7B"

print("🎒 در حال باز کردن کیف و کتاب مدل...")
tokenizer = AutoTokenizer.from_pretrained(model_path)

# بیایم یه جمله بهش بدیم ببینیم چطور قاچ می‌کنه!
text = "سلام عمو حسین! هوش مصنوعی خیلی باحاله."

# ۱. تکه‌تکه کردن (Tokenization)
tokens = tokenizer.tokenize(text)
input_ids = tokenizer.encode(text)
decoded_text = tokenizer.decode(input_ids)
print("\n--- نتیجه ایستگاه اول ---")
print(f"جمله اصلی: {text}")
print(f"تکه‌ها (Tokens): {tokens}")
print(f"کدهای عددی (Token IDs): {input_ids}")
print(f"تعداد توکن‌ها: {len(input_ids)}")
print(f"متنِ بازسازی‌شده: {decoded_text}")

