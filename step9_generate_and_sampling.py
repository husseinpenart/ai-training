import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_path = r"D:\training_models\smolLm2-1.7B"

print("در حال بارگذاری مدل و توکنایزر روی CPU...")

tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    dtype=torch.float32
)
model.eval()

prompt = "Once upon a time"
inputs = tokenizer(prompt, return_tensors="pt")

print(f"\nPrompt: {prompt!r}")
print(f"تعداد توکن‌های ورودی: {inputs['input_ids'].shape[1]}")

# برای جلوگیری از محاسبه گرادیان؛ اینجا مدل را آموزش نمی‌دهیم.
with torch.inference_mode():
    # ۱. انتخاب حریصانه: هر بار توکن دارای بالاترین امتیاز انتخاب می‌شود.
    greedy_output = model.generate(
        **inputs,
        max_new_tokens=40,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id
    )

    # ۲. نمونه‌گیری با دما: انتخاب تصادفی‌تر یا محافظه‌کارانه‌تر.
    temperature_output = model.generate(
        **inputs,
        max_new_tokens=40,
        do_sample=True,
        temperature=0.8,
        pad_token_id=tokenizer.eos_token_id
    )

    # ۳. Top-K: مدل فقط از میان ۲۰ گزینه برتر نمونه‌گیری می‌کند.
    top_k_output = model.generate(
        **inputs,
        max_new_tokens=40,
        do_sample=True,
        temperature=0.8,
        top_k=20,
        pad_token_id=tokenizer.eos_token_id
    )

print("\n--- انتخاب حریصانه (Greedy) ---")
print(tokenizer.decode(greedy_output[0], skip_special_tokens=True))

print("\n--- نمونه‌گیری با Temperature=0.8 ---")
print(tokenizer.decode(temperature_output[0], skip_special_tokens=True))

print("\n--- نمونه‌گیری با Top-K=20 ---")
print(tokenizer.decode(top_k_output[0], skip_special_tokens=True))
