#!/usr/bin/env python3
"""
LFM2.5 Local Demo — runs on Apple Silicon via MLX
Demonstrates the LFM2.5-1.2B-Instruct model locally.
"""

import time
from mlx_lm import load, generate
from mlx_lm.sample_utils import make_sampler

MODEL_ID = "LiquidAI/LFM2.5-1.2B-Instruct-MLX-8bit"

print("=" * 60)
print("  LFM2.5-1.2B-Instruct — Local MLX Demo")
print("=" * 60)
print(f"\nLoading model: {MODEL_ID}")
print("(First run will download ~700MB from HuggingFace)\n")

start_load = time.time()
model, tokenizer = load(MODEL_ID)
load_time = time.time() - start_load
print(f"✅ Model loaded in {load_time:.1f}s\n")

# Create a sampler with generation parameters
sampler = make_sampler(temp=0.1, top_p=0.9)

# --- Demo prompts to showcase different capabilities ---
demos = [
    {
        "title": "1️⃣  General Knowledge",
        "messages": [{"role": "user", "content": "What is C. elegans and why is it important in biology? Keep your answer concise."}],
    },
    {
        "title": "2️⃣  Instruction Following",
        "messages": [{"role": "user", "content": "List exactly 5 renewable energy sources. Format each as a numbered item with a one-sentence description."}],
    },
    {
        "title": "3️⃣  Reasoning / Math",
        "messages": [{"role": "user", "content": "A train leaves Edinburgh at 9:00 AM traveling at 80 mph toward London, 400 miles away. Another train leaves London at 10:00 AM traveling at 100 mph toward Edinburgh. At what time do they meet? Show your working."}],
    },
    {
        "title": "4️⃣  Creative Writing",
        "messages": [{"role": "user", "content": "Write a haiku about artificial intelligence running on a tiny chip."}],
    },
]

for demo in demos:
    print("-" * 60)
    print(f"\n{demo['title']}")
    print(f"  Prompt: {demo['messages'][0]['content']}\n")
    
    prompt = tokenizer.apply_chat_template(
        demo["messages"],
        tokenize=False,
        add_generation_prompt=True,
    )
    
    start_gen = time.time()
    
    response = generate(
        model,
        tokenizer,
        prompt=prompt,
        verbose=True,
        max_tokens=512,
        sampler=sampler,
    )
    
    gen_time = time.time() - start_gen
    print(f"\n  ⏱️  Generated in {gen_time:.1f}s")
    print()

print("=" * 60)
print("  Demo complete!")
print("=" * 60)
