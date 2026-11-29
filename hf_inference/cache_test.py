
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

modelName = "Qwen/Qwen2.5-0.5B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(modelName)
model = AutoModelForCausalLM.from_pretrained(modelName)

model.eval()

messages = [
    {"role": "user", "content": "Explain what is the sunk cost fallacy in behavioral psychology in 3 sentences"}
]

text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True
)

inputs = tokenizer(text, return_tensors="pt")

input_ids = inputs["input_ids"]
attention_mask = inputs["attention_mask"]

num_steps = 10

with torch.inference_mode():

    # Initial prompt comparison

    output_cached = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        use_cache=True
    )

    output_uncached = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        use_cache=False
    )

    cached_logits = output_cached.logits[:, -1, :]
    uncached_logits = output_uncached.logits[:, -1, :]

    print("\n--- Initial Prompt Comparison ---")
    print("Maximum difference:",
          (cached_logits - uncached_logits).abs().max().item())
    print("Mean difference:",
          (cached_logits - uncached_logits).abs().mean().item())

    print("Cached prediction:", cached_logits.argmax(dim=-1).item())
    print("Uncached prediction:", uncached_logits.argmax(dim=-1).item())

    cache = output_cached.cache

    # Both paths start with the same prompt

    current_input_ids = input_ids.clone()
    current_attention_mask = attention_mask.clone()

    print("\n--- Incremental Generation Tests ---")

    for i in range(num_steps):

        # Select one token using the cached logits.
        # Both paths will receive this exact same token.

        next_token = cached_logits.argmax(dim=-1)

        current_input_ids = torch.cat(
            [current_input_ids, next_token.unsqueeze(-1)],
            dim=-1
        )

        current_attention_mask = torch.cat(
            [
                current_attention_mask,
                torch.ones_like(next_token.unsqueeze(-1))
            ],
            dim=-1
        )

        # Cached path: process only the new token

        output_incremental = model(
            input_ids=next_token.unsqueeze(-1),
            attention_mask=current_attention_mask,
            cache=cache,
            use_cache=True
        )

        cache = output_incremental.cache

        # Uncached path: process the entire sequence

        output_full = model(
            input_ids=current_input_ids,
            attention_mask=current_attention_mask,
            use_cache=False
        )

        incremental_logits = output_incremental.logits[:, -1, :]
        full_logits = output_full.logits[:, -1, :]

        diff = torch.abs(incremental_logits - full_logits)

        incremental_token = incremental_logits.argmax(dim=-1).item()
        full_token = full_logits.argmax(dim=-1).item()

        print(f"\nStep {i + 1}")
        print("Maximum logit difference:", diff.max().item())
        print("Mean logit difference:", diff.mean().item())
        print("Cached prediction:", incremental_token)
        print("Uncached prediction:", full_token)
        print("Predictions match:", incremental_token == full_token)
        print("Cache sequence length:", cache.get_seq_length())

        # Use cached logits for the next iteration
        cached_logits = incremental_logits
