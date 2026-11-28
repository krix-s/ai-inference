
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

torch.manual_seed(12)

modelName = "Qwen/Qwen2.5-0.5B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(modelName)
model = AutoModelForCausalLM.from_pretrained(modelName)

model.eval()

messages = [
    {"role": "user", "content": "Explain what is the sunk cost fallacy in behavioral psychology in 3 sentences"}
]


def greedy(next_token_logits):
    next_token = next_token_logits.argmax(dim=-1)
    return next_token


def temperature_sampling(next_token_logits, temperature):
    if temperature <= 0:
        raise ValueError("Temperature must be positive")

    # Scale logits using temperature, then convert them into probabilities
    scaled_logits = next_token_logits / temperature
    probabilities = torch.softmax(scaled_logits, dim=-1)

    # Sample one token from the probability distribution
    next_token = torch.multinomial(probabilities, num_samples=1)
    next_token = next_token.squeeze(-1)

    return next_token


def update_sequence(input_ids, attention_mask, next_token, generated_tokens):
    # to update the seq
    input_ids = torch.cat(
        [input_ids, next_token.unsqueeze(-1)], dim=-1
    )

    attention_mask = torch.cat(
        [attention_mask, torch.ones_like(next_token.unsqueeze(-1))], dim=-1
    )

    generated_tokens.append(next_token.item())

    return input_ids, attention_mask, generated_tokens


text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True
)

inputs = tokenizer(text, return_tensors="pt")

input_ids = inputs["input_ids"]
attention_mask = inputs["attention_mask"]
# tokenizer return type - input_ids - tensor, attention mask - tensor

temperature = 0.5
max_new_tokens = 30


# With KV cache
generated_tokens = []

for i in range(max_new_tokens):

    with torch.inference_mode():  # bcuz we arent training the model, save memory and computation
        if i == 0:
            output = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=True
            )
        else:
            output = model(
                input_ids=next_token.unsqueeze(-1),
                attention_mask=attention_mask,
                cache=cache,
                use_cache=True
            )

    cache = output.cache

    logits = output.logits
    next_token_logits = logits[:, -1, :]  # shape: (1, vocab size)

    # greedy selection
    # next_token = greedy(next_token_logits)
    next_token = temperature_sampling(next_token_logits, temperature)

    if next_token.item() == tokenizer.eos_token_id:
        break

    input_ids, attention_mask, generated_tokens = update_sequence(
        input_ids, attention_mask, next_token, generated_tokens
    )

print("Generated output (with KV cache):")
print(tokenizer.decode(generated_tokens))


# Without KV cache
input_ids = inputs["input_ids"].clone()
attention_mask = inputs["attention_mask"].clone()
generated_tokens = []

for i in range(max_new_tokens):

    with torch.inference_mode():  # bcuz we arent training the model
        output = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False
        )

    logits = output.logits
    next_token_logits = logits[:, -1, :]

    # greedy selection
    # next_token = greedy(next_token_logits)
    next_token = temperature_sampling(next_token_logits, temperature)

    if next_token.item() == tokenizer.eos_token_id:
        break

    input_ids, attention_mask, generated_tokens = update_sequence(
        input_ids, attention_mask, next_token, generated_tokens
    )

print("\nGenerated output (without KV cache):")
print(tokenizer.decode(generated_tokens))
