import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

modelName = "Qwen/Qwen2.5-0.5B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(modelName)
model = AutoModelForCausalLM.from_pretrained(
    modelName,
    dtype = torch.float32
)
model.eval()

print(model.config)


messages = [
    {"role": "user", "content": "Explain what a CPU cache is in two sentences."}
]

text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True
)

inputs = tokenizer(text, return_tensors="pt")

print("Formatted prompt:", text)

print(inputs)
print("Input Shape: ", inputs["input_ids"].shape )

token_ids = inputs["input_ids"][0]
tokens = tokenizer.convert_ids_to_tokens(token_ids)

print("Token IDs:", token_ids.tolist())
print("Individual tokens:", tokens)
print("Decoded text:", tokenizer.decode(token_ids))

with torch.no_grad():
    output = model.generate(
        inputs["input_ids"],
        max_new_tokens = 50
    )
print(tokenizer.decode(output[0], skip_special_tokens=True))

print("Input shape:", inputs["input_ids"].shape)
print("Output shape:", output.shape)

new_tokens = output[0, inputs["input_ids"].shape[1]:]

print("Generated token IDs:", new_tokens)
print("Generated text:", tokenizer.decode(new_tokens, skip_special_tokens=True))
print("Original prompt:", messages[0]["content"])
print("Decoded input:", tokenizer.decode(inputs["input_ids"][0]))
print("Full output:", tokenizer.decode(output[0]))