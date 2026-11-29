
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import time


torch.manual_seed(12)

modelName = "Qwen/Qwen2.5-0.5B-Instruct"

tokenizer = AutoTokenizer.from_pretrained(modelName)
model = AutoModelForCausalLM.from_pretrained(modelName)

model.eval()

messages = [
    {"role": "user", "content": "define the sunk cost fallacy in personal psychology"}
]


def greedy(next_token_logits):
    # simply select the token with the maximum logits
    next_token = next_token_logits.argmax(dim=-1)
    return next_token


def temperature_sampling(next_token_logits, temperature):
    if temperature <= 0:
        raise ValueError("Temperature must be positive") #prevent flipping probabilities

    # Scale logits using temperature, then convert them into probabilities
    scaled_logits = next_token_logits / temperature
    probabilities = torch.softmax(scaled_logits, dim=-1)

    # Sample one token from the probability distribution
    next_token = torch.multinomial(probabilities, num_samples=1) # randomly select
    next_token = next_token.squeeze(-1)

    return next_token


def topk_sampling(next_token_logits, k):
    vocab_sz = next_token_logits.shape[-1]

    if k <= 0 or k > vocab_sz:
        raise ValueError("k must be between 1 and vocabulary size")

    values, indices = torch.topk(next_token_logits, k=k, dim=-1)
    probabilities = torch.softmax(values, dim=-1)

    sampled_indx = torch.multinomial(probabilities, num_samples=1)
    next_token = torch.gather(indices, dim=-1, index=sampled_indx) # maps selected index to og vocab token id

    next_token = next_token.squeeze(-1)
    return next_token


def topp_sampling(next_token_logits, p): #nucleus sampling
    if p <= 0 or p > 1:
        raise ValueError("p must be between 0 and 1")

    # Sort logits in descending order
    sorted_logits, sorted_indices = torch.sort(
        next_token_logits, descending=True, dim=-1
    )
    # we sort before converting into probabilities 

    # Convert sorted logits into probabilities
    probabilities = torch.softmax(sorted_logits, dim=-1)

    # Calculate cumulative probabilities
    cumulative_probs = torch.cumsum(probabilities, dim=-1)

    # Remove tokens after the probability threshold
    remove_tokens = cumulative_probs > p

    # Shift the mask so that we keep the token that crosses p
    remove_tokens[..., 1:] = remove_tokens[..., :-1].clone()
    remove_tokens[..., 0] = False

    # Mask unwanted logits
    sorted_logits[remove_tokens] = float('-inf')

    # Convert remaining logits into probabilities
    probabilities = torch.softmax(sorted_logits, dim=-1)

    # Sample a token
    sampled_indx = torch.multinomial(probabilities, num_samples=1)

    # Map back to original vocabulary token ID
    next_token = torch.gather(
        sorted_indices, dim=-1, index=sampled_indx
    )

    return next_token.squeeze(-1)


def update_sequence(input_ids, attention_mask, next_token, generated_tokens):
    # to update the seq
    input_ids = torch.cat([input_ids, next_token.unsqueeze(-1)], dim=-1)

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
start_time = time.perf_counter()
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

    # selection
    next_token = greedy(next_token_logits)
    # next_token = temperature_sampling(next_token_logits, temperature)
    # next_token = topk_sampling(next_token_logits, 3)
    # next_token = topp_sampling(next_token_logits, 0.9)

    if next_token.item() == tokenizer.eos_token_id:
        break

    input_ids, attention_mask, generated_tokens = update_sequence(
        input_ids, attention_mask, next_token, generated_tokens
    )
cached_time = time.perf_counter() - start_time

cached_tokens = generated_tokens.copy()

print("Cached generation time: %.4f seconds" % cached_time)


print("Generated output (with KV cache):")
print(tokenizer.decode(generated_tokens))


# Without KV cache
input_ids = inputs["input_ids"].clone()
attention_mask = inputs["attention_mask"].clone()
generated_tokens = []

start_time = time.perf_counter()
for i in range(max_new_tokens):

    with torch.inference_mode():  # bcuz we arent training the model
        output = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False
        )

    logits = output.logits
    next_token_logits = logits[:, -1, :]

    # selection
    next_token = greedy(next_token_logits)
    # next_token = temperature_sampling(next_token_logits, temperature)
    # next_token = topk_sampling(next_token_logits, 3)
    # next_token = topp_sampling(next_token_logits, 0.9)

    if next_token.item() == tokenizer.eos_token_id:
        break

    input_ids, attention_mask, generated_tokens = update_sequence(
        input_ids, attention_mask, next_token, generated_tokens
    )
uncached_time = time.perf_counter() - start_time

uncached_tokens = generated_tokens.copy()

print("Un-cached generation time: %.4f seconds" % uncached_time)
print("\nGenerated output (without KV cache):")
print(tokenizer.decode(generated_tokens))


# Comparison
print("\nPerformance comparison:")
print("Prompt tokens:", inputs["input_ids"].shape[-1])
print("Generated tokens (cached):", len(cached_tokens))
print("Generated tokens (uncached):", len(uncached_tokens))
print("Outputs match:", cached_tokens == uncached_tokens)

print("Cached time: %.4f seconds" % cached_time)
print("Uncached time: %.4f seconds" % uncached_time)
print("Speedup: %.2fx" % (uncached_time / cached_time))
