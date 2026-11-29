# Part 1: Prefill, Decode and KV Cache

## Prefill and decode

LLM inference can be divided into two main stages: prefill and decode.

During prefill, the model processes the entire input prompt in one forward pass. It computes the key and value representations for the prompt tokens and stores them in the KV cache.

During decode, the model generates tokens autoregressively. Each new token depends on the previous tokens. Without KV caching, the model must repeatedly process the entire sequence generated so far. With KV caching, it reuses the key and value representations computed in earlier steps and processes only the new token.

## Why KV caching helps

In a transformer, attention uses key and value representations from previous tokens. These representations do not need to be recomputed at every generation step because the previous tokens have not changed.

The KV cache stores these representations so that subsequent decoding steps can reuse them. This reduces redundant computation, although the model still needs to access the cached values during attention.

The trade-off is additional memory usage. As the sequence grows, the cache also grows because every new token adds key and value entries for each transformer layer.

## My experiment

I implemented two generation loops using Qwen2.5-0.5B-Instruct:

- Cached: process the complete prompt initially, then pass only the latest token while reusing the cache.
- Uncached: process the entire growing sequence at every generation step.

Both implementations used greedy decoding and generated 30 tokens from the same 38-token prompt.

Across three runs, the cached implementation took an average of 1.5882 seconds, compared with 23.2909 seconds without caching. This corresponds to a 14.67x speedup.

The generated token sequences matched in all three runs.

## Limitations

The benchmark used one model, one prompt and greedy decoding. Only three runs were performed, and the cached implementation was always executed first. The measured speedup also includes Python-loop and framework overhead, not just model computation.

The result demonstrates the benefit of reusing previous attention states for this particular setup. It should not be treated as a universal speedup for all models or hardware.
