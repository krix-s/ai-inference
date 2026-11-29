# Part 2: Memory Bandwidth and KV Cache Growth

## Why decoding can become memory-bandwidth limited

During autoregressive decoding, the model generates one token at a time. For each token, the model's weights must be accessed across its transformer layers.

For a relatively small batch size, there may not be enough computation to fully utilize the CPU's arithmetic capacity. Moving model weights and intermediate data through the memory hierarchy can become a major part of the execution cost.

This is one reason quantization can improve CPU inference. Lower-precision weights occupy less memory, reducing the amount of data that needs to be transferred. In my experiment, Q4_K_M achieved 78.4 tokens/sec, compared with 58.3 tokens/sec for Q8_0 and 36.6 tokens/sec for FP16.

These results are consistent with the benefit of reducing weight size, although I did not directly profile memory traffic during inference.

## Memory bandwidth experiment

I implemented a STREAM-style triad benchmark:

A[i] = B[i] + 3 * C[i]

Each element involves two logical reads and one logical write. Assuming each element is a double-precision value, this gives an estimated 24 bytes of logical data movement per element.

The benchmark used 20 million elements and 10 repetitions. The measured elapsed time was approximately 0.220144 seconds, giving an estimated effective logical bandwidth of 21.80 GB/s.

This is an estimate based on the assumed logical traffic. It is not a direct measurement of DRAM traffic. Cache effects, write allocation and compiler optimizations can affect the actual traffic.

## KV cache growth with context length

The KV cache stores key and value tensors for previously processed tokens. Its memory requirement grows approximately linearly with sequence length.

For a decoder-only transformer, the approximate cache size is:

KV cache bytes = 2 * layers * KV heads * head dimension * bytes per element * sequence length * batch size

For Qwen2.5-0.5B-Instruct:

- Transformer layers: 24
- KV heads: 2
- Head dimension: 64

Assuming FP16 storage for the cache and a batch size of one:

Cache size per token = 2 * 24 * 2 * 64 * 2 bytes

This gives 12,288 bytes, or 12 KiB, per token.

At 512 tokens, this is approximately 6 MiB. At 4096 tokens, it is approximately 48 MiB.

These are theoretical estimates under the stated FP16 assumption, not direct measurements of the llama.cpp cache allocation.

## Observations from the context experiment

When I increased the context capacity from 512 to 4096, maximum RSS increased from 737,456 KB to 780,536 KB.

Generation throughput stayed between 62.0 and 66.7 tokens/sec. However, the actual prompt length remained constant, so this experiment measured the effect of changing context capacity rather than processing longer prompts.

## Conclusion

The experiments showed that reducing model precision improved CPU generation throughput and reduced memory usage. Increasing context capacity increased maximum RSS, while the short-prompt generation throughput remained relatively stable.

The memory bandwidth benchmark provided an estimate of effective logical bandwidth, but it did not directly measure the memory traffic of llama.cpp. A more detailed profiler-based experiment would be needed to establish exactly how much inference performance is limited by memory bandwidth.
