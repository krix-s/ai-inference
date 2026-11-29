# Part 1: Hugging Face Generation and KV Cache

## Setup

- Model: Qwen/Qwen2.5-0.5B-Instruct
- Framework: PyTorch and Hugging Face Transformers
- Device: CPU
- Prompt length: 38 tokens
- Generated tokens: 30
- Decoding strategy: Greedy
- Benchmark runs: 3

## Results

| Run | Cached time (s) | Uncached time (s) | Speedup |
|---|---:|---:|---:|
| 1 | 1.7818 | 24.5373 | 13.77x |
| 2 | 1.4629 | 19.2038 | 13.13x |
| 3 | 1.5198 | 26.1317 | 17.19x |
| **Average** | **1.5882** | **23.2909** | **14.67x** |

All three runs generated 30 tokens in both configurations. The generated token sequences matched in every run.

## Observation

KV caching reduced the average generation time from approximately 23.29 seconds to 1.59 seconds, giving an average speedup of 14.67x.

The uncached implementation processes the entire growing sequence at every generation step. The cached implementation processes the initial prompt once and then passes only the newly generated token while reusing previously computed key and value states.

## Limitations

- Only three benchmark runs were performed.
- The cached implementation was always executed before the uncached implementation.
- CPU load, temperature and other background activity may have affected timings.
- The result applies to this model, prompt and generation configuration; it should not be generalized to every model or workload.
