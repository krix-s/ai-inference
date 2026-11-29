# Part 2: llama.cpp CPU Inference Experiments

## Common setup

- Model: Qwen2.5-0.5B-Instruct
- Backend: CPU
- Prompt: "Explain what a CPU cache is in two sentences."
- Maximum generated tokens: 100, except where otherwise stated
- GGUF formats: FP16, Q8_0 and Q4_K_M

## Experiment 1: Thread count

Q8_0 model, context capacity 512. Three runs per thread configuration.

### Generation throughput

| Threads | Run 1 (tok/s) | Run 2 (tok/s) | Run 3 (tok/s) | Average (tok/s) |
|---:|---:|---:|---:|---:|
| 1 | 26.7 | 29.6 | 29.2 | 28.50 |
| 2 | 47.1 | 48.3 | 48.8 | 48.07 |
| 4 | 69.2 | 70.9 | 65.2 | 68.43 |
| 8 | 45.9 | 60.2 | 55.0 | 53.70 |

### Resource usage

Resource measurements below are from the third run only.

| Threads | CPU usage | Maximum RSS |
|---:|---:|---:|
| 1 | 97% | 737,680 KB |
| 2 | 173% | 737,748 KB |
| 4 | 276% | 737,532 KB |
| 8 | 567% | 737,780 KB |

Four threads gave the best average generation throughput. Eight threads were slower despite higher aggregate CPU utilization.

## Experiment 2: Context capacity

Q8_0 model, four threads. One run per configuration. The prompt and number of generated tokens were kept constant.

| Context capacity | Prompt evaluation (tok/s) | Generation (tok/s) | Maximum RSS |
|---:|---:|---:|---:|
| 512 | 376.9 | 66.7 | 737,456 KB |
| 1024 | 437.5 | 62.0 | 743,680 KB |
| 2048 | 325.3 | 65.8 | 756,160 KB |
| 4096 | 432.7 | 63.0 | 780,536 KB |

Maximum RSS increased with context capacity, while generation throughput remained within a relatively narrow range. This experiment changes the context capacity, not the actual prompt length.

## Experiment 3: Quantization

Four threads, context capacity 512. One run per format.

| Format | Prompt evaluation (tok/s) | Generation (tok/s) | Maximum RSS |
|---|---:|---:|---:|
| FP16 | 346.8 | 36.6 | 1,314,348 KB |
| Q8_0 | 365.5 | 58.3 | 737,608 KB |
| Q4_K_M | 394.4 | 78.4 | 588,028 KB |

Q4_K_M achieved the highest generation throughput and lowest maximum RSS in this experiment. Output quality was not evaluated.

## Experiment 4: mmap and page-cache behaviour

Q8_0 model, four threads, context capacity 512. The page cache was cleared before the first run using `sync` and `/proc/sys/vm/drop_caches`. The repeat run was performed immediately afterward without clearing the cache.

| Metric | First run | Repeat run |
|---|---:|---:|
| Prompt evaluation (tok/s) | 404.0 | 431.2 |
| Generation (tok/s) | 61.9 | 58.6 |
| Wall time | 1.55 s | 1.35 s |
| Maximum RSS | 737,216 KB | 737,460 KB |
| Major page faults | 17 | 0 |
| Minor page faults | 23,763 | 23,771 |

The first run had 17 major page faults, compared with zero on the repeat run. This is consistent with file-backed model pages being available in the Linux page cache during the repeat run. Generation throughput was slightly lower on the repeat run, so these measurements do not establish an improvement in token-generation speed.

## Experiment limitations

- Thread-count throughput is averaged across three runs; resource usage is from the third run only.
- Context-capacity and quantization configurations were each measured once.
- The mmap/page-cache experiment consisted of one cold-cache and one repeat run.
- CPU temperature, background activity and system scheduling may affect results.
- Context capacity is not the same as actual prompt length.
- Quantization quality differences were not evaluated.
