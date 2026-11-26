CPU: Intel i5-1135G7
Physical cores: 4
Logical threads: 8
RAM: 16 GB DDR4-3200
Memory channels: Dual-channel
Theoretical bandwidth: 51.2 GB/s (3200 * 2 * 8)
L3 cache: 8 MB
SIMD: AVX2 and AVX-512 supported  (not explored)

tensor (x,y,z,w)
batch size, attention heads, sequence length, head dimension
no of indp seq processed in 1 batch, parallel attention mechanisms within transformer layer, no of tokens in one seq, size of vector each head operates 

flags in mem_bandwidth compilation
-O3:  optimize loops, eliminate unnecessary work, and generate faster machine instructions.

-march=native: use instruction sets supported by  CPU, such as AVX2 or AVX-512, when appropriate.

-std=c++17: Ensures the compiler uses C++17 language rules.
why? so that we dont accidently benchmark poorly optimised code rather than cpu's actual potential


Parameter	Value
CPU	        Intel i5-1135G7
N	        20 million
Repetitions	10
Arrays	    4 × 160 MB
Estimated   logical traffic	4.8 GB
Execution   time	0.220144 s
Estimated
effective 
bandwidth	21.80 GB/s
Checksums	Both 140 million



## Model
24 Transformer layers
14 query heads
2 KV heads
64 dimensions per head
GQA with 7 query heads sharing each KV head  (gqa vs mqa)
RoPE positional encoding (not explored)
SiLU activation (not explored)
RMSNorm(not explored)


### llama.cpp Initial Inference

- Runtime: llama.cpp
- Model: Qwen2.5-0.5B-Instruct
- Format: GGUF v3
- Quantization: Q8_0
- Hardware: Intel i5-1135G7 CPU
- Threads: 4
- Context size: 512

#### Initial Performance
- Prompt processing: 253.6 tokens/sec
- Token generation: 60.5 tokens/sec

#### Observations
- Model loaded successfully.
- Generated a coherent response.
- Prompt processing throughput was higher than generation throughput.

#### Limitations
- Single preliminary run.
- No repeated trials.
- Memory consumption not measured.
- CPU utilization not measured.


#### Second Resource Measurement

Threads: 4
Context size: 512
Maximum generated tokens: 100

Prompt processing: 417.0 tokens/sec
Token generation: 63.7 tokens/sec

Wall-clock time: 1.30 seconds
User CPU time: 3.89 seconds
System CPU time: 0.06 seconds
Average CPU utilization: 303%
Peak RSS: 737092 KB (~720 MiB)

Major page faults: 0
Minor page faults: 24190

System memory snapshot after inference:
- Total RAM: 15 GiB
- Used: 9.1 GiB
- Free: 866 MiB
- Buff/cache: 5.5 GiB
- Available: 6.3 GiB
- Swap used: 8.5 MiB

Limitations:
- Both inference runs are preliminary, single-run measurements.
- The second run used a different generation limit.
- CPU and memory measurements were collected only for the second run.
- RSS includes resident mapped model pages and other process memory.
- System memory was inspected after inference, not at peak usage.


logit = ln(p/1-p)
logit -inf to + inf
p = 0 to 1

input to softmax = e^logit
high prob -> very close to 1 
low prob ->very close to 0
temperature scaling - scale logits byT before sorfmax
increasing temp makes distribution less deterministic




