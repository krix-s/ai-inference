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


