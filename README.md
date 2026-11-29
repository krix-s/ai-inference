# Foundations of AI Inference

A hands-on exploration of LLM inference, focusing on token generation, KV caching, quantization, CPU performance and memory behaviour.

This project implements custom autoregressive generation using Hugging Face Transformers and benchmarks CPU inference using llama.cpp.

## Hardware

| Component | Specification |
|---|---|
| CPU | Intel Core i5-1135G7 |
| Physical cores | 4 |
| Logical threads | 8 |
| RAM | 16 GB DDR4 |
| GPU | CPU-only experiments |
| OS | Fedora Linux 44 |

## Software

| Component | Version |
|---|---|
| Python | 3.14.10 |
| PyTorch | 2.15.0+cpu |
| Transformers | 5.24.0 |
| Accelerate | 1.16.0 |
| llama.cpp | Build 12628, commit 8a97fa98a |

## Model

Qwen/Qwen2.5-0.5B-Instruct

Part 1 uses the Hugging Face model. Part 2 uses its GGUF variants:

- FP16
- Q8_0
- Q4_K_M

Model files are not included because of their size.

## Repository structure

```text
ai-inference/
├── benchmarks/
│   ├── memory_bandwidth.cpp
│   └── tensor_experiments.py
├── deliverables/
│   ├── part1_results.md
│   ├── part1_analysis.md
│   ├── part2_results.md
│   └── part2_analysis.md
├── hf_inference/
│   ├── generation.py
│   ├── cache_test.py
│   └── inspect_model.py
├── requirements.txt
└── README.md
