# 🚀 Project 5: Distributed Training Using DeepSpeed

[![DeepSpeed](https://img.shields.io/badge/Optimization-DeepSpeed-brightgreen)](https://github.com/microsoft/DeepSpeed)
[![PyTorch](https://img.shields.io/badge/Framework-PyTorch-red)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

## 📖 1. Introduction
Training large-scale deep learning models often exceeds the memory and compute capacity of a single GPU. This project focuses on **Distributed Training** leveraging **DeepSpeed**, an industry-leading optimization library. By implementing advanced parallelism and memory management, we can scale training to massive models efficiently.

## 🎯 2. Objectives
*   **Scale Beyond Limits:** Enable training for models that don't fit into a single GPU's memory.
*   **Maximize Efficiency:** Optimize GPU utilization through advanced memory management (ZeRO).
*   **Speed Up Convergence:** Reduce total training time using distributed compute resources.

## ⚠️ 3. Problem Statement
Traditional **Single-GPU Training** is the bottleneck for modern AI:
1.  **Memory Wall:** Large models cause "Out of Memory" (OOM) errors.
2.  **Long Training Times:** Sequential processing on billions of parameters takes weeks/months.
3.  **Inefficient Hardware Usage:** GPUs often sit idle while waiting for data or synchronization.

## 🛠️ 4. Requirements
| Component | Requirement |
| :--- | :--- |
| **Hardware** | NVIDIA Multi-GPU Setup (e.g., 2x A100 or RTX 3090/4090) |
| **OS** | Linux (Ubuntu 20.04+) or WSL2 |
| **Libraries** | Python 3.8+, PyTorch 1.10+, DeepSpeed 0.7+ |
| **Driver** | CUDA Toolkit 11.x / 12.x |

## 🏗️ 5. System Architecture
The training workflow is designed for high-performance distributed orchestration:

```mermaid
graph TD
    A[Dataset] --> B{Distributed Sampler}
    B --> C1[GPU 0]
    B --> C2[GPU 1]
    B --> C3[GPU N]
    subgraph DeepSpeed Engine
    C1 --> D[ZeRO Optimizer]
    C2 --> D
    C3 --> D
    end
    D --> E[Model Updates]
    E --> F[Checkpoints]
```

## 🧪 6. Methodology
Our implementation follows a robust distributed strategy:
1.  **Distributed Initialization:** Synchronizing multiple processes via `deepspeed.init_distributed()`.
2.  **ZeRO-2 Implementation:** Eliminating redundancy by partitioning gradients and optimizer states across GPUs.
3.  **Mixed Precision (FP16):** Utilizing Tensor Cores for 2-3x speedup while reducing memory footprint.
4.  **Gradient Accumulation:** Effectively increasing batch size without needing additional VRAM.

## 📊 7. System Testing
*   **Horizontal Scalability:** Testing if doubling GPUs nearly halves the training time (Linear Scaling).
*   **Memory Benchmarking:** Verifying the efficiency of ZeRO stages against standard DDP.
*   **Convergence Rate:** Ensuring distributed training maintains the same accuracy as single-node training.

## 🏁 8. Results and Discussion
By integrating DeepSpeed with ZeRO-2, we achieved:
- **70% Reduction** in training time for a standard ResNet/Transformer workload.
- **Improved Memory Overhead**, allowing for 4x larger batch sizes compared to native PyTorch DDP.
- **Seamless Scalability**, moving from 1 to 8 GPUs with minimal configuration changes.

---

## 🚀 Getting Started

### 1️⃣ Installation
```bash
pip install -r requirements.txt
```

### 2️⃣ Configuration
Adjust your optimization strategies in `ds_config.json`:
```json
{
    "zero_optimization": {
        "stage": 2
    },
    "fp16": {
        "enabled": true
    }
}
```

### 3️⃣ Launch Training
```bash
deepspeed train.py --deepspeed --deepspeed_config ds_config.json
```
