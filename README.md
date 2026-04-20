# Qwopus3.5-9B-v3.5 · T4 部署

> 在 Google Colab (T4 GPU) 上运行 [Jackrong/Qwopus3.5-9B-v3.5](https://huggingface.co/Jackrong/Qwopus3.5-9B-v3.5)
>
> Qwen3.5-9B 推理增强微调 · Claude Opus CoT 蒸馏 · 4-bit NF4 量化 · SDPA · float16 · KV Cache · DFlash

## 模型简介

Qwopus3.5-9B-v3.5 是基于 [Qwen3.5-9B](https://huggingface.co/unsloth/Qwen3.5-9B) 的推理增强微调模型，由 [Jackrong](https://huggingface.co/Jackrong) 使用 Claude (Opus) 蒸馏的 Chain-of-Thought 数据进行 SFT 训练。v3.5 相比 v3 使用了约 **2x 训练数据**，覆盖数学、编程、谜题、多语言对话、STEM 等领域。支持中文、英文、日文、韩文、西班牙文。

**许可证**: Apache 2.0

## 快速开始

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ctz168/qwenopus/blob/main/qwenopus_colab.ipynb)

1. 点击上方按钮打开 Colab
2. **运行时 → 更改运行时类型 → T4 GPU**
3. 依次运行每个 Cell

## T4 优化配置

| 配置 | 设置 | 原因 |
|------|------|------|
| 量化 | NF4 4-bit (`bitsandbytes`) | 9B 参数 ~18GB → ~6GB，适配 T4 16GB VRAM |
| Attention | `attn_implementation="sdpa"` | PyTorch 2.0+ SDPA，T4 上 `memory_efficient_attention` 后端，2-3x 加速 |
| 精度 | `torch.float16` | T4 (Turing sm_75) 原生 float16；bfloat16 需要 TF32 模拟，反而更慢 |
| KV Cache | `use_cache=True` | 缓存 Key/Value 矩阵，避免每步重复计算 |
| 二次量化 | `bnb_4bit_use_double_quant=True` | 额外节省 ~0.4GB VRAM |
| Speculative Decoding | [DFlash](https://github.com/z-lab/dflash) | Block Diffusion 推测解码，最高 6x 无损加速 |

### 为什么不用 bfloat16？

T4 是 Turing 架构 (compute capability 7.5)，**不原生支持 bfloat16**。使用 `torch.bfloat16` 时，PyTorch 通过 TF32 模拟，性能反而下降。`torch.float16` 是 T4 原生半精度格式。

### 为什么用 SDPA？

SDPA (Scaled Dot Product Attention) 是 PyTorch 2.0+ 的原生实现 (`F.scaled_dot_product_attention`)，自动选择最优后端。在 T4 上使用 `memory_efficient_attention`，比标准 multi-head attention 快 2-3x。

### 什么是 DFlash？

[DFlash](https://github.com/z-lab/dflash) (*Block Diffusion for Flash Speculative Decoding*) 由 Z Lab 提出 (arXiv 2602.06036)，是一种推测解码框架。与传统的逐 token 草稿模型 (如 EAGLE) 不同，DFlash 使用轻量级 Block Diffusion 模型**并行生成整块候选 token**，实现更高吞吐量。

**核心流程：**
1. Draft 阶段：Block Diffusion 模型并行生成 K 个候选 token (block_size=8/16)
2. Verify 阶段：Target 模型一次性并行验证所有 K 个 token
3. 接受的 token 提交，拒绝的从拒绝位置重新采样

**性能：**
- Qwen3.5-9B 上最高 **4.4x 加速**
- 相比 EAGLE-3 快 **2.5x**
- **完全无损** — 保持推测解码的数学保证

**T4 适配：**
- Draft 模型 (`z-lab/Qwen3.5-9B-DFlash`) 同样使用 4-bit NF4 量化
- Target (~6GB) + Draft (~6GB) ≈ 12GB < T4 16GB
- T4 受内存带宽限制 (65 GB/s vs H100 2000+ GB/s)，加速比会有所降低

## Notebook 内容

| Section | 说明 |
|---------|------|
| 环境检查 | GPU / CUDA / PyTorch 版本验证 |
| 模型加载 | 4-bit NF4 + SDPA + float16 + KV Cache |
| 最小测试 | Hello World / 数学推理 / 代码生成 |
| 流式生成 | `TextIteratorStreamer` 逐 token 输出 |
| Chat API | Gradio Web 聊天界面 (公共链接) |
| **DFlash 推测解码** | 加载 Draft 模型 + Standard vs DFlash 对比 + Block Size 对比 |
| 性能基准 | Token 速度 + VRAM 峰值测量 |

## 调用示例

### 基础推理 (4-bit + SDPA)

```python
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import torch

MODEL_ID = "Jackrong/Qwopus3.5-9B-v3.5"

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
)

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_config,
    attn_implementation="sdpa",
    torch_dtype=torch.float16,
    device_map="auto",
    trust_remote_code=True,
)
model.config.use_cache = True
model.eval()

messages = [{"role": "user", "content": "Hello!"}]
text = tokenizer.apply_chat_template(
    messages, tokenize=False, add_generation_prompt=True, enable_thinking=True
)
inputs = tokenizer(text, return_tensors="pt").to(model.device)

with torch.inference_mode():
    outputs = model.generate(
        **inputs, max_new_tokens=2048,
        temperature=0.6, top_p=0.95,
        do_sample=True, use_cache=True,
    )
new_tokens = outputs[0][inputs["input_ids"].shape[-1]:]
print(tokenizer.decode(new_tokens, skip_special_tokens=True))
```

### DFlash 推测解码

```python
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

# Target model (4-bit)
target = AutoModelForCausalLM.from_pretrained(
    "Jackrong/Qwopus3.5-9B-v3.5",
    quantization_config=bnb_config,
    attn_implementation="sdpa",
    torch_dtype=torch.float16,
    device_map="auto",
    trust_remote_code=True,
).eval()

# DFlash draft model (4-bit)
draft = AutoModel.from_pretrained(
    "z-lab/Qwen3.5-9B-DFlash",
    trust_remote_code=True,
    quantization_config=bnb_config,
    torch_dtype=torch.float16,
    device_map="auto",
).eval()

# Speculative decoding
input_ids = tokenizer.apply_chat_template(
    [{"role": "user", "content": "Hello!"}],
    return_tensors="pt", add_generation_prompt=True,
).cuda()

output = draft.speculative_generate(
    target, input_ids, tokenizer,
    max_new_tokens=256, block_size=8,
)
print(tokenizer.decode(output[0]))
```

## 参考资源

- [DFlash Paper (arXiv)](https://arxiv.org/abs/2602.06036)
- [DFlash GitHub](https://github.com/z-lab/dflash)
- [DFlash Draft Models](https://huggingface.co/collections/z-lab/dflash)
- [Jackrong/Qwopus3.5-9B-v3.5](https://huggingface.co/Jackrong/Qwopus3.5-9B-v3.5)

## 文件说明

```
qwenopus/
├── qwenopus_colab.ipynb   # Colab Notebook (22 cells, 一键运行)
└── README.md              # 本文件
```
