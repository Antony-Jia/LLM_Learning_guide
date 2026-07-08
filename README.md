# Transformer Math & Advanced AI Guide

这套材料按 Transformer 的核心基础模块以及先进的大模型技术展开。每个模块均包含详细的数学公式推导、独立可运行的 PyTorch 数学代码、以及精心设计的网页端交互式可视化教学 Sandbox。

## 目录与索引总览表

| 章节 | 模块/技术主题 | 教学网页 (HTML) | 学习笔记 (Markdown) | 独立示例源码 (Python) |
| :--- | :--- | :--- | :--- | :--- |
| 01.a | **Token Embedding** | [点击进入 (HTML)](file:///D:/Learning/transformer_math_guide/markdown/01_token_embedding.html) | [查看笔记 (MD)](file:///D:/Learning/transformer_math_guide/markdown/01_token_embedding.md) | [源码 (Python)](file:///D:/Learning/transformer_math_guide/code/01_token_embedding.py) |
| 01.b | **Positional Encoding** | [点击进入 (HTML)](file:///D:/Learning/transformer_math_guide/markdown/02_positional_encoding.html) | [查看笔记 (MD)](file:///D:/Learning/transformer_math_guide/markdown/02_positional_encoding.md) | [源码 (Python)](file:///D:/Learning/transformer_math_guide/code/02_positional_encoding.py) |
| 01.c | **Self-Attention** | [点击进入 (HTML)](file:///D:/Learning/transformer_math_guide/markdown/03_self_attention.html) | [查看笔记 (MD)](file:///D:/Learning/transformer_math_guide/markdown/03_self_attention.md) | [源码 (Python)](file:///D:/Learning/transformer_math_guide/code/03_self_attention.py) |
| 01.d | **Multi-Head Attention** | [点击进入 (HTML)](file:///D:/Learning/transformer_math_guide/markdown/04_multi_head_attention.html) | [查看笔记 (MD)](file:///D:/Learning/transformer_math_guide/markdown/04_multi_head_attention.md) | [源码 (Python)](file:///D:/Learning/transformer_math_guide/code/04_multi_head_attention.py) |
| 01.e | **Feed Forward Network** | [点击进入 (HTML)](file:///D:/Learning/transformer_math_guide/markdown/05_feed_forward.html) | [查看笔记 (MD)](file:///D:/Learning/transformer_math_guide/markdown/05_feed_forward.md) | [源码 (Python)](file:///D:/Learning/transformer_math_guide/code/05_feed_forward.py) |
| 01.f | **Residual Connection** | [点击进入 (HTML)](file:///D:/Learning/transformer_math_guide/markdown/06_residual_connection.html) | [查看笔记 (MD)](file:///D:/Learning/transformer_math_guide/markdown/06_residual_connection.md) | [源码 (Python)](file:///D:/Learning/transformer_math_guide/code/06_residual_connection.py) |
| 01.g | **LayerNorm** | [点击进入 (HTML)](file:///D:/Learning/transformer_math_guide/markdown/07_layer_norm.html) | [查看笔记 (MD)](file:///D:/Learning/transformer_math_guide/markdown/07_layer_norm.md) | [源码 (Python)](file:///D:/Learning/transformer_math_guide/code/07_layer_norm.py) |
| 01.h | **Softmax & Cross Entropy** | [点击进入 (HTML)](file:///D:/Learning/transformer_math_guide/markdown/08_softmax_cross_entropy.html) | [查看笔记 (MD)](file:///D:/Learning/transformer_math_guide/markdown/08_softmax_cross_entropy.md) | [源码 (Python)](file:///D:/Learning/transformer_math_guide/code/08_softmax_cross_entropy.py) |
| 01.i | **Backpropagation** | [点击进入 (HTML)](file:///D:/Learning/transformer_math_guide/markdown/09_backpropagation.html) | [查看笔记 (MD)](file:///D:/Learning/transformer_math_guide/markdown/09_backpropagation.md) | [源码 (Python)](file:///D:/Learning/transformer_math_guide/code/09_backpropagation.py) |
| 02 | **BERT** | [点击进入 (HTML)](file:///D:/Learning/transformer_math_guide/02_bert/visualization.html) | [查看说明 (MD)](file:///D:/Learning/transformer_math_guide/02_bert/README.md) | [源码 (Python)](file:///D:/Learning/transformer_math_guide/02_bert/demo.py) |
| 03 | **GPT** | [点击进入 (HTML)](file:///D:/Learning/transformer_math_guide/03_gpt/visualization.html) | [查看说明 (MD)](file:///D:/Learning/transformer_math_guide/03_gpt/README.md) | [源码 (Python)](file:///D:/Learning/transformer_math_guide/03_gpt/demo.py) |
| 04 | **GPT-2** | [点击进入 (HTML)](file:///D:/Learning/transformer_math_guide/04_gpt_2/visualization.html) | [查看说明 (MD)](file:///D:/Learning/transformer_math_guide/04_gpt_2/README.md) | [源码 (Python)](file:///D:/Learning/transformer_math_guide/04_gpt_2/demo.py) |
| 05 | **Scaling Laws** | [点击进入 (HTML)](file:///D:/Learning/transformer_math_guide/05_scaling_laws/visualization.html) | [查看说明 (MD)](file:///D:/Learning/transformer_math_guide/05_scaling_laws/README.md) | [源码 (Python)](file:///D:/Learning/transformer_math_guide/05_scaling_laws/demo.py) |
| 06 | **GPT-3** | [点击进入 (HTML)](file:///D:/Learning/transformer_math_guide/06_gpt_3/visualization.html) | [查看说明 (MD)](file:///D:/Learning/transformer_math_guide/06_gpt_3/README.md) | [源码 (Python)](file:///D:/Learning/transformer_math_guide/06_gpt_3/demo.py) |
| 07 | **The Pile** | [点击进入 (HTML)](file:///D:/Learning/transformer_math_guide/07_the_pile/visualization.html) | [查看说明 (MD)](file:///D:/Learning/transformer_math_guide/07_the_pile/README.md) | [源码 (Python)](file:///D:/Learning/transformer_math_guide/07_the_pile/demo.py) |
| 08 | **Chinchilla Scaling** | [点击进入 (HTML)](file:///D:/Learning/transformer_math_guide/08_chinchilla/visualization.html) | [查看说明 (MD)](file:///D:/Learning/transformer_math_guide/08_chinchilla/README.md) | [源码 (Python)](file:///D:/Learning/transformer_math_guide/08_chinchilla/demo.py) |
| 09 | **PaLM** | [点击进入 (HTML)](file:///D:/Learning/transformer_math_guide/09_palm/visualization.html) | [查看说明 (MD)](file:///D:/Learning/transformer_math_guide/09_palm/README.md) | [源码 (Python)](file:///D:/Learning/transformer_math_guide/09_palm/demo.py) |
| 10 | **OPT** | [点击进入 (HTML)](file:///D:/Learning/transformer_math_guide/10_opt/visualization.html) | [查看说明 (MD)](file:///D:/Learning/transformer_math_guide/10_opt/README.md) | [源码 (Python)](file:///D:/Learning/transformer_math_guide/10_opt/demo.py) |
| 11 | **BLOOM** | [点击进入 (HTML)](file:///D:/Learning/transformer_math_guide/11_bloom/visualization.html) | [查看说明 (MD)](file:///D:/Learning/transformer_math_guide/11_bloom/README.md) | [源码 (Python)](file:///D:/Learning/transformer_math_guide/11_bloom/demo.py) |
| 12 | **LLaMA** | [点击进入 (HTML)](file:///D:/Learning/transformer_math_guide/12_llama/visualization.html) | [查看说明 (MD)](file:///D:/Learning/transformer_math_guide/12_llama/README.md) | [源码 (Python)](file:///D:/Learning/transformer_math_guide/12_llama/demo.py) |
| 13 | **InstructGPT (RLHF)** | [点击进入 (HTML)](file:///D:/Learning/transformer_math_guide/13_instruct_gpt/visualization.html) | [查看说明 (MD)](file:///D:/Learning/transformer_math_guide/13_instruct_gpt/README.md) | [源码 (Python)](file:///D:/Learning/transformer_math_guide/13_instruct_gpt/demo.py) |
| 14 | **Constitutional AI** | [点击进入 (HTML)](file:///D:/Learning/transformer_math_guide/14_constitutional_ai/visualization.html) | [查看说明 (MD)](file:///D:/Learning/transformer_math_guide/14_constitutional_ai/README.md) | [源码 (Python)](file:///D:/Learning/transformer_math_guide/14_constitutional_ai/demo.py) |
| 15 | **Self-Instruct** | [点击进入 (HTML)](file:///D:/Learning/transformer_math_guide/15_self_instruct/visualization.html) | [查看说明 (MD)](file:///D:/Learning/transformer_math_guide/15_self_instruct/README.md) | [源码 (Python)](file:///D:/Learning/transformer_math_guide/15_self_instruct/demo.py) |
| 16 | **LoRA** | [点击进入 (HTML)](file:///D:/Learning/transformer_math_guide/16_lora/visualization.html) | [查看说明 (MD)](file:///D:/Learning/transformer_math_guide/16_lora/README.md) | [源码 (Python)](file:///D:/Learning/transformer_math_guide/16_lora/demo.py) |
| 17 | **QLoRA** | [点击进入 (HTML)](file:///D:/Learning/transformer_math_guide/17_qlora/visualization.html) | [查看说明 (MD)](file:///D:/Learning/transformer_math_guide/17_qlora/README.md) | [源码 (Python)](file:///D:/Learning/transformer_math_guide/17_qlora/demo.py) |
| 18 | **FlashAttention** | [点击进入 (HTML)](file:///D:/Learning/transformer_math_guide/18_flash_attention/visualization.html) | [查看说明 (MD)](file:///D:/Learning/transformer_math_guide/18_flash_attention/README.md) | [源码 (Python)](file:///D:/Learning/transformer_math_guide/18_flash_attention/demo.py) |
| 19 | **FlashAttention-2** | [点击进入 (HTML)](file:///D:/Learning/transformer_math_guide/19_flash_attention_2/visualization.html) | [查看说明 (MD)](file:///D:/Learning/transformer_math_guide/19_flash_attention_2/README.md) | [源码 (Python)](file:///D:/Learning/transformer_math_guide/19_flash_attention_2/demo.py) |
| 20 | **RoPE** | [点击进入 (HTML)](file:///D:/Learning/transformer_math_guide/20_rope/visualization.html) | [查看说明 (MD)](file:///D:/Learning/transformer_math_guide/20_rope/README.md) | [源码 (Python)](file:///D:/Learning/transformer_math_guide/20_rope/demo.py) |
| 21 | **ALiBi** | [点击进入 (HTML)](file:///D:/Learning/transformer_math_guide/21_alibi/visualization.html) | [查看说明 (MD)](file:///D:/Learning/transformer_math_guide/21_alibi/README.md) | [源码 (Python)](file:///D:/Learning/transformer_math_guide/21_alibi/demo.py) |
| 22 | **MQA** | [点击进入 (HTML)](file:///D:/Learning/transformer_math_guide/22_mqa/visualization.html) | [查看说明 (MD)](file:///D:/Learning/transformer_math_guide/22_mqa/README.md) | [源码 (Python)](file:///D:/Learning/transformer_math_guide/22_mqa/demo.py) |
| 23 | **GQA** | [点击进入 (HTML)](file:///D:/Learning/transformer_math_guide/23_gqa/visualization.html) | [查看说明 (MD)](file:///D:/Learning/transformer_math_guide/23_gqa/README.md) | [源码 (Python)](file:///D:/Learning/transformer_math_guide/23_gqa/demo.py) |
| 24 | **Speculative Decoding** | [点击进入 (HTML)](file:///D:/Learning/transformer_math_guide/24_speculative_decoding/visualization.html) | [查看说明 (MD)](file:///D:/Learning/transformer_math_guide/24_speculative_decoding/README.md) | [源码 (Python)](file:///D:/Learning/transformer_math_guide/24_speculative_decoding/demo.py) |
| 25 | **PagedAttention** | [点击进入 (HTML)](file:///D:/Learning/transformer_math_guide/25_paged_attention/visualization.html) | [查看说明 (MD)](file:///D:/Learning/transformer_math_guide/25_paged_attention/README.md) | [源码 (Python)](file:///D:/Learning/transformer_math_guide/25_paged_attention/demo.py) |
| 26 | **RAG** | [点击进入 (HTML)](file:///D:/Learning/transformer_math_guide/26_rag/visualization.html) | [查看说明 (MD)](file:///D:/Learning/transformer_math_guide/26_rag/README.md) | [源码 (Python)](file:///D:/Learning/transformer_math_guide/26_rag/demo.py) |
| 27 | **Chain of Thought** | [点击进入 (HTML)](file:///D:/Learning/transformer_math_guide/27_chain_of_thought/visualization.html) | [查看说明 (MD)](file:///D:/Learning/transformer_math_guide/27_chain_of_thought/README.md) | [源码 (Python)](file:///D:/Learning/transformer_math_guide/27_chain_of_thought/demo.py) |
| 28 | **Tree of Thoughts** | [点击进入 (HTML)](file:///D:/Learning/transformer_math_guide/28_tree_of_thoughts/visualization.html) | [查看说明 (MD)](file:///D:/Learning/transformer_math_guide/28_tree_of_thoughts/README.md) | [源码 (Python)](file:///D:/Learning/transformer_math_guide/28_tree_of_thoughts/demo.py) |
| 29 | **ReAct** | [点击进入 (HTML)](file:///D:/Learning/transformer_math_guide/29_react/visualization.html) | [查看说明 (MD)](file:///D:/Learning/transformer_math_guide/29_react/README.md) | [源码 (Python)](file:///D:/Learning/transformer_math_guide/29_react/demo.py) |
| 30 | **DPO** | [点击进入 (HTML)](file:///D:/Learning/transformer_math_guide/30_dpo/visualization.html) | [查看说明 (MD)](file:///D:/Learning/transformer_math_guide/30_dpo/README.md) | [源码 (Python)](file:///D:/Learning/transformer_math_guide/30_dpo/demo.py) |
| 31 | **ORPO** | [点击进入 (HTML)](file:///D:/Learning/transformer_math_guide/31_orpo/visualization.html) | [查看说明 (MD)](file:///D:/Learning/transformer_math_guide/31_orpo/README.md) | [源码 (Python)](file:///D:/Learning/transformer_math_guide/31_orpo/demo.py) |
| 32 | **GRPO** | [点击进入 (HTML)](file:///D:/Learning/transformer_math_guide/32_grpo/visualization.html) | [查看说明 (MD)](file:///D:/Learning/transformer_math_guide/32_grpo/README.md) | [源码 (Python)](file:///D:/Learning/transformer_math_guide/32_grpo/demo.py) |
| 33 | **Mixture of Experts** | [点击进入 (HTML)](file:///D:/Learning/transformer_math_guide/33_mixture_of_experts/visualization.html) | [查看说明 (MD)](file:///D:/Learning/transformer_math_guide/33_mixture_of_experts/README.md) | [源码 (Python)](file:///D:/Learning/transformer_math_guide/33_mixture_of_experts/demo.py) |
| 34 | **DeepSeekMoE** | [点击进入 (HTML)](file:///D:/Learning/transformer_math_guide/34_deepseek_moe/visualization.html) | [查看说明 (MD)](file:///D:/Learning/transformer_math_guide/34_deepseek_moe/README.md) | [源码 (Python)](file:///D:/Learning/transformer_math_guide/34_deepseek_moe/demo.py) |
| 35 | **KV Cache Compression** | [点击进入 (HTML)](file:///D:/Learning/transformer_math_guide/35_kv_cache_optimization/visualization.html) | [查看说明 (MD)](file:///D:/Learning/transformer_math_guide/35_kv_cache_optimization/README.md) | [源码 (Python)](file:///D:/Learning/transformer_math_guide/35_kv_cache_optimization/demo.py) |
| 36 | **Test-time Scaling** | [点击进入 (HTML)](file:///D:/Learning/transformer_math_guide/36_test_time_scaling/visualization.html) | [查看说明 (MD)](file:///D:/Learning/transformer_math_guide/36_test_time_scaling/README.md) | [源码 (Python)](file:///D:/Learning/transformer_math_guide/36_test_time_scaling/demo.py) |
| 37 | **Muon Optimizer** | [点击进入 (HTML)](file:///D:/Learning/transformer_math_guide/37_muon_optimizer/visualization.html) | [查看说明 (MD)](file:///D:/Learning/transformer_math_guide/37_muon_optimizer/README.md) | [源码 (Python)](file:///D:/Learning/transformer_math_guide/37_muon_optimizer/demo.py) |

## 运行与学习方法

### 1. 本地建立虚拟环境并安装 PyTorch
推荐在项目根目录下通过 Python 虚拟环境安装 PyTorch：

```powershell
cd D:\Learning\transformer_math_guide
python -m venv .venv
.\.venv\Scripts\activate
pip install torch
```

### 2. 运行示例源码
每个主题的源码都是一个独立可运行的数学原理验证脚本。例如，要运行第 20 章旋转位置嵌入 (RoPE) 的 PyTorch 实现：

```powershell
python .\20_rope\demo.py
```

### 3. 打开交互式网页进行可视化学习
在浏览器中直接双击打开任意章节的 `visualization.html` 网页文件，即可在左侧阅读排版精美的数学理论、在右侧通过调节各种参数滑块实时观察矩阵变化、向量空间旋转等动画及计算结果。
