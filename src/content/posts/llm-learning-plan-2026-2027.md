---
title: "2026—2027 年 LLM 学习规划：从 Transformer 到推理引擎与 AI Infra"
published: 2026-12-09
description: "以每周 15 小时、20 周约 300 小时为预算，从手写 Transformer、KV Cache 和 vLLM 走向推理引擎，用 LoRA、SFT 与科研 Agent 补齐实践，沉淀两个可验证的核心项目。"
tags: ["LLM", "学习规划", "推理部署", "AI Infra"]
category: "规划"
lang: "zh-CN"
pinned: true
draft: false
---

过去一段时间，我的学习主要围绕 C++、模型部署和已有的晶体 GNN 科研展开。重新梳理目标后，我决定把近期的重心转向 **LLM 模型理解与推理系统**，用现有的数学、Python 和 PyTorch 基础，逐步建立从模型到服务的实践能力。

这篇文章整理自《LLM学习规划_2026-2027.pdf》，面向自己的 2028 届求职准备。第一轮按 **20 周、每周约 15 小时、总计约 300 小时**安排，最终只维护两个核心项目：`Mini-LLM-Engine` 和 `Research-Agent`。

此前的 [AI 推理部署与求职规划](../future-plan-2026-2027/) 保留为路线调整的记录。近期执行以本文为准：C++、ONNX Runtime、TensorRT 和传统视觉模型部署暂缓；后续明确走底层引擎或算子优化方向时，再补 C++ / CUDA。

> 这是一份待执行的计划，文中的项目版本和验收项都是目标。阶段进度以独立实现、实验结果和可复现文档为依据，不能用“看过源码”代替完成。

## 一、先确定主线，再决定学习哪些工具

整份规划分为三个部分：

- **共同基础：** Transformer → Hugging Face Transformers / Qwen。
- **核心主线：** KV Cache → vLLM → Nano-vLLM → DeepSeek MLA / MoE → DeepInfer（进阶）。
- **就业辅助：** LoRA / SFT → RAG / Agent → Research-Agent。

模型基础帮助我解释推理过程，推理项目提供系统实践，微调和 Agent 则把这些能力放进具体的科研任务中。每引入一项技术，都要能回答：它将解决当前项目中的哪个问题？

| 方向 | 建议投入 | 主要目标 |
| --- | ---: | --- |
| LLM 基础与模型架构 | 20% | 理解并实现模型关键模块 |
| LLM 推理引擎与部署 | 40% | 建立缓存、调度、服务和性能分析能力 |
| 模型微调与后训练 | 15% | 跑通一次有独立评估的微调实验 |
| RAG 与 Agent | 15% | 完成能解决具体科研问题的应用 |
| 算法题、面试及总结 | 10% | 持续复习，并把项目讲清楚 |

这些比例用于控制长期投入，具体到某一周，可以围绕当前阶段集中学习。

## 二、20 周的阶段总览

| 阶段 | 周次 | 时间预算 | 核心内容 | 验收产出 |
| --- | --- | ---: | --- | --- |
| A | 第 1—3 周 | 45 小时 | Transformer、LLM 基础 | 手写小型语言模型 |
| B | 第 4—6 周 | 45 小时 | KV Cache、vLLM、服务部署 | 推理服务与性能报告 |
| C | 第 7—8 周 | 30 小时 | LoRA、SFT | 完整微调与评估实验 |
| D | 第 9—10 周 | 30 小时 | RAG、Agent | 科研智能体 MVP |
| E | 第 11—16 周 | 90 小时 | Nano-vLLM、推理引擎 | 调度、批处理与缓存管理 |
| F | 第 17—20 周 | 60 小时 | DeepSeek、MLA、MoE | 架构与性能实验，按时间选做 |
| G | 长期进阶 | 不计入前 20 周 | Triton、DeepInfer、AI Infra | 一个明确的系统或算子优化方向 |

**前 10 周要形成可展示成果，第 6 周即可开始尝试投递日常实习。** 不必等所有拓展内容学完，才接受真实岗位的反馈。

这里采用相对周次，便于随科研任务调整。GPU 型号、显存和实际可用时间还没有确定，实验规模与周期应据此修改。

## 三、阶段 A：把 Transformer 写出来

**第 1—3 周，45 小时；必须完成。**

已有数学和 PyTorch 基础，因此从模型实现切入，遇到缺口再补相应理论。这个阶段的目标是训练一个小型 Decoder-only 语言模型，并解释它如何从文本走到下一个 Token 的预测。

### 需要掌握的内容

| 模块 | 最低要求 |
| --- | --- |
| Tokenizer、Embedding | 解释文本、Token ID 与向量的关系 |
| Self-Attention、Multi-Head Attention | 推导公式，独立实现，分析张量维度 |
| Causal Mask、Transformer Decoder | 解释因果约束，搭建 Decoder-only 模型 |
| RoPE、RMSNorm、SwiGLU | 理解现代 LLM 的位置编码、归一化和前馈网络 |
| Cross Entropy、训练循环 | 解释语言模型目标、标签对齐和梯度更新 |
| 自回归生成、GQA | 手写生成循环，理解 KV Head 共享 |

Attention 是整个阶段的核心：

$$
\operatorname{Attention}(Q,K,V)
=\operatorname{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right)V.
$$

学习时要同时追踪每一步的形状、计算量和中间张量占用。后续讨论推理瓶颈时，这些分析会直接用到。

### 源码与实践

第一份参考是 [karpathy/nanoGPT](https://github.com/karpathy/nanoGPT)，重点读 `model.py`、`train.py`、`sample.py` 和 `data/shakespeare_char/`。沿着数据预处理、模型、训练、生成的顺序走通，再对照 Transformers 中的 Qwen3 实现，理解早期 GPT 与现代 LLM 的结构差异。

此时创建 `Mini-LLM-Engine` 仓库，先放入 `models/`、`tokenizer/`、`train.py`、`generate.py`、`tests/` 和 `README.md`。训练使用小规模文本数据，控制模型规模与运行成本。

### 验收清单

- [ ] 独立编写 Attention 和 Transformer Block。
- [ ] 完成训练循环与自回归生成循环。
- [ ] 解释各层输入输出的张量维度。
- [ ] 验证因果 Mask、Loss 与生成过程的基本正确性。
- [ ] 根据 README 重现一次小规模训练和生成。

AI 可以辅助解释和排错，但验收时应能脱离完整代码生成，自己写出核心模块。BERT、Encoder-Decoder、BPE 训练算法先了解；完整 GPT-2 预训练不纳入本阶段。

## 四、阶段 B：从生成循环走向推理服务

**第 4—6 周，45 小时；必须完成。**

这一阶段围绕两个问题展开：生成时哪些计算可以复用？请求增多后，服务如何组织计算和缓存？

### 先理解推理过程与 KV Cache

需要掌握 Prefill / Decode、KV Cache、Greedy / Temperature / Top-K / Top-P 采样，以及 FP32、FP16、BF16 的区别。接着学习静态 Batch、Continuous Batching 和分页式缓存管理思想。

对于普通 MHA / GQA，在等长序列的简化条件下，KV Cache 的理论占用约为：

$$
M_{\mathrm{KV}} \approx 2\times B\times L\times T\times H_{\mathrm{KV}}\times D_{\mathrm{head}}\times S.
$$

其中，$B$ 是批量大小，$L$ 是层数，$T$ 是缓存的序列长度，$H_{\mathrm{KV}}$ 是 KV Head 数，$D_{\mathrm{head}}$ 是头维度，$S$ 是每个元素的字节数；前面的 $2$ 对应 K 和 V。实际分配还受缓存布局、块大小与预留策略等因素影响，MLA 需要按其缓存结构单独分析。

### 再使用 vLLM 建立工程基线

以 [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) 作为小模型实验载体，先把部署、配置和测试做清楚。基准测试参考 [vLLM Benchmark 文档](https://docs.vllm.ai/en/latest/benchmarking/)，本阶段不要求通读 vLLM 源码。

在项目中加入自定义生成循环、KV Cache、推理服务与 Benchmark。学习 FastAPI 的 HTTP 接口和流式响应，支持并发请求，并用 Docker 记录基本部署环境。

| 对照实验 | 观察内容 |
| --- | --- |
| 自定义实现中关闭 / 开启 KV Cache | 数值正确性与生成速度 |
| 不同输入、输出长度 | Prefill 与 Decode 的耗时变化 |
| 不同 Batch Size、请求并发数 | 吞吐、等待时间、P95 延迟 |
| Transformers 与 vLLM | TTFT、TPOT、吞吐量、显存占用 |

TTFT 表示首个 Token 的等待时间，TPOT 表示后续每个输出 Token 的平均耗时。报告中还要区分请求吞吐与输出 Token 吞吐，并说明是否包含排队和网络时间。

每组对照固定模型与权重版本、精度、硬件、输入输出长度、采样配置、预热方式和请求负载。Qwen 的思考模式与 Chat Template 也要保持一致，避免把生成行为差异误当成引擎性能差异。

### 验收清单

- [ ] 独立实现并验证 KV Cache。
- [ ] 部署支持流式生成、并发请求的推理服务。
- [ ] 保留可复现的测试脚本和原始结果。
- [ ] 用数据解释至少一个速度或显存变化现象。

INT4 / INT8 量化、推测解码、多 GPU 推理，以及 SGLang、llama.cpp 的深入学习暂缓。第 6 周完成后，用已有服务和性能报告尝试投递。

## 五、阶段 C：完成一次有评估的微调

**第 7—8 周，30 小时；基础实验必须完成。**

原规划参考的六份招聘 JD 中，多份涉及训练、微调和后训练，因此保留一次完整实践。重点是数据、训练与评估的全过程，强化学习专项研究放到岗位需求明确之后。

### 学习范围

- 理解 Pretraining 与 Post-training 的区别。
- 构建并清洗指令数据，划分训练、验证、测试集。
- 理解 SFT、Chat Template 和 Loss Mask。
- 理解 LoRA 原理，手写一个 `LoRALinear`。
- 了解 QLoRA、DPO、GRPO，暂不要求全部实战。

LoRA 的权重更新可写成：

$$
W'=W_0+\frac{\alpha}{r}BA.
$$

需要解释低秩矩阵的维度、可训练参数量、梯度更新和权重合并。实现时以 [Hugging Face PEFT](https://huggingface.co/docs/peft/index) 为主要参考，训练流程使用 [TRL 的 SFTTrainer](https://huggingface.co/docs/trl/sft_trainer)。LlamaFactory 可作为后续集成框架拓展。

### 任务要足够具体

选择小型 Qwen 模型，围绕材料属性的结构化信息提取等可量化任务开展实验。提前确定输出字段与评价规则，再比较原始模型和微调模型。

实验报告记录数据来源与划分、训练参数、Loss、显存、独立测试集表现，以及典型失败案例。根据任务选择字段准确率、F1 或结构化输出有效率，避免只展示几条成功回答。

### 验收清单

- [ ] 跑通一次 SFT / LoRA 实验。
- [ ] 解释有效监督位置与数据格式。
- [ ] 在独立测试集上比较微调前后的结果。
- [ ] 记录失败案例，并将实验纳入后续 Research-Agent 项目。

PPO、RLHF、Reward Model、DPO / GRPO 实战、蒸馏和 Model Merge 暂列拓展项。

## 六、阶段 D：做一个服务科研问题的 Agent

**第 9—10 周，30 小时；完成应用 MVP。**

应用项目要承接自己的数学、材料科学和 GNN 积累。第一版 `Research-Agent` 控制在三个功能：论文 RAG、数学计算工具、带来源引用的回答。

### 核心知识与工具

需要理解 Embedding、向量相似度、文档切分、检索、上下文构建和生成；同时掌握 Tool Calling、JSON Schema、结构化输出、Agent Loop 与状态管理。

工作流使用 [LangGraph](https://docs.langchain.com/oss/python/langgraph/overview)，重点看状态、节点、条件路由和工具执行。向量检索先用 FAISS，围绕固定问题完善流程。

已有 GNN 模型方便封装时，再接入材料属性预测接口；阶段 C 的微调结果也逐步并入。第一版不专门开发复杂前端。

### 怎么判断项目是否有效

| 维度 | 验收方式 |
| --- | --- |
| 流程完整性 | 在固定科研问题上稳定执行检索、工具和回答流程 |
| 检索质量 | 准备测试问题与相关文档，记录命中情况 |
| 回答与引用 | 核对答案是否得到引用内容支持，来源能否追溯 |
| 工具调用 | 统计成功率，测试失败、超时与重试处理 |

MCP、Skill、多智能体、长期记忆、复杂规划、GraphRAG、混合检索和 Rerank 留到后续。若重点投递 Agent 岗位，再按具体 JD 提前补充相关内容。

第 10 周结束时，应已有推理服务、微调实验和科研 Agent MVP，可以扩大实习投递范围。

## 七、阶段 E：实现自己的简化推理引擎

**第 11—16 周，90 小时；旗舰项目的核心阶段。**

参考 [GeeeekExplorer/nano-vllm](https://github.com/GeeeekExplorer/nano-vllm)，沿着请求进入、调度、模型执行、缓存分配、生成与释放的链路阅读源码。理解后在自己的项目中实现关键模块，并用测试验证。

### 源码阅读重点

| 模块 | 要回答的问题 | 优先级 |
| --- | --- | --- |
| Sequence、Model Runner | 请求如何表示？模型怎样执行？ | 必须 |
| Scheduler、Continuous Batching | 每轮选哪些请求？怎样组织计算？ | 必须 |
| KV Cache、Block Manager | 缓存块如何分配、复用、释放？ | 必须 |
| Sampler、Prefix Caching | 怎样采样？怎样复用公共前缀？ | 按进度补充 |
| CUDA Graph、Tensor Parallelism | 怎样减少执行开销、组织多 GPU 计算？ | 后续拓展 |

### 六周拆成三个两周任务

| 子阶段 | 实现目标 |
| --- | --- |
| E1：第 11—12 周 | 单请求推理、Sequence、请求队列、静态 Batch |
| E2：第 13—14 周 | Scheduler、简化 Continuous Batching |
| E3：第 15—16 周 | 缓存块管理、正确性与压力测试、性能对照 |

第一版先保证请求状态、调度行为和缓存生命周期正确，再适配 GPU 算子。**写出分页式缓存管理器，并不等于实现了高性能 PagedAttention 算子。** 项目文档要说明已经实现的能力和仍然简化的部分。

### 必须保留的实验

| 对照 | 主要指标 |
| --- | --- |
| 单请求与 Batch | 吞吐量 |
| Static 与 Continuous Batching | 吞吐、P95 延迟 |
| 不同调度策略 | 等待时间、公平性 |
| 不同序列长度 | 显存、延迟 |
| 缓存分配与释放 | 利用率、正确性、是否泄漏 |
| 自己的引擎与 vLLM | 性能差距及原因 |

对比 vLLM 的意义是找到差距来自哪里，实验结果不预设加速结论。CUDA Graph、Tensor Parallelism、Chunked Prefill、推测解码、Prefix Caching 与 KV Cache 量化，均可在主流程稳定后扩展。

## 八、阶段 F：用 MLA 和 MoE 深入模型架构

**第 17—20 周，60 小时；按时间重点选做。**

有了 Transformer 和推理引擎基础，再研究 DeepSeek 架构。主要参考 [DeepSeek-V3](https://github.com/deepseek-ai/DeepSeek-V3) 的推理代码，重点看 `inference/model.py` 和生成流程；算子、权重转换和分片作为拓展。

### 从 MHA、MQA、GQA 到 MLA

| 架构 | 关键思想 | 学习要求 |
| --- | --- | --- |
| MHA | 每个头有独立的 K、V | 独立实现 |
| MQA | 多个 Query Head 共享一组 K、V | 理解并实现 |
| GQA | 每组 Query Head 共享 K、V | 独立实现 |
| MLA | 用低维潜在表示压缩 KV 缓存 | 理解并做简化实现 |

在说明清楚模型配置和缓存方式的前提下，比较缓存占用、Prefill / Decode 开销以及上下文长度的影响。利用线性代数基础追踪低秩投影、维度变化和缓存结构。

### 实现一个小型 MoE

围绕“Token → Router → Top-K 专家 → 专家计算 → 加权融合”实现简化模型，理解共享专家、负载均衡、总参数与激活参数的区别，以及 Expert Parallelism 的基本思想。

与 Dense FFN 对照时，同时记录参数量、激活计算量、专家负载和真实运行时间。理论 FLOPs 减少能否转化成加速，需要实际测量。

### 阅读 DeepSeek-R1

通过 [DeepSeek-R1 技术报告与官方仓库](https://github.com/deepseek-ai/DeepSeek-R1) 理解强化学习、后训练和蒸馏。条件允许时，可用 DeepSeek-R1-Distill-Qwen-1.5B 做小型数学推理实验。

需要区分模型家族：这个蒸馏模型基于 Qwen 的 Dense 架构，不能用它来验证完整 DeepSeek-V3 的 MLA 和 MoE。

阶段产出是在 `Mini-LLM-Engine` 中增加 Attention / MoE 模块及对照实验，并整理一篇《从 MHA、GQA 到 MLA：大语言模型 Attention 架构与 KV Cache 优化分析》。这些模块可以独立实验，不要求直接兼容现有 Qwen 权重。

## 九、阶段 G：长期走向高性能 AI Infra

这一阶段不计入前 20 周，也不作为早期实习投递的条件。先确认自己能解释完整推理过程、实现过 Scheduler 与缓存管理、会使用 PyTorch Profiler，并掌握基本 GPU 并行和内存层次知识，再选择专项。

| 项目或方向 | 学习内容 | 安排 |
| --- | --- | --- |
| Triton | GPU 算子编程 | 优先 |
| FlashAttention | Attention 的 IO 优化 | 优先 |
| DeepInfer | 大规模推理系统与模型执行 | 重点阅读 |
| DeepGEMM | 低精度矩阵乘法 | 专项 |
| FlashMLA | MLA 高性能算子 | 专项 |
| DeepEP | MoE 专家通信 | 后期 |
| SGLang | 调度与缓存 | 对照研究 |

[DeepInfer 官方仓库](https://github.com/deepseek-ai/DeepInfer) 是长期的系统研究对象。可以围绕模型执行、异步调度、CPU / GPU 执行重叠、专家并行和分布式推理，选择一个有公开实现的模块研究，再把设计思想迁移到自己的项目。

官方资料说明，部分 KV Cache 管理和负载均衡实现与内部基础设施紧密耦合，尚未完整开源，因此阅读时要区分公开代码与架构描述。相关边界见 [DeepInfer 部署问答](https://github.com/deepseek-ai/DeepInfer/blob/main/doc/inference_deployment_qa.md)。

硬件不足时先做源码阅读、CPU 调度测试和小型算法复现，等合适 GPU 可用后再补性能实验。底层引擎或算子开发需要的 C++ / CUDA，也在这一阶段按任务重新加入。

## 十、最终只维护两个核心项目

### 项目一：Mini-LLM-Engine

这是旗舰项目，约占**项目开发时间的 70%**。围绕同一个仓库持续迭代，从小模型走向推理系统与性能分析。

| 目标版本 | 核心交付 |
| --- | --- |
| v0.1 | 手写 Transformer 与训练循环 |
| v0.2 | 自回归推理与 KV Cache |
| v0.3 | vLLM 服务部署与 Benchmark |
| v0.4 | Scheduler 与 Batch 推理 |
| v0.5 | Continuous Batching 与缓存管理 |
| v0.6 | MLA、MoE 专项实验，选做 |
| v1.0 | 完整测试、文档与性能分析 |
| v2.0 | Triton、DeepInfer 相关优化，长期进阶 |

目录随项目发展逐步扩充：

```text
Mini-LLM-Engine/
├── models/
├── tokenizer/
├── engine/
│   ├── llm_engine.py
│   ├── model_runner.py
│   ├── scheduler.py
│   ├── sequence.py
│   ├── block_manager.py
│   └── sampler.py
├── serving/
├── benchmark/
├── tests/
├── experiments/
├── docs/
├── train.py
├── generate.py
└── README.md
```

### 项目二：Research-Agent

这是应用与求职辅助项目，约占**项目开发时间的 30%**。把科研积累变成有明确任务、引用与评估的应用。

| 目标版本 | 核心交付 |
| --- | --- |
| v0.1 | 科研论文 RAG |
| v0.2 | 工具调用与数学计算 |
| v0.3 | GNN 预测接口，可选 |
| v0.4 | 领域 LoRA 微调实验 |
| v0.5 | Agent 工作流与评测 |
| v1.0 | 服务部署与文档 |
| 后续 | MCP、Skill、多智能体 |

版本号用于组织交付，允许按依赖调整顺序。例如微调实验先在阶段 C 完成，后续再整合进 Agent。

两个项目最终通过推理服务连接：

```mermaid
flowchart TD
    A[科研问题] --> B[Research-Agent]
    B --> C[论文 RAG 与工具调用]
    B --> D[LLM API]
    D --> E[Mini-LLM-Engine]
    E --> F[Scheduler / KV Cache / Model Runner]
    F --> G[Transformer / Qwen]
```

上层应用提供真实需求，底层引擎承接模型执行。每个项目都要保留独立的正确性、评估和复现说明。

## 十一、时间不足时，按什么顺序删减

| 优先级 | 内容 | 完成标准 |
| --- | --- | --- |
| 必须保留 | Python / PyTorch、Transformer、Hugging Face / Qwen、KV Cache | 能独立实现并解释核心模块 |
| 推理主线必须保留 | vLLM、Nano-vLLM、服务化、Benchmark | 有调度、缓存和性能实验 |
| 就业辅助必须保留 | LoRA / SFT、RAG / Agent / Tool Calling | 各有一个完整实验或应用 |
| 日常工程必须保留 | Git、Linux、测试 | 项目可复现、问题可定位 |
| 推荐 | Docker、MLA、MoE、DeepSeek-V3 / R1 | 按项目需要逐步补充 |
| 拓展 | MCP、Skill、DPO / GRPO | 先了解，按岗位要求深入 |
| 长期进阶 | Triton、DeepInfer、DeepGEMM、DeepEP、FlashMLA | 选择单一专项推进 |
| 近期暂缓 | C++、ONNX Runtime、TensorRT、多 GPU 分布式训练、多模态、扩散模型 | 不占用本轮核心时间 |

科研任务增加时，先移出 G 阶段，再把 F 缩减为理论阅读和一个专项实验。保住 A、B、E 的核心成果，C、D 各完成一个可以演示、可以评估的最小版本。

进入下一阶段的条件是能解释、实现并验证当前核心模块。拓展清单不作为阶段结束的门槛，也不为了尝试新框架反复重启项目。

## 十二、每周安排与求职里程碑

### 每周约 15 小时

| 学习内容 | 每周时间 |
| --- | ---: |
| 项目代码实现 | 6 小时 |
| 开源源码阅读 | 3 小时 |
| 理论与技术论文 | 2 小时 |
| 数据结构与算法题 | 1.5 小时 |
| 实验、测试与博客 | 1.5 小时 |
| 招聘信息与面试准备 | 1 小时 |
| **合计** | **15 小时** |

每周围绕一个具体问题完成“理论学习 → 源码阅读 → 独立实现 → 实验验证 → 技术总结”。优先交付一个能运行、能解释的改动。

### 求职节点

| 节点 | 可展示成果与动作 |
| --- | --- |
| 第 3 周 | 独立实现小型语言模型 |
| 第 6 周 | 推理服务与性能报告；开始尝试投递 |
| 第 8 周 | 完整微调与评估实验 |
| 第 10 周 | 科研 Agent MVP；扩大投递 |
| 第 16 周 | 推理引擎专项项目 |
| 第 20 周 | 模型架构与性能实验，按时间选做 |
| 后续 | 深入 AI Infra，尝试开源贡献 |

### 每周复盘模板

```markdown
## 周复盘（YYYY-MM-DD）

### 本周解决的问题
- 核心问题：
- 独立实现的模块：
- 能解释的原理：

### 可验证的产出
- Git commit / PR：
- 测试命令与结果：
- 实验环境与原始数据：
- 博客或技术笔记：

### 失败与限制
- 未通过的测试：
- 性能现象与排查：
- 尚未验证的结论：

### 下周最重要的 1—3 件事
1.
2.
3.
```

## 十三、现在就从第一个小模型开始

开源项目的学习顺序暂定为：

```text
nanoGPT → Transformers → vLLM → PEFT / TRL → LangGraph
        → Nano-vLLM → DeepSeek-V3 / DeepSeek-R1
        → Triton → DeepInfer
```

当前第一步是完成 nanoGPT 对应的小型语言模型：准备数据、手写 Transformer、训练并生成文本。之后进入 Qwen、KV Cache 和 vLLM，每一步都带着明确的问题与验收项。

等第一轮完成，希望自己能独立回答：模型怎样生成 Token，缓存和调度怎样影响性能，微调是否改善了任务表现，Agent 的回答有什么证据，以及一个性能瓶颈是怎样被定位和验证的。

> **规划依据与适用范围：** 本文以原 PDF、前序学习背景及其中提到的六份招聘 JD 为依据。JD 样本不代表完整就业市场，也不能据此保证求职结果。博文化整理时核对了文中主要项目与文档入口；实际环境、版本兼容性和硬件支持，仍需在各阶段执行时验证。
