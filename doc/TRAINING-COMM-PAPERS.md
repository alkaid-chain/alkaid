# 分布式训练通讯优化文献报告（Alkaid 训练上链用）

2027-01-01 搜刮核对。每篇标题/作者/年份/arXiv 号均经检索核对；标注 [peer] = 同行评审会议/期刊，[pre] = arXiv preprint / 技术报告，[sys] = 系统/项目文档（非论文）。数字均注明条件，不可跨条件直接比。

**一句话结论**：通讯问题在文献里已被基本打穿——低频同步（DiLoCo 系）降频次 500×，梯度压缩（量化/稀疏/低秩）降单次体积 30–600×，两者叠加（SparseLoCo/Streaming DiLoCo）可达 400× 以上且质量不输同步训练。Alkaid 训练的真难点不在通讯量，而在**压缩有损与逐比特验证的结合方式**（见末节）。

---

## 1. 低频同步 / 本地 SGD

机制：各 worker 本地跑 H 步，只同步权重差（伪梯度），通讯频次降 H 倍。

| 论文 | 出处 | 机制 | 关键数字（条件） | 对 Alkaid |
|---|---|---|---|---|
| Communication-Efficient Learning of Deep Networks from Decentralized Data（FedAvg, McMahan et al.） | AISTATS 2017 [peer], arXiv:1602.05629 | 本地多 epoch SGD + 服务器平均权重 | 通讯轮次比同步 SGD 少 10–100×（5 架构 4 数据集） | 源头。证明「多算少说」成立 |
| Adaptive Federated Optimization（FedOpt, Reddi et al.） | ICLR 2021 [peer], arXiv:2003.00295 | 内层本地优化器 + 外层服务器优化器（伪梯度喂 Adam/Yogi/Nesterov） | 自适应外层显著优于 FedAvg（7 个联邦任务） | DiLoCo 的直接框架；外层优化器是可调旋钮 |
| DiLoCo: Distributed Low-Communication Training of Language Models（Douillard et al., DeepMind） | 2023 [pre], arXiv:2311.08105 | 内层 AdamW 本地 500 步，外层 Nesterov 动量同步伪梯度 | 8 worker、C4：效果不输全同步，通讯少 **500×** | 核心锚点。H=500 时通讯可忽略 |
| OpenDiLoCo（Jaghouar et al., Prime Intellect） | 2024 [pre], arXiv:2407.07852 | DiLoCo 开源复现 + Hivemind DHT 去中心协调 | 跨两洲三国家训 1.1B，利用率 90–95%；原工作 3× 规模 | 证明公网真能跑；Hivemind 可借鉴协调层 |
| Streaming DiLoCo with Overlapping Communication（Douillard et al., DeepMind） | 2025 [pre], arXiv:2501.18512 | 分片轮流同步（降峰值带宽）+ 通讯与计算重叠 + 伪梯度 FP4 量化 | 1B 模型 Dolma：总比特少 **400×**、峰值带宽降 8×、质量略优于数据并行 | 三招全可抄：分片同步对矿工掉线也友好 |
| SparseLoCo: Overcoming the Communication-Performance Tradeoff in LLM Pretraining（Sarfi et al.） | 2025 [pre], arXiv:2508.15706 | DiLoCo + top-k 稀疏（97–99%）+ 2-bit 量化 + 误差反馈替代外层动量 | 512M/10B token/8 worker/H=15：3.12% 密度每同步 17.2MB，loss 2.70 优于 DiLoCo 2.76（512MB/同步）；178M–2B 与 MoE 均成立 | 当前 Pareto 前沿。低频×压缩叠加的范本 |

## 2. 流水线 / 模型并行去中心化

机制：按层切模型，矿工各持一块，传激活/梯度。与 Alkaid 推理分片同构。

| 论文 | 出处 | 机制 | 关键数字 | 对 Alkaid |
|---|---|---|---|---|
| SWARM Parallelism（Ryabinin, Dettmers et al.） | ICML 2023 [peer], arXiv:2301.11913 | 随机临时流水线 + 故障自适应重平衡 + 8-bit 激活压缩；平方-立方律：模型越大通讯相对越便宜 | <200Mb/s 可抢占 T4 训 1B 共享参数（≈13B 未共享）；重平衡达最优吞吐 95.8% | 流水线训练在公网成立的实证；重平衡算法可抄 |
| Petals: Collaborative Inference and Fine-tuning of Large Models（Borzunov et al.） | NeurIPS 2022 workshop [peer], arXiv:2209.01188 | 服务器各持层块成链，客户端做参数高效微调（adapter/LoRA/prompt），服务器只做反向传梯度不更新 | BLOOM-176B 消费级 GPU ≈1 step/s；12 服务器 100Mbit/s+100ms 延迟，8 客户端并发仅慢 ~20% | **LoRA 档的直接先例**：基座冻结分片 + 适配器在客户端训。注意它假设服务器可信，恶意服务器问题只提了 pledge/hash 设想未解决——正是 Alkaid 验证要补的 |
| Moshpit SGD（Ryabinin et al.） | NeurIPS 2021 [peer], arXiv:2103.03239 | 去中心迭代平均协议，指数收敛到全局平均，不依赖拓扑 | ResNet-50/ImageNet 比 gossip 快 1.3×；ALBERT-large 可抢占节点快 1.5× | 无参数服务器的平均协议，Hivemind 底层 |
| Hivemind（Learning@home） | 2020 [sys] | DHT 元数据 + Moshpit 平均 + 去中心 MoE，PyTorch 库 | Petals/OpenDiLoCo 均建于其上 | 协调层现成件，不用自研 DHT |

## 3. 梯度压缩

### 3.1 量化
| 论文 | 出处 | 机制 | 关键数字 |
|---|---|---|---|
| QSGD（Alistarh et al.） | NeurIPS 2017 [peer], arXiv:1610.02132 | 随机量化 + Elias 编码，无偏，比特-方差权衡有信息论下界 | 16 GPU ResNet-152/ImageNet 快 1.8× |
| signSGD with Majority Vote（Bernstein et al.） | ICLR 2019 [peer], arXiv:1810.05291 | 只传梯度符号，服务器多数投票 | 通讯少 32×；**抗拜占庭：容忍 <50% 恶意 worker**（见 §6） |
| 1-bit Adam（Tang et al., Microsoft） | ICML 2021 [peer], arXiv:2102.02888 | Adam 方差预热后冻结作预条件，之后 1-bit 压缩动量 SGD | 通讯体积降至多 5×；256 GPU BERT-Large 吞吐 3.3× |

### 3.2 稀疏化
| Deep Gradient Compression（Lin, Han et al.） | ICLR 2018 [peer], arXiv:1712.01887 | 只传 top 0.1% 大梯度，其余本地累积 + 动量修正/裁剪/masking/warm-up | 压缩 270–600× 不掉精度（CIFAR/ImageNet/PTB/LibriSpeech）；ResNet-50 梯度 97MB→0.35MB |

### 3.3 低秩
| PowerSGD（Vogels et al.） | NeurIPS 2019 [peer], arXiv:1905.13727 | 梯度矩阵低秩分解（幂迭代+warm start），线性压缩可 all-reduce + 误差反馈 | 压缩 >120×，ResNet-18 rank-2 达 94.4%（SGD 94.3%），总训练时间 -24%（16 worker 10Gbit/s） |
| GaLore（Zhao et al.） | ICML 2024 oral [peer], arXiv:2403.03507 | 梯度投影到低秩子空间再优化（省优化器状态内存，非通讯） | 优化器内存 -65.5%，7B 可在 24GB 消费卡预训练 | 

GaLore 本身是内存优化，但低秩梯度结构对通讯同理可用；矿工内存小也直接受益。

### 3.4 误差反馈
| EF21（Richtárik et al.） | NeurIPS 2021 [peer], arXiv:2106.05203 | 压缩「梯度与状态之差」而非梯度本身，修正旧 EF 理论缺陷 | 非凸 O(1/T) 收敛（旧界 O(1/T^2/3)），异构数据成立 |

误差反馈是所有有损压缩的标配：丢掉的信息本地记账，下轮补传。**注意它引入矿工本地状态，验证时必须一并承诺**（见末节）。

## 4. 通讯下界 / 理论

| 论文 | 出处 | 结论 |
|---|---|---|
| Local SGD with Periodic Averaging: Tighter Analysis（Haddadpour et al.） | NeurIPS 2019 [peer] | PL 条件下 O((pT)^{1/3}) 轮通讯即可线性加速——本地步数可以很多 |
| Towards Optimal Communication Complexity in Distributed Non-Convex Optimization（Patel, Wang, Woodworth et al.） | NeurIPS 2022 [peer] | 间歇通讯下界：异构性 ζ 决定本地步数上限；算法在多数设定最优/近最优 |

要点：下界说的是**轮次**而非比特；数据异构（矿工数据分布不同）是本地步数不能无限大的根本原因。Alkaid 若由买家统一分发数据分片（同分布），异构项小，H 可以取大。

## 5. 去中心化训练实证

| 项目 | 出处 | 规模与数字 |
|---|---|---|
| INTELLECT-1（Prime Intellect） | 2024 [pre], arXiv:2412.01152 | 10B 模型 1T token，至多 14 节点/3 洲/30 个独立算力方动态进出，利用率 83–96%，MFU 36.2–41.4%；DiLoCo + int8 all-reduce 通讯降 400×；节点间带宽 500Mb–4Gb/s |
| INTELLECT-2（Prime Intellect） | 2025 [pre], arXiv:2505.07291 | 32B 全异步去中心 RL，TOPLOC 验证不可信推理 worker 的 rollout，Shardcast 广播权重；训练节点可信、推理 worker 不可信的分工 |
| Nous Psyche / DisTrO | 2025 [sys]，DeMo 论文 arXiv:2411.19870 | DCT 频域 top-k 动量压缩 + 1-bit 符号量化 + 通讯重叠，Solana 合约协调+见证者；官方称通讯降数个量级。**注意：其训练正确性验证是公开承认的未解问题，见证只证参与不证算对** |

## 6. 与可验证计算结合

| 论文 | 出处 | 机制 | 对 Alkaid |
|---|---|---|---|
| Proof-of-Learning: Definitions and Practice（Jia et al.） | IEEE S&P 2021 [peer], arXiv:2103.05633 | 记录 SGD 轨迹（batch 顺序+中间更新），伪造证明所需算力 ≥ 真训练 | 轨迹承诺的源头；但它证「花了算力」不证「每步算对」，且容忍硬件浮点差异——Alkaid 整数规范可做得更强：逐比特重算 |
| Machine Learning with Adversaries: Byzantine Tolerant Gradient Descent（Blanchard et al., Krum） | NeurIPS 2017 [peer], arXiv:1703.02757 | 线性聚合（平均）一个拜占庭 worker 即可攻破；Krum 选与邻居最接近的梯度，2f+2<n 时可证收敛 | 聚合层防线；但 Krum 是 O(n²d) 且丢弃多数梯度，与压缩/all-reduce 不兼容，只适合小 n 或抽查 |
| signSGD majority vote（同 §3.1） | ICLR 2019 [peer] | 符号多数投票天然限权 | 压缩与抗拜占庭同体的罕见例子 |

---

## Alkaid 训练通讯方案建议

### 通讯量估算（1B 模型，公网 100Mb/s ≈ 12.5MB/s）

| 方案 | 每同步体积 | 同步频次 | 100Mb/s 下耗时 | 摊到每步 |
|---|---|---|---|---|
| 数据并行 DDP（fp16 梯度） | 2GB | 每步 | 160s/步 | 160s —— 不可用 |
| DiLoCo H=500 + int8 伪梯度 | 1GB | 每 500 步 | 80s/同步 | 0.16s/步 |
| Streaming DiLoCo FP4 + 分片重叠 | 0.5GB（分片摊开） | 每 500 步 | 40s 且与计算重叠 | ≈0（峰值带宽才是约束） |
| SparseLoCo 3.12% 2-bit（按 512M→17.2MB 外推） | ≈34MB | 每 15 步 | 2.7s/同步 | 0.18s/步 |
| LoRA r=16（可训参数 ~15M 量级）int8 | ≈15MB | 每 100 步 | 1.2s/同步 | 0.012s/步 —— 通讯消失 |

结论：LoRA 档通讯不是问题；全量档 DiLoCo 系把通讯压到计算的零头，前提是单步计算 ≥1s 量级（大 batch）。小 batch 快步场景选 SparseLoCo 式高频小包。

### 分档组合

- **LoRA/适配器档（先行）**：Petals 式分片冻结基座（复用现有整数分片推理）+ 适配器参数 DiLoCo 低频同步。基座前向/反向传激活梯度是主要通讯，按层块流水线、8-bit 激活压缩（SWARM/Petals 已验证）。
- **小模型全量档**：DiLoCo（H=100–500，内层 AdamW，外层 Nesterov）+ int8/FP4 伪梯度量化（Streaming DiLoCo）+ 分片轮流同步抗掉线；矿工数多、带宽参差时加 SparseLoCo 稀疏。协调层借 Hivemind/Moshpit 思路，不自研。
- **不做**：大模型从头预训练（INTELLECT-1 证明能做，但那是 112 张 H100 的游戏，闲置硬件经济账不成立）。

### 与整数验证规范的结合（关键注意点）

1. **验证对象 = 压缩后的伪梯度，不是原始步。** 压缩有损，审计无法从压缩包反推原始梯度。正确链条：矿工承诺（起始权重哈希 + 数据分片种子 + 内层 H 步轨迹检查点哈希 + 误差反馈状态哈希），提交压缩伪梯度；审计者抽查时从检查点按整数规范重算内层步、跑**确定性压缩器**，比对压缩字节哈希。压缩器必须进规范：top-k 并列 tie-break、量化舍入、DCT/低秩投影的定点化全部定死；随机量化（QSGD 式）禁用或种子必须承诺。
2. **误差反馈状态是状态**：EF/SparseLoCo 的本地残差累积器影响下一步输出，必须随检查点一并哈希承诺，否则审计重算对不上、矿工可藏信息。
3. **外层聚合也要定死**：伪梯度平均/外层优化器更新用整数或定点规范，否则各矿工权重分叉，下一轮起始哈希不一致。
4. **拜占庭分两层防**：逐比特审计防「算错/偷懒」（抽查+罚没，现有机制）；聚合层防「算对但投毒」（数据分片由买家分发则投毒面小；再加伪梯度范数裁剪 + signSGD 式限权或小 n 时 Krum）。文献里 Psyche/INTELLECT 的验证都弱于此——这是 Alkaid 的差异化，不是短板。
5. **数据顺序即秘密**：Proof-of-Learning 的教训——batch 顺序种子由网关在承诺后揭示（或 VRF），防矿工预计算/挑数据。
