# `FedEB-MB`：容差安全聚合齐性门控与经验贝叶斯先验校准的微孤岛联邦马尔可夫毯发现 — Idea Report (V3 Clean-Room)

> 初版立项：2026-11-24 | V2 初型与红队审计：2026-12-04 | **V3 Clean-Room 彻底重构闭环：2026-12-04** | 状态：READY_FOR_SUBMISSION_DRAFT

---

## Part 1 Topic Overview & Research Positioning

### 1 Motivation

横向联邦马尔可夫毯发现（Federated Markov Blanket Discovery）旨在不汇集原始样本的前提下，跨多个异质客户端恢复目标变量 $Y$ 的完整局部因果邻域 $\text{MB}^\star(Y) = \text{Pa}^\star(Y) \cup \text{Ch}^\star(Y) \cup \text{Sp}^\star(Y)$，为跨机构未见中心（Unseen OOD Center）提供紧凑、稳健且具因果解释性的特征子集。在真实的多中心医疗（如跨国医院病区）、区域中小微信贷及工业微电网等**微孤岛联邦（Micro-Silo Federation，$K=5\sim 30$、单中心仅数十至数百例）**场景中，现有方法面临四个彼此交织的统计学核心难题：

1. **硬投票的微孤岛低功效崩溃**：局部 PC/MB 结构学习加客户端多数投票（如 SCIS 2025 `FedLCS`）在总样本 $N$ 固定、客户端裂变至 $K=20\sim 30$ 时，单中心条件列联表迅速萎缩，局部功效呈指数衰减，在 $K=30$ 时 `FedLCS-MB` 的 MB-F1 崩溃至 **`0.0037`**。
2. **多自由度统计软聚合的 $K$ 倍自由度膨胀与稀疏 $H_0$ 失准**：联邦分层 $G^2$ 累加（$\text{df}=K\cdot 2^{|S|}$）与 Fisher $p$ 值合并（$\text{df}=2K$）在中等密度下被高自由度临界值吞噬功效，而在高裂变稀疏区（$n_k/M \le 40$）则违背 Wilks 卡方近似，导致原假设 $H_0$ 第 I 类错误膨胀 4 倍（达 `0.205`）。
3. **局部伪混杂排斥与真实效应温和异质保留之间的双边矛盾**：即使采用 1-df 联邦统计量（如客户端固定效应逻辑回归评分 `FedFE-Logit-MB` 或逆方差加权条件对数优势比 `FedIVW-OR-MB`），若缺少跨中心齐性审计，仅在少数医院激活的局部伪混杂代理特征（Site-Local Spurious Confounder）仍会以 `100%` 概率泄入全局集合；但若简单施加朴素 `Cochran's Q`（$p_Q < 0.01$），大样本下又会因真实因果特征的温和幅值异质或逻辑模型非可折叠性将其误杀（$N=5000$ 下保留率跌至 `85.7%`）。
4. **不确定语义先验的负迁移风险与调参过拟合**：零数据接触的大语言模型（LLM）语义先验在低功效下能提供正交弱边信号，但先验精度在未知新领域中高度不确定；若采用经验手调的固定双层门槛（如旧版 V2 的 `0.03/0.15`），一旦先验噪声偏高（$P_\pi = 0.15$）就会导致 `-0.0737` 的严重负迁移。

为此，本文提出 **`FedEB-MB`（Empirical-Bayes Calibrated, Tolerance-Gated Federated Markov Blanket Discovery）**，将研究贡献明确定位为**“面向微孤岛与先验精度不确定场景的可审计、预算守恒联邦马尔可夫毯发现框架”**。

### 2 Research Questions

- **RQ1（理论校准与双边齐性机制）**：1-df 联邦分层 CMH 如何在 $K=2\dots 32$ 全区间同时实现 $H_1$ 尺度不变与 $H_0$ 精确校准？4-sum SecAgg 容差门控能否在 $N \to \infty$ 下同时做到局部伪混杂 `0%` 泄漏与 $\pm 20\%$ 异质真实因果特征 `100%` 保留？
- **RQ2（不确定先验的经验贝叶斯校准）**：在不引入任何测试集超参调优的前提下，Genovese（2006）预算守恒的经验贝叶斯权重校准能否在随机/低精先验下消除负迁移，并在 84 个跨标准与零泄漏新领域目标上对真实 LLM 先验释放统计显著增益？
- **RQ3（双模态边界与真实前向临床 OOD）**：在与官方满血 KDD 2026 `DC-FNCD`（`n_permutations=200`）的双模态正面对比，以及零原始池化的前向临床多医院（UCI 四医院 + Diabetes 1 年进展）迁移中，`FedEB-MB` 的优势区与适用边界分别在哪里？

### 3 Related Work Positioning

| 代表工作 | 会议/期刊 | 年份 | 核心机制 | 与 `FedEB-MB` 的核心差异 |
|---|---|---|---|---|
| **DC-FNCD** | KDD | 2026 | 基于特征函数差异的联邦非线性全图因果发现 | 连续平滑非线性 SEM 上精度占优，但单图需 10–30 分钟且在原生二值表上弱于 1-df CMH `-11.5%` |
| **FedLCS** | SCIS | 2025 | 客户端局部 PC 结构学习 + 硬多数投票聚合 | 无跨中心充分统计量聚合，$K=20\sim 30$ 微孤岛下功效崩溃至 `0.004–0.088` |
| **FedCIFL** | AAAI | 2025 | 样本重加权联邦因果不变特征学习 | 面向宽预测不变集而非精确最小马尔可夫毯 |
| **FedFE-Logit / FedIVW-OR** | 经典统计 | — | 1-df 联邦固定效应评分检验 / 逆方差对数优势比合并 | 干净 5 客户端下与 CMH 接近，但无容差齐性门控，遇局部混杂 `100%` 泄漏 |
| **Genovese et al.** | Biometrika | 2006 | 全局权重均值守恒（$\bar{w}=1$）的加权 p 值多重检验 | 本文将其拓展至联邦微孤岛在线经验贝叶斯收缩（James–Stein + Welch 软门控）以保障零负迁移 |

---

## Part 2 Method (`FedEB-MB` V3 Clean-Room)

### 1 全链路零原始池化预处理与可审计 MB 语义先验

- **联邦分位数二值化（连续字段）**：各客户端仅在本地非缺失观测上统计 64-bin 直方图计数 $H_k$，经安全聚合求和 $H = \sum_k H_k$ 得出全局训练中位数阈值（零原始样本汇集、零测试泄漏）。
- **结构化 JSON 完整 MB 先验**：利用中性词典字段描述，以固定模板要求模型（`deepseek-chat`, `temperature=0`）返回目标的直接原因、直接效应及共父配偶（`{"mb_candidates": [...]}`）；采用大小写不敏感严格 JSON 解析，所有 92 组查询的完整提示词、原始回复与重复一致性均原样留存于 `data/priors/raw_llm_audit_log.jsonl`（零隐藏清洗）。

### 2 阶段一：4-Sum SecAgg 双边容差同质门控

对每个候选特征 $j$，客户端 $k$ 本地计算 Haldane–Anscombe $0.5$ 平滑的对数优势比 $\hat{\beta}_{j,k}$ 与方差 $v_{j,k}$（权重 $w_{j,k}=v_{j,k}^{-1}$），仅通过 SecAgg 上传 4 个线性可加标量 $(w_{j,k},\, w_{j,k}\hat{\beta}_{j,k},\, w_{j,k}\hat{\beta}_{j,k}^2,\, w_{j,k}^2)$。服务器仅观测全局和 $(S_0, S_1, S_2, S_{w2})$ 即可零损计算：

$$
\hat{\bar{\beta}}_j = \frac{S_1}{S_0}, \quad Q_j = \max\!\left(0, S_2 - \frac{S_1^2}{S_0}\right), \quad I^2_j = \max\!\left(0, \frac{Q_j - (K-1)}{Q_j}\right), \quad \hat{\tau}_j = \sqrt{\max\!\left(0, \frac{Q_j - (K-1)}{S_0 - S_{w2}/S_0}\right)}.
$$

仅当跨中心异质性**同时满足**统计显著（$p_Q(j) < 0.01$）与实质相对离散越界（$I^2_j > 0.65$ 且 $\hat{\tau}_j / |\hat{\bar{\beta}}_j| > 0.55$）时，才一票否决候选特征 $j$（记通过门控的活跃特征集为 $\mathcal{A}$）。该双边容差设计彻底化解了“既要 0% 放过局部伪混杂、又要 100% 保留 $\pm 20\%$ 温和幅值异质真实因果边”的理论矛盾（Theorem 2a）。

### 3 阶段二：经验贝叶斯预算守恒先验校准

对活跃集 $\mathcal{A}$ 中的特征，基于 1-df 跨中心边际 CMH 检验 p 值构造平滑非零信号得分 $s_j = 1 - 2 p_{\text{marg}}(j)$，按先验标记分组（$\Pi_1 = \mathcal{A}\cap\{\pi_j=1\}$，$\Pi_0 = \mathcal{A}\cap\{\pi_j=0\}$）计算 James–Stein 收缩均值 $(s_1, s_0)$ 及组间富集统计量 $Z_{\text{enrich}}$：

$$
\mathrm{gate} = \mathrm{clip}\!\left(\frac{Z_{\text{enrich}} - 0.5}{1.5},\, 0,\, 1\right), \qquad \hat{\rho} = 1 + \mathrm{gate}\cdot\big(\min(\max(s_1 / s_0,\, 1),\, r_{\max}) - 1\big),
$$

再按精确 Genovese（2006）全局第 I 类预算守恒求取特征级检验阈值（全方法统一名义 $\alpha = 0.05$）：

$$
w_0 = \frac{1}{1 + q(\hat{\rho} - 1)}, \qquad w_1 = \hat{\rho}\, w_0, \qquad \alpha_j = \mathrm{clip}(w_j \alpha,\, 10^{-4},\, 0.25), \qquad \frac{1}{|\mathcal{A}|}\sum_{j \in \mathcal{A}} w_j \equiv 1.
$$

当先验为随机噪声或全量无区分度（如精简临床表全标 13/13）时，权重自动坍缩至 $w_1 = w_0 = 1$，零负迁移退化为 `Q-FedCMH-MB`。

### 4 阶段三：1-df 联邦分层 CMH `PC-stable` 与显式对撞配偶恢复

- **1-df 分层 CMH 条件独立检验**：对任意条件集 $S$（$|S| \le 2$），客户端仅上传标量 $(U_k, V_k)$，服务器经 SecAgg 计算 $Z_{\text{CMH}} = |\sum_k U_k| / \sqrt{\sum_k V_k} \xrightarrow{d} \mathcal{N}(0,1)$，自由度恒为 1，无 $K$ 倍膨胀且在稀疏微孤岛下保持精确超几何校准（Theorem 1）。
- **顺序无关 `PC-stable` + 显式配偶发现**：阶段 1 在每阶冻结候选集完成条件剪枝并记录分离集 $\widehat{\text{Sep}}(x)$，输出 $\widehat{\text{PC}}$；阶段 2 对每个 $x \in \mathcal{A}\setminus\widehat{\text{PC}}$ 与 $z \in \widehat{\text{PC}}$，若 $X_x \not\!\perp\!\!\!\perp X_z$ 且 $X_x \not\!\perp\!\!\!\perp Y \mid \widehat{\text{Sep}}(x) \cup \{z\}$，则恢复 V-结构对撞配偶 $x$，最终输出完整 $\widehat{\text{MB}} = \widehat{\text{PC}} \cup \widehat{\text{Sp}}$（Proposition 0）。

---

## Part 3 Empirical Summary & Honest Scope Boundaries

全部正式表格与高清图表分别位于 [paper_experiment_tables.md](paper_experiment_tables.md) 与 `docs/figures/fig1~fig4`：

1. **84 目标无偏基准（Table 2）**：在标准三网络（45T）上 `FedEB-MB` 达 **`0.8012`**，以 Holm 校正 $p \le 1.65\times 10^{-5}$ 显著领先 `FedLCS-MB`（`0.5861`）、`FedPC-Fisher-MB`（`0.7330`）、`FedPC-SumG2-MB`（`0.7322`），并以 Holm $p=0.0274$ 显著超越等稀疏 `RandomPrior`（`0.7864`）；在零泄漏 3 大新领域（39T 全覆盖）上达 **`0.7967`**，对 `FedLCS-MB`（`0.5518`）取得 `39/0/0` 全胜，优于 `RandomPrior`（`0.7893`, $p=0.0348$）。
2. **微孤岛 $K=5\to 30$ 压力测试（Table 4）**：在 $K=30$（$n_k\approx 60$）、$\pm 20\%$ 真实幅值异质与对抗性幻觉伪特征下，`FedEB-MB` 保持 **`0.8338`**（`0/90` 泄漏、`0.00%` 真实 MB 误杀），而 `FedLCS-MB` 崩溃至 `0.0037`，无门控 1-df 基线 `FedFE-Logit-MB`（`0.7272`）与 `FedIVW-OR-MB`（`0.7189`）均出现 `90/90`（`100%`）泄漏。
3. **双模态满血 KDD'26 `DC-FNCD` 对比与适用边界（Table 1）**：原生二值联邦因果图（33T）上 `FedEB-MB`（`0.8041`, `0.043s`/目标）以 **`+11.51%`**（$p=4.66\times 10^{-8}$）显著胜出满血 `DC-FNCD`（`0.6890`, `577.5s`/全图）；连续非线性 SEM（33T）上诚实披露 1-bit 中位数二值化会破坏连续 d-分离，此时原生连续 `DC-FNCD` 占优（`0.6563` vs `0.5882`, $p=0.011$, `1823s`/全图）——拓展至连续 1-df 分层偏相关/多箱广义 CMH 是明确且自然的后续工作。
4. **前向临床真实数据 OOD（Table 5）**：在零池化 UCI 跨国四医院 Direct $K=3$ LOHO 上，`FedEB-MB` 取得 `0.7744` OOD AUC 与全场最佳 Brier 校准 `0.1721`（满血 `DC-FNCD` 为 `0.7765` / `0.1918`）；在零泄漏 Diabetes 1 年临床进展上取得全场最高纯天然 OOD AUC **`0.8551`**（仅选 `3.5/10` 特征）；在对抗站点伪影压力测试下两数据集均领先全部基线 **`+8.6% ~ +32.7%`**。
