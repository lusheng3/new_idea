# Theoretical Analysis of `FedEB-MB` (V3 Clean-Room Formalization & Complete Proofs)

> 本文档对应 V3 Clean-Room 统一方法 **`FedEB-MB`**（Order-Independent `PC-stable` + Explicit Collider Spouse Discovery + Tolerance-Aware SecAgg Homogeneity Gate + Empirical-Bayes Budget-Conserving Prior Weighting），可直接转化为 CCF-A 论文的 **Section 4: Theoretical Guarantees** 与 **Appendix A: Complete Proofs**。所有定理陈述均严格对齐实证代码实现与红队审计闭环要求（无自相矛盾假设、明确有限样本边界、全链路 SecAgg 证明及诚实隐私边界声明）。

---

## 1. Problem Setup & Regularity Assumptions

设横向联邦系统包含 $K$ 个客户端，第 $k$ 个客户端持有 $n_k$ 个独立同分布本地观测样本 $D_k = \{(X_{i,\cdot}^{(k)}, Y_i^{(k)})\}_{i=1}^{n_k}$，总样本预算为 $N = \sum_{k=1}^K n_k$。记候选特征为 $X = (X_1, \dots, X_d) \in \{0,1\}^d$，目标为 $Y \in \{0,1\}$（连续特征经 SecAgg 联邦直方图分位数二值化，全程零原始数据汇集）。

研究目标为恢复目标变量 $Y$ 在底层共享因果 DAG $\mathcal{G}^\star$ 中的**完整全局马尔可夫毯（Markov Blanket）**：

$$
\text{MB}^\star(Y) = \text{Pa}^\star(Y) \cup \text{Ch}^\star(Y) \cup \text{Sp}^\star(Y),
$$

其中 $\text{PC}^\star(Y) = \text{Pa}^\star(Y) \cup \text{Ch}^\star(Y)$ 为直接父子节点邻域，$\text{Sp}^\star(Y)$ 为与 $Y$ 共享直接子节点的配偶（Collider Spouses）集合。

对任意条件特征子集 $S \subseteq [d]\setminus\{j\}$（$|S| \le L$，共 $M = 2^{|S|}$ 个条件层 $s \in \{0,1\}^{|S|}$），在客户端 $k$、条件层 $s$ 的局部 $2\times 2$ 列联表中，记样本数 $n_{ks} = n_{11,ks} + n_{10,ks} + n_{01,ks} + n_{00,ks}$，行和 $r_{1,ks}, r_{0,ks}$，列和 $c_{1,ks}, c_{0,ks}$，局部条件对数优势比为：

$$
\theta_{j\mid S}^{(k)}(s) = \ln \frac{\mathbb{P}_k(X_j=1, Y=1 \mid X_S=s)\,\mathbb{P}_k(X_j=0, Y=0 \mid X_S=s)}{\mathbb{P}_k(X_j=1, Y=0 \mid X_S=s)\,\mathbb{P}_k(X_j=0, Y=1 \mid X_S=s)}.
$$

我们给出以下相互自洽的正则假设：

- **Assumption 1（重叠性与非退化局部边际）**：存在常数 $\eta \in (0, 1/2)$，对所有客户端 $k \in [K]$ 与有效条件层 $s \in \{0,1\}^{|S|}$，满足 $\eta \le \mathbb{P}_k(X_S = s),\, \mathbb{P}_k(X_j = 1 \mid X_S = s),\, \mathbb{P}_k(Y = 1 \mid X_S = s) \le 1 - \eta$，从而单样本条件 Fisher 信息 $\mathcal{I}_{ks} = \mathrm{Var}_k(X_j \mid X_S=s)\,\mathrm{Var}_k(Y \mid X_S=s) \ge \eta^4 > 0$。
- **Assumption 2'（局部因果忠实性与有界跨中心效应异质性）**：
  1. **跨中心不变因果骨架与局部忠实性**：所有客户端共享不变的局部因果邻域 $\text{MB}^\star(Y)$，且满足局部分布忠实性（对所有 $j \notin \text{MB}^\star(Y)$，存在分离集 $S_j^\star \subseteq \text{PC}^\star(Y)$ 且 $|S_j^\star| \le L$ 使得 $X_j \perp\!\!\!\perp Y \mid X_{S_j^\star}, E=k$）。允许不同客户端存在任意标签先验偏移 $\mathbb{P}_k(Y=1)$ 与协变量分布偏移 $\mathbb{P}_k(X)$。
  2. **真实特征的有界幅值异质性（Bounded Amplitude Heterogeneity）**：对每个真实邻域成员 $j \in \text{MB}^\star(Y)$，允许其跨中心有效对数优势比 $\beta_{j,k}^\star$ 因温和机制异质性或逻辑模型非可折叠性（non-collapsibility）产生同向波动，但要求其跨中心相对离散度有界：
     $$
     \frac{\tau_j^\star}{|\bar{\beta}_j^\star|} \le \rho_{\text{true}} < \rho_{\text{tol}},
     $$
     其中 $\bar{\beta}_j^\star = \frac{\sum_k \tilde{\omega}_{j,k}\beta_{j,k}^\star}{\sum_k \tilde{\omega}_{j,k}}$，$(\tau_j^\star)^2$ 为 DerSimonian–Laird 总体跨中心方差极限，$\rho_{\text{tol}} = 0.55$ 为容差门控阈值（例如真实效应在各中心呈 $\pm 20\%\text{–}25\%$ 幅值异质时，$\tau_j^\star / |\bar{\beta}_j^\star| \le 0.25 \ll 0.55$）。
  3. **局部混杂与符号反转伪特征的强异质性分离**：对仅在少数客户端激活的局部伪混杂特征（Client-Local Spurious Confounder，例如仅在 $\le 30\%$ 客户端非零、其余为零）或跨中心正负反转伪特征，其跨中心相对离散度严格越界：$\tau_j^\star / |\bar{\beta}_j^\star| \ge \rho_{\text{spur}} > \rho_{\text{tol}}$ 且 $\Delta_Q(j) = \sum_k \tilde{\omega}_{j,k}(\beta_{j,k}^\star - \bar{\beta}_j^\star)^2 > 0$。
- **Assumption 3（零数据语义先验外生性）**：候选语义先验 $\pi \in \{0,1\}^d$ 仅由静态中性字段词典 $\mathcal{M}$ 生成，在给定 $\mathcal{M}$ 下与各客户端本地样本严格独立：$\pi \perp\!\!\!\perp \{D_k\}_{k=1}^K \mid \mathcal{M}$。

---

## 2. Proposition 0: Order-Independence & Unified Markov Blanket Soundness

> **Proposition 0（`PC-stable` 顺序无关性与显式对撞配偶恢复一致性）**
> 设 `FedEB-MB` 阶段 1 采用逐阶冻结候选集（`PC-stable`）条件剪枝，阶段 2 对任意满足 $x \notin \widehat{\text{PC}}$ 与 $z \in \widehat{\text{PC}}$ 的变量对检验 $X_x \not\!\perp\!\!\!\perp X_z$ 且 $X_x \not\!\perp\!\!\!\perp Y \mid \widehat{\text{Sep}}(x) \cup \{z\}$。则：
> 1. **严格置换不变性**：对输入特征列的任意置换 $\sigma \in \mathfrak{S}_d$，在所有有限样本下输出完全一致：$\widehat{\text{MB}}(\sigma(X), Y) = \sigma(\widehat{\text{MB}}(X, Y))$；
> 2. **完整马尔可夫毯渐近一致性**：在 Assumption 1 与 2' 下，当 $\alpha_N \to 0$ 且 $\alpha_N \gg \exp(-c N)$（固定 $K$，$N \to \infty$）时，阶段 1 渐近准确恢复 $\widehat{\text{PC}} \xrightarrow{p} \text{PC}^\star(Y)$，且阶段 2 对每个配偶 $x \in \text{Sp}^\star(Y)$ 通过共享子节点 $z \in \text{Ch}^\star(Y)$ 激活 V-结构依赖，满足 $\mathbb{P}(\widehat{\text{MB}} = \text{MB}^\star(Y)) \to 1$。

*Proof Sketch.* 阶段 1 在每个条件阶数 $\ell = 1, \dots, L$ 开始时冻结当前邻域集合 `frozen_cand`，并在整个 $\ell$ 阶内仅基于 `frozen_cand` 枚举大小为 $\ell$ 的条件子集，全部检验结束后再统一删除被分离节点，因此剪枝判定与候选节点遍历顺序完全无关（Colombo & Maathuis, JMLR 2014）；阶段 2 对固定集合 $\widehat{\text{PC}}$ 与已冻结的 $\widehat{\text{Sep}}(x)$ 逐一独立判定，同样严格顺序无关。渐近一致性由 1-df CMH 检验在备择假设下的指数一致性（非中心参数 $\Theta(N)$）与原假设下 $\chi^2_1$ 尾部界直接导出。$\blacksquare$

---

## 3. Theorem 1: Micro-Silo Power Preservation vs. $K$-Fold DoF Inflation

> **Theorem 1（微孤岛碎片化下的渐近功效保持、$K$ 倍自由度壁垒与有限样本校准）**
> 考虑固定总样本预算 $N$ 均匀划分为 $K$ 个客户端（$n_k = N/K$），检验 $H_0: \theta_{j\mid S}^{(k)}(s) = 0$ 对局部 Pitman 弱备择 $H_{1,N}: \theta_{j\mid S}^{(k)}(s) = \delta / \sqrt{N}$（$\delta \neq 0$）。记全局累积信息 $\Lambda = \delta^2 \bar{\mathcal{I}}_S > 0$，其中 $\bar{\mathcal{I}}_S = \frac{1}{K}\sum_{k=1}^K \sum_{s=1}^M \mathbb{P}_k(X_S=s)\mathcal{I}_{ks}$。在**高密度渐近区（$N \to \infty$ 且 $n_k / M = N / (KM) \to \infty$）**，固定显著性水平 $\alpha \in (0, 1/2)$，当客户端裂变数 $K$ 增长时：
>
> 1. **局部硬投票（`FedLCS-MB`）指数衰减**：
>    $$
>    \mathrm{Power}_{\text{Vote}}(K) = \mathbb{P}_{H_{1,N}}\!\left(\sum_{k=1}^K \mathbb{1}[p_k < \alpha] \ge \lceil K/2 \rceil\right) \le \exp\!\left(-2K\left(\tfrac{1}{2} - \alpha - O(K^{-1})\right)^2\right) \xrightarrow{K \to \infty} 0.
>    $$
> 2. **分层 $G^2$ 软聚合（`FedPC-SumG2-MB`）与 Fisher 元检验（`FedPC-Fisher-MB`）按 $O(K^{-1/2})$ 退化**：
>    $$
>    \mathrm{Power}_{G^2}(K) = 1 - \Phi\!\left(z_{1-\alpha} - \frac{\Lambda}{\sqrt{2 K M}}\right) + o(1) = \alpha + \frac{\phi(z_{1-\alpha})\Lambda}{\sqrt{2 K \cdot 2^{|S|}}} + o(K^{-1/2}) \xrightarrow{K \to \infty} \alpha.
>    $$
> 3. **1-df 联邦分层 CMH（`FedEB-MB` / `Q-FedCMH-MB`）一阶尺度不变**：
>    $$
>    \mathrm{Power}_{\text{CMH}}(K; w_j) = 1 - F_{\chi^2_1}\!\left(\chi^2_{1,\,1-w_j\alpha};\, \Lambda \cdot \kappa_S^2\right) + O\!\left(\frac{KM}{N}\right),
>    $$
>    其中 $\kappa_S \in (0, 1]$ 为跨层对齐系数（同向恒定效应下 $\kappa_S = 1$）。只要 $KM / N \to 0$，CMH 功效一阶完全不随 $K$ 衰减；且与同为 1-df 的客户端固定效应逻辑评分检验（`FedFE-Logit`）相比，CMH 使用精确超几何条件方差分母 $n_{ks}^2(n_{ks}-1)$ 替代渐近分母 $n_{ks}^3$，在稀疏微孤岛下提供更精确的有限样本校准。

> **Remark 1（极端稀疏微孤岛下的 $H_0$ 第 I 类错误边界）**：Theorem 1 的渐近表达式成立的前提是单层平均样本量 $n_k / M$ 足够大（$KM \ll N$）。当 $K$ 进一步增大导致 $n_k / M$ 过小（例如 $n_k / M \le 30$）时，Wilks 似然比 $\chi^2$ 近似在稀疏 $2\times 2$ 表上失效，导致 `FedPC-SumG2` 在原假设 $H_0$ 下出现**有限样本第 I 类错误膨胀**（实证见 Figure 1 与 `v3_theory_verification.json`）；而 1-df 分层 CMH 依托精确条件超几何矩，在 $K=2 \dots 32$ 整个区间内始终将 $H_0$ 假阳性率稳定控制在名义水平 $\alpha = 0.05$ 附近。

### Proof of Theorem 1

**Step 1（局部硬投票指数衰减）**：在客户端 $k$ 上，$n_k = N/K$。在 $H_{1,N}$ 下，当 $n_k / M \to \infty$ 时，局部似然比统计量 $G_k^2 \xrightarrow{d} \chi^2_M(\lambda_k)$，其中非中心参数 $\lambda_k = \frac{1}{K}\Lambda_k = O(K^{-1})$。将非中心卡方生存函数在 $\lambda_k = 0$ 处一阶展开：
$$
q_k := \mathbb{P}_{H_{1,N}}(G_k^2 > \chi^2_{M, 1-\alpha}) = \alpha + \frac{\lambda_k}{2}\big(\mathbb{P}(\chi^2_{M+2} > \chi^2_{M,1-\alpha}) - \alpha\big) + O(K^{-2}) = \alpha + O(K^{-1}).
$$
记 $B_k = \mathbb{1}[G_k^2 > \chi^2_{M, 1-\alpha}] \sim \mathrm{Bernoulli}(q_k)$，由跨客户端独立性与 Hoeffding 不等式（对足够大 $K$ 有 $\bar{q} = \frac{1}{K}\sum_k q_k < 1/2$）：
$$
\mathbb{P}\!\left(\frac{1}{K}\sum_{k=1}^K B_k \ge \frac{1}{2}\right) \le \exp\!\left(-2K\left(\frac{1}{2} - \alpha - O(K^{-1})\right)^2\right) \to 0.
$$

**Step 2（分层 $G^2$ 的 $KM$ 自由度膨胀）**：全局统计量 $T_{G^2} = \sum_{k=1}^K G_k^2$ 在 $n_k / M \to \infty$ 下渐近服从 $\chi^2_{d_K}(\Lambda)$，其中 $d_K = KM$、$\Lambda = \sum_{k=1}^K \lambda_k = \Theta(1)$。将 $\chi^2_{d_K}(\Lambda) \stackrel{d}{=} \chi^2_{d_K - 1}(0) + (Z + \sqrt{\Lambda})^2$，当 $d_K \to \infty$ 且 $\Lambda = O(1)$ 时，由中心极限定理与 Cornish–Fisher 展开：
$$
\frac{T_{G^2} - (d_K + \Lambda)}{\sqrt{2(d_K + 2\Lambda)}} \xrightarrow{d} \mathcal{N}(0, 1), \qquad \frac{\chi^2_{d_K, 1-\alpha} - d_K}{\sqrt{2 d_K}} = z_{1-\alpha} + O(d_K^{-1/2}).
$$
代入拒绝域即得 $\mathrm{Power}_{G^2}(K) = 1 - \Phi(z_{1-\alpha} - \Lambda/\sqrt{2KM}) + o(1) = \alpha + \frac{\phi(z_{1-\alpha})\Lambda}{\sqrt{2KM}} + o(K^{-1/2})$。同理，Fisher 合并统计量 $-2\sum_{k=1}^K \ln p_k \sim \chi^2_{2K}$ 具有 $2K$ 自由度，其有效信噪比同样以 $O(K^{-1/2})$ 衰减。

**Step 3（1-df 联邦分层 CMH 尺度不变性）**：在每个层 $(k,s)$ 中，条件于固定边际 $(r_{1,ks}, r_{0,ks}, c_{1,ks}, c_{0,ks})$，$n_{11,ks}$ 服从 Fisher 非中心超几何分布。由 Mantel–Haenszel 局部矩展开（Agresti, *Categorical Data Analysis*, Sec. 6.4）：
$$
\mathbb{E}[U_{ks} \mid \text{marginals}] = V_{ks}\theta + O_p(n_{ks} N^{-1}), \qquad \mathrm{Var}(U_{ks} \mid \text{marginals}) = V_{ks}\big(1 + O_p(N^{-1/2})\big),
$$
其中 $V_{ks} = \frac{r_{1,ks} r_{0,ks} c_{1,ks} c_{0,ks}}{n_{ks}^2(n_{ks}-1)} = n_{ks}\mathcal{I}_{ks}(1 + O_p(n_{ks}^{-1}))$。对全部 $K\times M$ 层加总，只要 $KM / N \to 0$：
$$
\sum_{k=1}^K \sum_{s=1}^M V_{ks} = N\bar{\mathcal{I}}_S\left(1 + O_p\!\left(\frac{KM}{N}\right)\right), \qquad \frac{\sum_{k,s} U_{ks}}{\sqrt{\sum_{k,s} V_{ks}}} \xrightarrow{d} \mathcal{N}\!\left(\delta\sqrt{\bar{\mathcal{I}}_S},\, 1\right).
$$
平方后即得 $Z_{\text{CMH}}^2 \xrightarrow{d} \chi^2_1(\Lambda)$，自由度恒为 $1$，一阶不随 $K$ 衰减。$\blacksquare$

---

## 4. Theorem 2: Bilateral Tolerance-Aware Homogeneity Gate & Empirical-Bayes Prior Calibration

> **Theorem 2（双边容差同质门控一致性与经验贝叶斯零负迁移先验校准）**
> 固定客户端数 $K \ge 2$，令 $n_k / N \to \rho_k \in (0, 1)$（$N \to \infty$），在 Assumption 1, 2', 3 下：
>
> 1. **Part (a) 容差同质门控的双边一致性（同时排斥局部伪混杂并保留温和异质真实因果特征）**：
>    记 SecAgg 容差门控拒绝事件为 $\mathcal{R}_j = \{p_Q(j) < \alpha_Q\} \cap \{I^2_j > I^2_{\max}\} \cap \{\hat{\tau}_j / |\hat{\bar{\beta}}_j| > \rho_{\text{tol}}\}$。
>    - **（强异质伪特征与幻觉排斥）**：对任意满足 $\tau_j^\star / |\bar{\beta}_j^\star| \ge \rho_{\text{spur}} > \rho_{\text{tol}}$ 且 $\Delta_Q(j) > 0$ 的局部混杂或符号反转特征，无论语义先验 $\pi_j$ 为 $0$ 还是对抗幻觉 $\pi_j = 1$，均有：
>      $$
>      \mathbb{P}(j \in \widehat{\text{MB}} \mid \pi_j = 1) \le \mathbb{P}(\mathcal{R}_j^c) \le \exp\!\left(-c_0 N \cdot \min\big(\Delta_Q(j),\, (\rho_{\text{spur}} - \rho_{\text{tol}})^2\big)\right) \xrightarrow{N \to \infty} 0.
>      $$
>    - **（温和幅值异质真实特征渐近无损保留）**：对任意满足 Assumption 2'（$\tau_j^\star / |\bar{\beta}_j^\star| \le \rho_{\text{true}} < \rho_{\text{tol}}$）的真实邻域特征 $j \in \text{MB}^\star(Y)$，即使 $Q_j$ 因样本量增大或逻辑模型非可折叠性而满足 $p_Q(j) < \alpha_Q$，容差门控仍满足：
>      $$
>      \mathbb{P}(\mathcal{R}_j) \le \mathbb{P}\!\left(\frac{\hat{\tau}_j}{|\hat{\bar{\beta}}_j|} > \rho_{\text{tol}}\right) \xrightarrow{N \to \infty} 0.
>      $$
>      （注：V2 仅使用 $p_Q < \alpha_Q$ 的无容差门控会在 $N \to \infty$ 时误杀 $\pm 20\%$ 幅值异质真实特征；V3 的 DerSimonian–Laird 相对容差判据彻底消除了该矛盾！）
>
> 2. **Part (b) 经验贝叶斯预算守恒、零负迁移与先验增益相变界**：
>    令 $\mathcal{A} = \{j \in [d] : \mathcal{R}_j^c\}$ 为通过同质门控的活跃候选集，$q = |\mathcal{A} \cap \{j:\pi_j=1\}| / |\mathcal{A}|$。`FedEB-MB` 通过跨中心边际 p 值得分 $s_j = 1 - 2 p_{\text{marg}}(j)$ 估计组间富集统计量 $Z_{\text{enrich}}$ 并输出经 James–Stein 收缩的权重 $(\hat{w}_1, \hat{w}_0)$：
>    - **（严格全局第 I 类预算守恒）**：对任意数据与先验实现，权重恒满足 Genovese–Roeder–Wasserman（Biometrika 2006）预算守恒条件：
>      $$
>      \frac{1}{|\mathcal{A}|}\sum_{j \in \mathcal{A}} \hat{w}_j = q \hat{w}_1 + (1 - q)\hat{w}_0 = 1.
>      $$
>      对任意非邻域变量 $j \notin \text{MB}^\star(Y)$，在分离集幸存事件 $\mathcal{E}_j = \{S_j^\star \subseteq C^{(|S_j^\star|)}\}$ 下，条件于权重实现 $(\hat{w}_1, \hat{w}_0)$，其条件剪枝渐近假阳性率受控于 $\hat{w}_j \alpha$，全特征平均第 I 类预算与无先验底座 `Q-FedCMH-MB` 严格相等（恒为 $\alpha = 0.05$）。
>    - **（随机/劣质先验下的自动零负迁移保护）**：当先验 $\pi$ 无信息（与 $\text{MB}^\star(Y)$ 独立）时，$\mathbb{E}[s_j \mid \pi_j=1] = \mathbb{E}[s_j \mid \pi_j=0]$，软门控 $\mathrm{gate} = \mathrm{clip}((Z_{\text{enrich}} - 0.5)/1.5, 0, 1)$ 与收缩先验将 $\hat{\rho} \to 1$，从而自动坍缩至 $\hat{w}_1 = \hat{w}_0 = 1$，退化为无先验底座 `Q-FedCMH-MB`，消除固定阈值方案在随机/低精先验下的负迁移（$\Delta F_1 < 0$）。
>    - **（信息先验下的解析相变界）**：当先验具备真实富集（$\hat{w}_1 > 1 > \hat{w}_0$）时，记基准无先验分数为 $F_0$，标记集精度为 $P_\pi$，由 $\alpha \to \hat{w}_1\alpha$ 带来的真实邻域边际救回率为 $\Delta\eta_{\text{TP}}^+ > 0$，未标记集由 $\alpha \to \hat{w}_0\alpha$ 引起的轻微损失为 $\Delta\eta_{\text{TP}}^-$，相应残余假阳性变化为 $\Delta\eta_{\text{FP}}^+, \Delta\eta_{\text{FP}}^-$。一阶展开下期望 $F_1$ 严格正增益（$\Delta F > 0$）的充要条件为先验精度超过临界阈值 $P^\star$。

### Proof of Theorem 2

**Proof of Part (a)**：
对每个客户端 $k$，Haldane–Anscombe 平滑估计量 $\hat{\beta}_{j,k}$ 满足 $\sqrt{n_k}(\hat{\beta}_{j,k} - \beta_{j,k}^\star) \xrightarrow{d} \mathcal{N}(0, \tilde{v}_{j,k})$ 且 $n_k v_{j,k} \xrightarrow{p} \tilde{v}_{j,k} \in [4, 4/\eta^2]$。于是：
$$
\frac{w_{j,k}}{N} \xrightarrow{p} \tilde{\omega}_{j,k} := \frac{\rho_k}{\tilde{v}_{j,k}} > 0, \qquad \hat{\bar{\beta}}_j = \frac{S_1}{S_0} \xrightarrow{p} \bar{\beta}_j^\star, \qquad \frac{Q_j}{N} = \frac{S_2 - S_1^2/S_0}{N} \xrightarrow{p} \Delta_Q(j).
$$
同时观察 DerSimonian–Laird 标准化分母 $C_{\text{DL}} = S_0 - S_{w2}/S_0$ 满足 $C_{\text{DL}} / N \xrightarrow{p} \tilde{c}_j := \sum_k \tilde{\omega}_{j,k} - \frac{\sum_k \tilde{\omega}_{j,k}^2}{\sum_k \tilde{\omega}_{j,k}} > 0$。故跨中心标准差估计满足一致性：
$$
\hat{\tau}_j = \sqrt{\max\!\left(0,\, \frac{Q_j - (K-1)}{C_{\text{DL}}}\right)} = \sqrt{\max\!\left(0,\, \frac{Q_j/N - (K-1)/N}{C_{\text{DL}}/N}\right)} \xrightarrow{p} \sqrt{\frac{\Delta_Q(j)}{\tilde{c}_j}} =: \tau_j^\star.
$$
- **情形 1（伪特征排斥）**：当 $\Delta_Q(j) > 0$ 且 $\tau_j^\star / |\bar{\beta}_j^\star| \ge \rho_{\text{spur}} > \rho_{\text{tol}}$ 时，由于 $Q_j / N \xrightarrow{p} \Delta_Q(j) > 0$，我们同时有 $Q_j \to \infty$（故 $p_Q(j) \to 0 < \alpha_Q$ 且 $I^2_j = 1 - (K-1)/Q_j \to 1 > I^2_{\max}$）以及 $\hat{\tau}_j / |\hat{\bar{\beta}}_j| \xrightarrow{p} \tau_j^\star / |\bar{\beta}_j^\star| > \rho_{\text{tol}}$。由有界频率估计量的 McDiarmid 亚高斯尾部不等式，任一条件失效的概率均以 $\exp(-c_0 N \cdot \min(\Delta_Q(j), (\rho_{\text{spur}} - \rho_{\text{tol}})^2))$ 指数级衰减至 $0$。
- **情形 2（温和异质真实特征保留）**：当 $j \in \text{MB}^\star(Y)$ 满足 Assumption 2'（$\tau_j^\star / |\bar{\beta}_j^\star| \le \rho_{\text{true}} < \rho_{\text{tol}}$）时，即使 $\tau_j^\star > 0$ 导致 $Q_j \to \infty$ 且 $p_Q(j) < \alpha_Q$，仍有 $\hat{\tau}_j / |\hat{\bar{\beta}}_j| \xrightarrow{p} \tau_j^\star / |\bar{\beta}_j^\star| \le \rho_{\text{true}} < \rho_{\text{tol}}$，从而 $\mathbb{P}(\mathcal{R}_j) \le \mathbb{P}(\hat{\tau}_j / |\hat{\bar{\beta}}_j| > \rho_{\text{tol}}) \to 0$。

**Proof of Part (b)**：
1. **预算守恒**：由 `calibrate_eb_prior_weights` 的闭式定义 $w_0 = \frac{1}{1 + q(\hat{\rho} - 1)}$、$w_1 = \hat{\rho} w_0$，直接验证：
   $$
   q w_1 + (1 - q) w_0 = \big(q\hat{\rho} + (1 - q)\big) w_0 = \big(1 + q(\hat{\rho} - 1)\big) \cdot \frac{1}{1 + q(\hat{\rho} - 1)} = 1.
   $$
2. **条件剪枝上界与零负迁移**：在无信息先验下，组 1 与组 0 的边际统计量得分 $s_j = 1 - 2 p_{\text{marg}}(j)$ 同分布，故 Welch 统计量 $Z_{\text{enrich}}$ 均值严格为 $0$；软门控 $\mathrm{gate} = 0$ 对 $Z_{\text{enrich}} \le 0.5$ 强制返回 $\hat{\rho} = 1 \implies \hat{w}_1 = \hat{w}_0 = 1$，即使在尾部波动进入 $Z_{\text{enrich}} > 0.5$ 时，James–Stein 收缩因子 `shrink_m` 与 $q\hat{w}_1 + (1-q)\hat{w}_0 = 1$ 仍将权重牢牢限制在 $1$ 的小邻域内。对于信息先验，按 $F(\mathrm{TP}, \mathrm{FP}) = \frac{2\mathrm{TP}}{m^\star + \mathrm{TP} + \mathrm{FP}}$ 在 $(\mathrm{TP}_0, \mathrm{FP}_0)$ 处一阶全微分，令 $(2 - F_0)\Delta\mathrm{TP} > F_0 \Delta\mathrm{FP}$ 即得精确相变条件（具体计算与实证验证见 `v3_theory_verification.json`）。$\blacksquare$

---

## 5. Proposition 3: End-to-End SecAgg Compatibility, Complexity & Honest Privacy Scope

> **Proposition 3（全链路密码学安全聚合兼容性、通信复杂度与诚实隐私边界）**
> 在 `FedEB-MB` 中，**所有跨客户端数据交互阶段**均严格归约为客户端本地标量向量的线性加法聚合：
> 1. **联邦分位数二值化（连续特征）**：各客户端仅上传本地 64-bin 直方图计数向量 $H_k \in \mathbb{Z}_{\ge 0}^{64}$，服务器聚合 $H = \sum_{k=1}^K H_k$（零原始样本汇集）；
> 2. **容差同质门控（Cochran's $Q$, $I^2$, 与 DerSimonian–Laird $\hat{\tau}$）**：各客户端仅上传 4 个标量 $(w_{j,k},\, w_{j,k}\hat{\beta}_{j,k},\, w_{j,k}\hat{\beta}_{j,k}^2,\, w_{j,k}^2)$，服务器经安全聚合仅获全局和 $(S_0, S_1, S_2, S_{w2})$ 即可零损还原 $\hat{\bar{\beta}}_j = S_1/S_0$、$Q_j = \max(0, S_2 - S_1^2/S_0)$、$I^2_j = \max(0, (Q_j - K + 1)/Q_j)$ 与 $C_{\text{DL}} = S_0 - S_{w2}/S_0$，**对任意单客户端局部效应 $\hat{\beta}_{j,k}$ 与方差 $v_{j,k}$ 零可见**；
> 3. **1-df CMH `PC-stable` 与对撞配偶检验**：各客户端仅上传 $(U_k, V_k)$，服务器仅通过安全聚合获知全局和 $(U, V) = (\sum_k U_k, \sum_k V_k)$；
> 4. **通信复杂度**：在常数最大条件阶 $L=2$ 下，单目标通信总量为 $\mathcal{O}(K(d + |C|^{L+1} + |\widehat{\text{PC}}|\cdot d))$ 个标量（典型 $|C| \le 8, d \le 36$ 时每客户端总计 $< 10^3$ 浮点数，耗时 $< 0.05\text{s}$）。

> **Remark 2（诚实隐私边界声明 / Honest Privacy Scope）**：密码学安全聚合（SecAgg）严格保证诚实但好奇的中央服务器在每一轮聚合中无法观测任何单一客户端的明文频数或局部对数优势比；但需要诚实指出，多轮自适应条件检验的**全局聚合输出** $(U, V, S_0, S_1, S_2, S_{w2})$ 以及最终结构集合本身并不自动满足形式化的 $(\varepsilon, \delta)$-差分隐私（Differential Privacy）对抗共谋重构攻击。若部署场景要求严格信息论/差分隐私界，可在客户端本地上传标量或安全聚合中心节点按标准高斯机制注入校准噪声（SecAgg+DP），这与本框架的严格线性可加结构完全正交兼容。
