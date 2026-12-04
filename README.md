# `FedEB-MB`：容差安全聚合齐性门控与经验贝叶斯先验校准的微孤岛联邦马尔可夫毯发现

本项目为 `E:\因果研究` 工作区**当前主攻论文项目（V3 Clean-Room 彻底重构版）**，针对外部红队审计暴露的全部方法论、理论与实验协议漏洞完成了端到端重构。

提出 **`FedEB-MB`（Empirical-Bayes Calibrated, Tolerance-Gated Federated Markov Blanket Discovery）**：统一聚焦**单目标完整马尔可夫毯（Markov Blanket, $\text{MB}^\star(Y) = \text{Pa}^\star \cup \text{Ch}^\star \cup \text{Sp}^\star$）**恢复，解决微孤岛横向联邦场景下“局部投票功效崩溃”、“多自由度软聚合自由度膨胀与稀疏 $H_0$ 第 I 类错误膨胀”、“局部混杂伪特征泄漏与温和异质真实特征误杀矛盾”以及“不确定语义先验固定阈值引发负迁移”四大统计核心问题。

---

## 核心升级亮点（V3 Clean-Room vs 旧版 V2）

1. **100% 统一目标与完整 MB 算法**：提示词（结构化 JSON 询问直接原因、直接效应与共父配偶）、所有对比算法（顺序无关 `PC-stable` + 显式对撞配偶恢复）与评测指标（`MB-F1`）四者严格对齐。
2. **双边容差 SecAgg 同质门控（`passes_homogeneity_gate`）**：基于 4 个严格线性可加标量 $(S_0, S_1, S_2, S_{w2})$ 零损计算 Cochran's $Q$、$I^2$ 与 DerSimonian–Laird 相对离散度 $\hat{\tau}/|\hat{\bar{\beta}}|$，在 $N=5000$ 下将局部混杂/符号反转泄漏降至 `0.0%`，同时将 $\pm 20\%$ 同向幅值异质真实因果特征保留率从朴素 $p_Q$ 门控的 `85.7%` 提升至 **`100.0%`**。
3. **经验贝叶斯预算守恒先验校准（`calibrate_eb_prior_weights`）**：彻底淘汰测试集手调固定阈值（`0.03 / 0.15`），全方法统一名义显著性 $\alpha = 0.05$；按 Genovese–Roeder–Wasserman（Biometrika 2006）全局预算守恒 $\frac{1}{|\mathcal{A}|}\sum w_j = 1$ 与 James–Stein 收缩软门控在线校准 $(w_1, w_0)$，在低精/随机先验下自动坍缩至 $w_1=w_0=1$（将 $P_\pi=0.15$ 负迁移从 `-0.0737` 压缩 **13 倍** 至 `-0.0056`），在高精先验下自动释放统计显著增益。
4. **全链路零数据汇集与完全可审计先验日志**：连续特征与目标中位数均采用 SecAgg 兼容的 64-bin 联邦直方图分位数（零原始数据汇集）；全部 92 组 DeepSeek 查询的完整提示词、中性词典定义、原始回复与重复运行一致性均原样留存于 `data/priors/raw_llm_audit_log.jsonl`（零隐藏清洗）。

---

## 目录结构

```text
新idea尝试/
├── src/                                  ← V3 核心算法源码库
│   ├── ci_tests.py                       ← 位打包精确 G²、1-df CMH、4-sum SecAgg 容差门控、1-df 固定效应 LR / IVW-OR、联邦分位数二值化
│   ├── eb_prior.py                       ← 经验贝叶斯预算守恒先验权重校准模块 (Genovese 2006 + James-Stein 收缩)
│   ├── methods.py                        ← 统一顺序无关 PC-stable + 显式对撞配偶恢复引擎（含全部 11 个方法与 1-df 基线）
│   ├── data_generator.py                 ← 无偏随机全局边权采样（含 ±15-20% 真实幅值异质）与连续非线性 SEM 生成器
│   └── llm_prior.py                      ← 大小写不敏感严格 JSON MB 解析器、指数退避重试与 JSONL 原样审计日志
├── data/                                 ← 实验网络、跨国四医院数据与可审计先验资产
│   ├── networks/                         ← child.bif, alarm.bif, insurance.bif + v3_domain_dags.json（3 个 18 节点零泄漏新图）
│   ├── real_hospitals/                   ← UCI 天然跨国四医院心脏病数据集 (Cleveland, Hungarian, Switzerland, VA)
│   └── priors/                           ← raw_llm_audit_log.jsonl（92 条原始日志）+ v3_mb_priors_auditable.json
├── experiments/                          ← 一键复现全部论文图表与表格脚本
│   ├── build_auditable_mb_priors.py      ← 原始 JSONL 可审计 MB 先验采集脚本
│   ├── run_benchmark_suite.py            ← 84 目标（标准 45T + 零泄漏 39T）+ 乱序脱敏配对 + K=5..30 微孤岛压力测试
│   ├── run_sota_dcfncd.py                ← 连续非线性 SEM 下与官方满血版 KDD'26 DC-FNCD (n_perm=200) 公平对比
│   ├── run_sota_dcfncd_binary.py         ← 原生二值因果图下与官方满血版 KDD'26 DC-FNCD (n_perm=200) 对比（界定模态边界）
│   ├── run_real_clinical_ood.py          ← 合规前向临床真实数据 OOD（UCI 四医院 Direct K=3 / Ward K=9 / Complete-10 + Diabetes）
│   ├── verify_theory_and_phase.py        ← Theorem 1 (H1/H0)、Theorem 2(a) 双边门控、Theorem 2(b) EB 零负迁移蒙特卡洛验证
│   └── plot_paper_figures.py             ← 100% 数据驱动（零硬编码）生成 4 张 300DPI PNG + 矢量 PDF 论文图
├── results/                              ← 脚本自动生成的 V3 正式 CSV / JSON 结果文件
├── docs/                                 ← 研究报告、理论证明、正式实验表与高清配图
│   ├── idea_report.md                    ← V3 完整动机、数学方法、适用边界与实证总结
│   ├── theoretical_analysis.md           ← Prop. 0、Theorem 1 (含稀疏 H0 校准)、双边 Theorem 2、全链路 SecAgg Prop. 3
│   ├── paper_experiment_tables.md        ← 全部正式实验大表（100% 自动核对自 results/ CSV）
│   └── figures/                          ← 4 张出版级高清图表 (.png & .pdf)
├── archive_v2/                           ← 旧版 V2 脚本、CSV 与先验备份（只读留痕，与 V3 隔离）
├── requirements.txt                      ← 完整 Python 依赖版本锁定清单
└── ideas/                                ← 选题演进与全部实验/审计过程留痕
```

---

## 快速复现指南

统一使用工作区共享虚拟环境 `E:\因果研究\repro\.venv\Scripts\python.exe`（依赖清单见 `requirements.txt`；无需联网即可利用 `data/priors/v3_mb_priors_auditable.json` 完整复现全部表格与图表）：

```powershell
# 1. 运行标准 45 目标 + 零泄漏 39 目标 + CHILD 乱序配对 + K=5..30 微孤岛扩展主实验
& "E:\因果研究\repro\.venv\Scripts\python.exe" "E:\因果研究\新idea尝试\experiments\run_benchmark_suite.py"

# 2. 运行连续非线性 SEM 与原生二值图上的官方满血版 KDD 2026 DC-FNCD (n_perm=200) 双模态对比
& "E:\因果研究\repro\.venv\Scripts\python.exe" "E:\因果研究\新idea尝试\experiments\run_sota_dcfncd.py"
& "E:\因果研究\repro\.venv\Scripts\python.exe" "E:\因果研究\新idea尝试\experiments\run_sota_dcfncd_binary.py"

# 3. 运行零泄漏前向临床真实数据（UCI 跨国四医院 + Diabetes 1年进展）OOD 评测
& "E:\因果研究\repro\.venv\Scripts\python.exe" "E:\因果研究\新idea尝试\experiments\run_real_clinical_ood.py"

# 4. 运行 Theorem 1 (H1/H0) & Theorem 2 双边门控/EB 零负迁移蒙特卡洛核验，并一键绘制 4 张高清论文图
& "E:\因果研究\repro\.venv\Scripts\python.exe" "E:\因果研究\新idea尝试\experiments\verify_theory_and_phase.py"
& "E:\因果研究\repro\.venv\Scripts\python.exe" "E:\因果研究\新idea尝试\experiments\plot_paper_figures.py"
```

---

## 核心演进里程碑索引

| 日期 | 关键记录 | 核心结论 |
|---|---|---|
| 2026-11-24 | [选题B1评估](ideas/2026-11-24-选题B1评估.md) / [方向A核查](ideas/2026-11-24-方向A核查.md) | 排除集中式撞车路线，锁定“联邦因果 + LLM 语义先验”开放交叉点 |
| 2026-11-26 | [先验质量阈值](ideas/2026-11-26-先验质量阈值.md) / [DeepSeek描述版可行](ideas/2026-11-26-DeepSeek描述版可行.md) | 确立强语义模型 + 词典描述作为零数据先验源的基本可行性 |
| 2026-12-04 (V2) | [前沿验证与FedQ-Prior定型](ideas/2026-12-04-前沿验证与FedQ-Prior定型.md) | 提出 1-df CMH + Cochran's Q 初版原型；经外部红队审计暴露 7 项致命漏洞 |
| **2026-12-04 (V3)** | **[V3 Clean-Room 重构与红队闭环](ideas/2026-12-04-V3重构与红队闭环.md)** | **全面重构为 `FedEB-MB`（统一 MB + 容差 SecAgg 门控 + 经验贝叶斯预算守恒加权 + 满血双模态 `DC-FNCD` 对比 + 零泄漏前向临床 OOD + 92 条 JSONL 原始日志），7 项致命 / 9 项 Major / 8 项 Minor 全部闭环** |
