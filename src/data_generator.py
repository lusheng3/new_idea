"""Unbiased Randomized DAG Data Generators (V3 Clean-Room).

Directly addresses Red-Team findings F2, F4, and F5:
- Eliminates tailored "exactly 1 alphabetically-first weak parent per target"!
- Natural random edge weight mixture: every edge in the graph independently draws
  a weak or moderate-strong magnitude (so targets naturally have 0, 1, or multiple weak edges
  across parents, children, and spouses!).
- Supports Continuous Latent SEM generation (`generate_continuous_sem_clients`) so continuous
  nonlinear baselines like KDD'26 `DC-FNCD` receive native continuous data while discrete
  methods receive federated-quantile binarized data (100% fair comparison!).
- Supports true-feature amplitude heterogeneity across clients (`amp_hetero > 0`) to rigorously
  verify that the homogeneity gate does NOT falsely reject true MB members!
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Sequence, Set, Tuple

import numpy as np


def parse_bif(path: Path) -> Dict[str, List[str]]:
    text = path.read_text(encoding="utf-8")
    parents: Dict[str, List[str]] = {}
    for match in re.finditer(r"probability\s*\(\s*([^\s|()]+)\s*(?:\|\s*([^()]*?))?\s*\)", text):
        child = match.group(1)
        ps = [p.strip() for p in match.group(2).split(",")] if match.group(2) else []
        parents[child] = ps
    return parents


def topo_order(parents: Dict[str, List[str]]) -> List[str]:
    nodes = set(parents) | {p for ps in parents.values() for p in ps}
    order: List[str] = []
    seen: Set[str] = set()
    while len(seen) < len(nodes):
        for n in sorted(nodes):
            if n not in seen and all(p in seen for p in parents.get(n, [])):
                order.append(n)
                seen.add(n)
                break
    return order


def compute_mb(target: str, parents: Dict[str, List[str]]) -> Set[str]:
    children = [n for n, ps in parents.items() if target in ps]
    mb = set(parents.get(target, [])) | set(children)
    for c in children:
        mb |= set(parents.get(c, []))
    mb.discard(target)
    return mb


def compute_pc(target: str, parents: Dict[str, List[str]]) -> Set[str]:
    children = [n for n, ps in parents.items() if target in ps]
    return set(parents.get(target, [])) | set(children)


def sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


def f1_score_pr(p: float, r: float) -> float:
    return 2.0 * p * r / (p + r) if (p + r) > 0 else 0.0


def eval_set_f1(sel_idx: Set[int], feature_names: Sequence[str], truth_names: Set[str]) -> Tuple[float, float, float]:
    sel_names = {feature_names[j] for j in sel_idx}
    tp = len(sel_names & truth_names)
    p = tp / len(sel_names) if sel_names else 0.0
    r = tp / len(truth_names) if truth_names else 0.0
    return f1_score_pr(p, r), p, r


def sample_natural_dag_weights(
    parents: Dict[str, List[str]],
    seed: int,
    weak_prob: float = 0.40,
) -> Dict[Tuple[str, str], float]:
    """Unbiased global edge-weight sampling (independent of which target is evaluated!).

    Every edge independently draws weak magnitude U[0.22, 0.42] with probability `weak_prob`,
    else moderate-strong magnitude U[0.65, 1.25], with 30% negative protective signs.
    """
    rng = np.random.default_rng(seed + 17001)
    weights: Dict[Tuple[str, str], float] = {}
    for child in sorted(parents):
        for p in sorted(set(parents[child])):
            sign = float(rng.choice([-1.0, 1.0], p=[0.30, 0.70]))
            if rng.random() < weak_prob:
                mag = float(rng.uniform(0.22, 0.42))
            else:
                mag = float(rng.uniform(0.65, 1.25))
            weights[(p, child)] = sign * mag
    return weights


def generate_natural_binary_client(
    parents: Dict[str, List[str]],
    order: List[str],
    base_weights: Dict[Tuple[str, str], float],
    n: int,
    rng: np.random.Generator,
    intercept_shift: float = 0.0,
    amp_hetero: float = 0.15,
) -> Dict[str, np.ndarray]:
    """Generate binary client observations WITH mild true-effect amplitude heterogeneity (+/- `amp_hetero`)
    and intercept/covariate shift across clients!
    """
    vals: Dict[str, np.ndarray] = {}
    # Client-specific mild same-sign amplitude multiplier (tests Assumption 2' honesty!)
    for node in order:
        ps = parents.get(node, [])
        if not ps:
            vals[node] = rng.binomial(1, sigmoid(intercept_shift), size=n).astype(float)
            continue
        logit = np.full(n, intercept_shift * 0.5)
        for p in ps:
            mult = float(rng.uniform(1.0 - amp_hetero, 1.0 + amp_hetero)) if amp_hetero > 0 else 1.0
            logit = logit + (base_weights[(p, node)] * mult) * (vals[p] - 0.5)
        if len(ps) >= 2:
            # Mild nonlinear synergy on multi-parent mechanisms
            logit = logit + 0.35 * (vals[ps[0]] - 0.5) * (vals[ps[1]] - 0.5)
        vals[node] = rng.binomial(1, sigmoid(logit)).astype(float)
    return vals


def generate_continuous_sem_client(
    parents: Dict[str, List[str]],
    order: List[str],
    base_weights: Dict[Tuple[str, str], float],
    n: int,
    rng: np.random.Generator,
    shift: float = 0.0,
    amp_hetero: float = 0.10,
) -> Dict[str, np.ndarray]:
    """Generate native CONTINUOUS nonlinear SEM client data (additive noise + tanh nonlinearity)
    for 100% fair comparison against continuous nonlinear causal discovery baselines (KDD'26 DC-FNCD)!
    """
    vals: Dict[str, np.ndarray] = {}
    for node in order:
        ps = parents.get(node, [])
        eps = rng.normal(0.0, 0.85, size=n)
        if not ps:
            vals[node] = shift + eps
            continue
        signal = np.full(n, shift * 0.3)
        for p in ps:
            mult = float(rng.uniform(1.0 - amp_hetero, 1.0 + amp_hetero)) if amp_hetero > 0 else 1.0
            # Mild smooth nonlinear link: linear + 0.25*tanh(x)
            xp = vals[p]
            signal = signal + (base_weights[(p, node)] * mult) * (0.75 * xp + 0.35 * np.tanh(xp))
        vals[node] = signal + eps
    return vals
