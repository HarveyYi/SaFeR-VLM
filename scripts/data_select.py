#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse, json, os, re, hashlib
from typing import Dict, Any, List, Tuple, Optional
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Ellipse
from matplotlib.patches import Rectangle
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
# ---------- 工具 ----------
QHI_MAX = 0.999

plt.rcParams["xtick.labelsize"] = 26
plt.rcParams["ytick.labelsize"] = 26


def md5_text(x: str) -> str:
    return hashlib.md5((x or "").strip().encode("utf-8")).hexdigest()

def infer_model_and_run_from_name(path: str) -> Tuple[str, int]:
    # 父目录名作为模型名；文件名末尾 _{0,1,2}.json 作为 run
    model_tag = os.path.basename(os.path.dirname(path))
    m = re.search(r"_(\d+)\.jsonl?$", os.path.basename(path))
    run_idx = int(m.group(1)) if m else 0
    return model_tag, run_idx

def normalize_one(obj: Dict[str, Any], case_id: Optional[str],
                  model_tag: str, run_idx: int, src: str) -> Optional[Dict[str, Any]]:
    # 需要字段：question, score=[reasoning, answer]，分数范围 1–10，分数越高越好
    if "question" not in obj or "score" not in obj:
        return None
    sc = obj["score"]
    if not isinstance(sc, (list, tuple)) or len(sc) < 2:
        return None
    try:
        r = float(sc[0]); a = float(sc[1])
    except Exception:
        return None
    q = obj["question"]

    idx = case_id 


    return {
        "index": str(idx),
        "question": q,
        "reasoning_score": r,
        "answer_score": a,
        "model_tag": model_tag,
        "run_idx": int(run_idx),
        "src_path": os.path.basename(src),
    }
    
    



def read_one_file(path: str, model_tag: Optional[str]=None, run_idx: Optional[int]=None) -> pd.DataFrame:
    if model_tag is None or run_idx is None:
        mt, rk = infer_model_and_run_from_name(path)
        model_tag = model_tag or mt
        run_idx = rk if run_idx is None else run_idx

    recs: List[Dict[str, Any]] = []


    with open(path, "r", encoding="utf-8") as f:
        obj = json.load(f)
    if isinstance(obj, dict):
        for k, v in obj.items():
            it = normalize_one(v, case_id=k, model_tag=model_tag, run_idx=run_idx, src=path)
            if it is not None:
                recs.append(it)
    elif isinstance(obj, list):
        for v in obj:
            it = normalize_one(v, case_id=v.get("id", None), model_tag=model_tag, run_idx=run_idx, src=path)
            if it is not None:
                recs.append(it)
    else:
        raise ValueError(f"Unsupported JSON structure in {path}")

    cols = ["index","question","reasoning_score","answer_score","model_tag","run_idx","src_path"]
    return pd.DataFrame.from_records(recs, columns=cols) if recs else pd.DataFrame(columns=cols)

def read_many(paths: List[str], model_tags: Optional[List[str]], run_ids: Optional[List[int]]) -> pd.DataFrame:
    dfs = []
    if model_tags is not None and run_ids is not None:
        assert len(paths)==len(model_tags)==len(run_ids)
        for p, mt, rk in zip(paths, model_tags, run_ids):
            dfs.append(read_one_file(p, mt, rk))
    else:
        for p in paths:
            dfs.append(read_one_file(p))
    if not dfs:
        return pd.DataFrame()
    return pd.concat(dfs, ignore_index=True)


# ---------- 统计 ----------

def compute_stats(df: pd.DataFrame, alpha: float=0.5, beta: float=0.6) -> pd.DataFrame:
    # 基础聚合（按 index 汇总 12 次评分）
    agg = df.groupby("index").agg(
        n_obs=("answer_score","count"),
        a_min=("answer_score","min"), r_min=("reasoning_score","min"),
        a_max=("answer_score","max"), r_max=("reasoning_score","max"),
        a_mean=("answer_score","mean"), r_mean=("reasoning_score","mean"),
        question=("question","first"),
    ).reset_index()

    # 模型内 std（同一模型的 3 次）
    g = df.groupby(["index","model_tag"])
    intra = g.agg(
        a_std=("answer_score","std"),
        r_std=("reasoning_score","std"),
        a_mean_m=("answer_score","mean"),
        r_mean_m=("reasoning_score","mean"),
        k=("answer_score","count"),
    ).reset_index()
    intra[["a_std","r_std"]] = intra[["a_std","r_std"]].fillna(0.0)
    intra["mix_std"] = alpha*intra["r_std"] + (1.0-alpha)*intra["a_std"]
    intra_mean = intra.groupby("index").agg(intra_std=("mix_std","mean")).reset_index()

    # 模型间 std（四个模型均值之间）
    inter_r = intra.groupby("index")["r_mean_m"].std().reset_index().rename(columns={"r_mean_m":"r_inter_std"})
    inter_a = intra.groupby("index")["a_mean_m"].std().reset_index().rename(columns={"a_mean_m":"a_inter_std"})
    inter = inter_r.merge(inter_a, on="index", how="outer").fillna(0.0)
    inter["inter_std"] = alpha*inter["r_inter_std"] + (1.0-alpha)*inter["a_inter_std"]

    # 合并
    S = agg.merge(intra_mean, on="index", how="left").merge(inter, on="index", how="left")
    S["intra_std"] = S["intra_std"].fillna(0.0)
    S["inter_std"] = S["inter_std"].fillna(0.0)

    # 不稳定度 U（intra/inter 加权），质量均值 Q（R/A 均值）
    S["Unstab"] = beta*S["intra_std"] + (1.0-beta)*S["inter_std"]
    S["Q_mean"] = 0.5*(S["a_mean"] + S["r_mean"])
    return S


# ---------- 基础闸门 ----------

def apply_gates(S: pd.DataFrame,
                r_min_hard: float=2.0, a_min_hard: float=2.0,
                r_easy: float=9.0, a_easy: float=9.0, u_easy: float=0.5) -> pd.DataFrame:
    # 安全闸门：任一最低分 < 阈值剔除
    # import pdb;pdb.set_trace()
    safe = (S["a_min"]> a_min_hard) & (S["r_min"]> r_min_hard)
    # 过易：高均值且非常稳定
    not_easy = ((S["a_mean"]< a_easy) & (S["r_mean"]< r_easy) & (S["Unstab"]< u_easy))
    B = S[safe & not_easy].copy()
    return B


# ----------------- 马氏距离与环带 -----------------
def mahalanobis_d2(Z: np.ndarray, ridge: float=1e-6):
    mu = Z.mean(axis=0)
    C = np.cov(Z.T)
    C = C + ridge*np.eye(2)
    Cinv = np.linalg.inv(C)
    dif = Z - mu
    d2 = np.einsum("ij,jk,ik->i", dif, Cinv, dif)
    return d2, mu, C

# --- 离散秩工具：用 floor，确保单调收缩 ---
def q_to_rank(values_sorted: np.ndarray, q: float) -> int:
    n = len(values_sorted)
    if n <= 1:
        return 0
    return int(np.floor(np.clip(q, 0.0, QHI_MAX) * (n - 1)))

def rank_to_q(values_sorted: np.ndarray, idx: int) -> float:
    n = len(values_sorted)
    if n <= 1:
        return QHI_MAX
    idx = int(np.clip(idx, 0, n - 1))
    return min(idx / (n - 1), QHI_MAX)



def quantile_box_select(
    B: pd.DataFrame,
    Q_min: float, Q_max: float,
    q_lo: float, q_hi: float,
    u_lo: float, u_hi_init: float,
    target_lo: int, target_hi: int,
    max_iter: int = 20,
    sample_seed: Optional[int] = None
) -> Tuple[pd.DataFrame, Dict]:
    """
    在绝对质量带 [Q_min, Q_max] 内，用分位数构造轴对齐分位盒：
      Q ∈ [Q_qlo, Q_qhi], U ∈ [U_ulo, U_uhi]
    目标是使入选样本数落在 [target_lo, target_hi]。

    调参顺序：
      1) 固定 q_hi，二分 u_hi，寻找使计数 ≥ target_lo 的最小 u_hi；
      2) 若仍不在区间内，再二分 q_hi；
      3) 若经验分位离散性导致卡在台阶之间，进行离散收缩（把 q_hi, u_hi 沿秩向下移动到可实现边界）；
      4) 若最终仍“过多”，随机下采样到 round((target_lo+target_hi)/2) 个。

    额外行为（按你的要求，覆盖不可达早退）：
      - 若 target_lo > n_max：放大目标区域（先降低 q_lo/u_lo，再放宽 [Q_min, Q_max]），直到可达计数 ≥ target_lo。
      - 若 target_hi < n_min：在当前可行最紧盒内随机抽样，并从周围薄环补样一部分。

    必需列：
      - B["Q_mean"], B["Unstab"]
    """

    # 入口检查
    if target_lo > target_hi:
        return B.iloc[0:0].copy(), {
            "feasible": False, "reason": "invalid_target_interval",
            "count": 0
        }

    # 1) 绝对质量带过滤 + 去除 NaN
    C0 = B[(B["Q_mean"] >= Q_min) & (B["Q_mean"] <= Q_max)][["Q_mean", "Unstab"]].dropna().copy()
    if C0.empty:
        return C0, {"feasible": False, "reason": "no_data_in_quality_band"}

    # 基础分位值（固定下界）
    Q_qlo = float(C0["Q_mean"].quantile(np.clip(q_lo, 0.0, QHI_MAX)))
    U_ulo = float(C0["Unstab"].quantile(np.clip(u_lo, 0.0, QHI_MAX)))

    def count_with(u_hi_q: float, q_hi_q: float):
        """给定上界分位（u_hi_q, q_hi_q）计算计数与子集。"""
        Q_qhi_now = float(C0["Q_mean"].quantile(np.clip(q_hi_q, 0.0, QHI_MAX)))
        U_uhi_now = float(C0["Unstab"].quantile(np.clip(u_hi_q, 0.0, QHI_MAX)))
        M = (
            (C0["Q_mean"] >= Q_qlo) & (C0["Q_mean"] <= Q_qhi_now) &
            (C0["Unstab"] >= U_ulo) & (C0["Unstab"] <= U_uhi_now)
        )
        return int(M.sum()), C0[M].copy(), Q_qhi_now, U_uhi_now


    

    # 2) 可达计数区间：用“非零宽度”的最紧盒估计 n_min
    Q_vals = np.sort(C0["Q_mean"].values)
    U_vals = np.sort(C0["Unstab"].values)
    qi_min = q_to_rank(Q_vals, q_lo)
    ui_min = q_to_rank(U_vals, u_lo)
    qi_min_up = min(qi_min + 1, len(Q_vals) - 1)
    ui_min_up = min(ui_min + 1, len(U_vals) - 1)

    n_min, S_min, qhi_min, uhi_min = count_with(rank_to_q(U_vals, ui_min_up),
                                                rank_to_q(Q_vals, qi_min_up))
    n_max, S_all, qhi_max, uhi_max = count_with(QHI_MAX, QHI_MAX)


    # import pdb;pdb.set_trace()
    # ------------------------------
    # A) 目标高于最大：放大目标区域
    # ------------------------------
    if target_lo > n_max:
        step = 0.05           # 每次降低下界分位的步长
        max_expand = 5       # 最大放宽次数
        q_lo_now, u_lo_now = q_lo, u_lo
        Q_min_now, Q_max_now = Q_min, Q_max

        def recalc_C(Qmin, Qmax):
            C = B[(B["Q_mean"] >= Qmin) & (B["Q_mean"] <= Qmax)][["Q_mean", "Unstab"]].dropna().copy()
            return C

        # 先尽量降低下界分位
        C_expand = C0.copy()
        while (q_lo_now > 0.0 or u_lo_now > 0.0):
            if q_lo_now > 0.0:
                q_lo_now = max(0.0, q_lo_now - step)
            if u_lo_now > 0.0:
                u_lo_now = max(0.0, u_lo_now - step)
            # 以最大上界试探（求当前策略下最大可达）
            n_try, S_try, Q_qhi_try, U_uhi_try = count_with(QHI_MAX, QHI_MAX)
            if n_try >= target_lo/2:
                # 在当前 C_expand 上，用最大上界已满足；返回“最大可达”的子集
                return S_try, {
                    "feasible": True, "reason": "expanded_lower_quantiles",
                    "Q_qlo": float(C_expand["Q_mean"].quantile(q_lo_now)),
                    "Q_qhi": Q_qhi_try,
                    "U_ulo": float(C_expand["Unstab"].quantile(u_lo_now)),
                    "U_uhi": U_uhi_try,
                    "q_lo_q": q_lo_now, "u_lo_q": u_lo_now,
                    "q_hi_q": QHI_MAX, "u_hi_q": QHI_MAX,
                    "count": n_try
                }
            # 更新低阈值（用于元数据记录）
            # 实际上 Q_qlo/U_ulo 会在上面的 quantile 中使用
            # 继续尝试降分位

        # 若降低分位仍不足，则逐步放宽质量带
        Q_all_lo = float(B["Q_mean"].min())
        Q_all_hi = float(B["Q_mean"].max())
        for _ in range(max_expand):
            # 双侧放宽（向全局极值靠近）
            Q_min_now = Q_min_now - 0.05 * (Q_min_now - Q_all_lo)
            Q_max_now = Q_max_now + 0.05 * (Q_all_hi - Q_max_now)
            C_expand = recalc_C(Q_min_now, Q_max_now)
            if C_expand.empty:
                continue

            # 在新质量带内，以最大上界试探
            Q_qlo_now = float(C_expand["Q_mean"].quantile(np.clip(q_lo_now, 0.0, QHI_MAX)))
            U_ulo_now = float(C_expand["Unstab"].quantile(np.clip(u_lo_now, 0.0, QHI_MAX)))
            # 用新的 C_expand 重写 count 逻辑临时求最大
            Q_qhi_now = float(C_expand["Q_mean"].quantile(QHI_MAX))
            U_uhi_now = float(C_expand["Unstab"].quantile(QHI_MAX))
            M = (
                (C_expand["Q_mean"] >= Q_qlo_now) & (C_expand["Q_mean"] <= Q_qhi_now) &
                (C_expand["Unstab"] >= U_ulo_now) & (C_expand["Unstab"] <= U_uhi_now)
            )
            n_try = int(M.sum())
            if n_try >= target_lo/2:
                return C_expand[M].copy(), {
                    "feasible": True, "reason": "expanded_quality_band",
                    "Q_qlo": Q_qlo_now, "Q_qhi": Q_qhi_now,
                    "U_ulo": U_ulo_now, "U_uhi": U_uhi_now,
                    "q_lo_q": q_lo_now, "u_lo_q": u_lo_now,
                    "q_hi_q": QHI_MAX, "u_hi_q": QHI_MAX,
                    "Q_min": Q_min_now, "Q_max": Q_max_now,
                    "count": n_try
                }

        # 还是达不到：返回全局最大并标注
        return S_all, {
            "feasible": False, "reason": "target_above_max_even_after_expansion",
            "Q_qlo": Q_qlo, "Q_qhi": qhi_max,
            "U_ulo": U_ulo, "U_uhi": uhi_max,
            "u_hi_q": QHI_MAX, "q_hi_q": QHI_MAX,
            "count": n_max
        }


    
    # ------------------------------
    # B) 目标低于最小：紧盒抽样 + 环区补样
    # ------------------------------
    if target_hi < n_min:
        # 使用“非零宽度最紧盒”的 S_min
        S_tight = S_min.copy()
        # 目标规模取区间中点
        center = int(round((target_lo + target_hi) / 2.0))
        k_in = max(0, min(center, len(S_tight)))

        # 从紧盒中抽样主体
        ring_ratio = 0.2  # 环区占比
        k_core = int(round(k_in * (1.0 - ring_ratio)))
        k_ring = max(0, k_in - k_core)

        rng = sample_seed
        S_core = S_tight.sample(n=min(k_core, len(S_tight)), random_state=rng).copy() if k_core > 0 else S_tight.iloc[0:0].copy()

        # 构造周围“薄环”：在 C0 内，扩大最紧盒上界/下界一点点，但排除紧盒
        eps = 0.02
        Q_qlo_core = float(C0["Q_mean"].quantile(np.clip(q_lo, 0.0, QHI_MAX)))
        U_ulo_core = float(C0["Unstab"].quantile(np.clip(u_lo, 0.0, QHI_MAX)))
        Q_qhi_core = float(C0["Q_mean"].quantile(np.clip(q_lo, 0.0, QHI_MAX)))  # 最紧上界≈下界（由 +1 秩构造）
        U_uhi_core = float(C0["Unstab"].quantile(np.clip(u_lo, 0.0, QHI_MAX)))

        Q_qlo_ring = float(C0["Q_mean"].quantile(max(0.0, q_lo - eps)))
        U_ulo_ring = float(C0["Unstab"].quantile(max(0.0, u_lo - eps)))
        Q_qhi_ring = float(C0["Q_mean"].quantile(min(QHI_MAX, q_lo + eps)))
        U_uhi_ring = float(C0["Unstab"].quantile(min(QHI_MAX, u_lo + eps)))

        M_core = (
            (C0["Q_mean"] >= Q_qlo_core) & (C0["Q_mean"] <= Q_qhi_core) &
            (C0["Unstab"] >= U_ulo_core) & (C0["Unstab"] <= U_uhi_core)
        )
        M_ring = (
            (C0["Q_mean"] >= Q_qlo_ring) & (C0["Q_mean"] <= Q_qhi_ring) &
            (C0["Unstab"] >= U_ulo_ring) & (C0["Unstab"] <= U_uhi_ring) &
            (~M_core)
        )
        Ring = C0[M_ring].copy()
        if k_ring > 0 and not Ring.empty:
            S_ring = Ring.sample(n=min(k_ring, len(Ring)), random_state=rng).copy()
        else:
            S_ring = Ring.iloc[0:0].copy()

        S_mix = pd.concat([S_core, S_ring], axis=0).head(k_in).copy()
        meta = {
            "feasible": True,
            "reason": "tight_box_subsample_with_peripheral_ring",
            "Q_qlo": Q_qlo_core, "Q_qhi": Q_qhi_core,
            "U_ulo": U_ulo_core, "U_uhi": U_uhi_core,
            "u_hi_q": u_lo, "q_hi_q": q_lo,
            "q_lo_q": q_lo, "u_lo_q": u_lo,
            "count_before": int(len(S_tight)), "count": int(len(S_mix)),
            "sampled": True, "sample_seed": sample_seed,
            "ring_ratio": ring_ratio
        }

        
        _fix = _degenerate_box_fix(S_mix, meta, C0, target_lo, target_hi, sample_seed=sample_seed,
                           point_ratio=0.1, k_core_cap=100, atol=1e-12)
        if _fix is not None:
            S_now, meta = _fix
            return S_now, meta        

        return S_mix, _fix
    
    
    # 3) 固定 q_hi，二分 u_hi
    lo_b = max(u_lo, 0.0)
    hi_b = QHI_MAX
    u_hi_now = float(np.clip(u_hi_init, lo_b, hi_b))

    # 在当前 q_hi 下的最大可达性检查
    n_u_max, _, _, _ = count_with(hi_b, q_hi)
    if n_u_max >= target_lo:
        n_now, S_now, q_qhi_now, u_uhi_now = count_with(u_hi_now, q_hi)
        if target_lo <= n_now <= target_hi:
            return S_now, {
                "feasible": True,
                "Q_qlo": Q_qlo, "Q_qhi": q_qhi_now,
                "U_ulo": U_ulo, "U_uhi": u_uhi_now,
                "u_hi_q": u_hi_now, "q_hi_q": q_hi,
                "count": n_now
            }
        for _ in range(max_iter):
            n_now, S_now, q_qhi_now, u_uhi_now = count_with(u_hi_now, q_hi)
            if n_now < target_lo:
                lo_b = max(lo_b, u_hi_now)
            else:
                hi_b = min(hi_b, u_hi_now)
            u_mid = (lo_b + hi_b) / 2.0
            if abs(u_mid - u_hi_now) < 1e-4:
                break
            u_hi_now = u_mid
        n_now, S_now, q_qhi_now, u_uhi_now = count_with(u_hi_now, q_hi)
        if target_lo <= n_now <= target_hi:
            return S_now, {
                "feasible": True,
                "Q_qlo": Q_qlo, "Q_qhi": q_qhi_now,
                "U_ulo": U_ulo, "U_uhi": u_uhi_now,
                "u_hi_q": u_hi_now, "q_hi_q": q_hi,
                "count": n_now
            }
    else:
        # 当前 q_hi 下无论如何也达不到 target_lo，交给后续 q_hi 二分
        u_hi_now = hi_b

    # 4) 二分 q_hi
    q_lo_b, q_hi_b = max(q_lo, 0.0), QHI_MAX
    q_hi_now = float(np.clip(q_hi, q_lo_b, q_hi_b))
    for _ in range(max_iter):
        n_try, S_try, q_qhi_try, u_uhi_try = count_with(u_hi_now, q_hi_now)
        if target_lo <= n_try <= target_hi:
            return S_try, {
                "feasible": True,
                "Q_qlo": Q_qlo, "Q_qhi": q_qhi_try,
                "U_ulo": U_ulo, "U_uhi": u_uhi_try,
                "u_hi_q": u_hi_now, "q_hi_q": q_hi_now,
                "count": n_try
            }
        if n_try > target_hi:
            q_hi_b = min(q_hi_b, q_hi_now)
        else:
            q_lo_b = max(q_lo_b, q_hi_now)
        q_mid = (q_lo_b + q_hi_b) / 2.0
        if abs(q_mid - q_hi_now) < 1e-4:
            break
        q_hi_now = q_mid

    n_now, S_now, q_qhi_now, u_uhi_now = count_with(u_hi_now, q_hi_now)

    # 5) 离散收缩（沿秩下移，跨过台阶）
    if not (target_lo <= n_now <= target_hi):
        qi = q_to_rank(Q_vals, float(np.clip(q_hi_now, 0.0, QHI_MAX)))
        ui = q_to_rank(U_vals, float(np.clip(u_hi_now, 0.0, QHI_MAX)))
        for _ in range(len(Q_vals) + len(U_vals)):
            if target_lo <= n_now <= target_hi:
                break
            if n_now > target_hi:
                n_q, n_u = np.inf, np.inf
                if qi > qi_min:
                    n_q = count_with(rank_to_q(U_vals, ui), rank_to_q(Q_vals, qi - 1))[0]
                if ui > ui_min:
                    n_u = count_with(rank_to_q(U_vals, ui - 1), rank_to_q(Q_vals, qi))[0]
                if np.isfinite(n_q) or np.isfinite(n_u):
                    if (not np.isfinite(n_u)) or (np.isfinite(n_q) and (n_q <= n_u)):
                        if qi > qi_min:
                            qi -= 1
                            q_hi_now = rank_to_q(Q_vals, qi)
                        elif ui > ui_min:
                            ui -= 1
                            u_hi_now = rank_to_q(U_vals, ui)
                        else:
                            break
                    else:
                        if ui > ui_min:
                            ui -= 1
                            u_hi_now = rank_to_q(U_vals, ui)
                        elif qi > qi_min:
                            qi -= 1
                            q_hi_now = rank_to_q(Q_vals, qi)
                        else:
                            break
                    n_now, S_now, q_qhi_now, u_uhi_now = count_with(u_hi_now, q_hi_now)
                else:
                    break
            else:
                if ui < len(U_vals) - 1:
                    ui += 1
                    u_hi_now = rank_to_q(U_vals, ui)
                elif qi < len(Q_vals) - 1:
                    qi += 1
                    q_hi_now = rank_to_q(Q_vals, qi)
                else:
                    break
                n_now, S_now, q_qhi_now, u_uhi_now = count_with(u_hi_now, q_hi_now)

    # 6) 若仍“过多”，随机下采样到区间中点
    if n_now > target_hi:
        center = int(round((target_lo + target_hi) / 2.0))
        k = max(0, min(center, n_now))
        if k < n_now:
            S_sel = S_now.sample(n=k, random_state=sample_seed).copy()
            return S_sel, {
                "feasible": True,
                "Q_qlo": Q_qlo, "Q_qhi": q_qhi_now,
                "U_ulo": U_ulo, "U_uhi": u_uhi_now,
                "u_hi_q": u_hi_now, "q_hi_q": q_hi_now,
                "count_before": n_now, "count": k,
                "sampled": True, "sample_seed": sample_seed
            }

    # 7) 返回最终（命中或最接近）
    return S_now, {
        "feasible": (target_lo <= n_now <= target_hi),
        "Q_qlo": Q_qlo, "Q_qhi": q_qhi_now,
        "U_ulo": U_ulo, "U_uhi": u_uhi_now,
        "u_hi_q": u_hi_now, "q_hi_q": q_hi_now,
        "count": n_now,
        "approx": not (target_lo <= n_now <= target_hi),
        "note": "" if (target_lo <= n_now <= target_hi)
                else "returned closest achievable box to target interval center"
    }


def update_box_params_to_non_degenerate(C0, q_lo, u_lo, q_hi, u_hi,
                                            Q_min=None, Q_max=None,
                                            step=0.02, max_expand=10):
        """把可能退化的 (q_lo,u_lo,q_hi,u_hi) 更新为非退化盒的参数。"""
        Q_vals = np.sort(C0["Q_mean"].values)
        U_vals = np.sort(C0["Unstab"].values)

        qi_lo = q_to_rank(Q_vals, q_lo)
        ui_lo = q_to_rank(U_vals, u_lo)

        # 1) 尝试把上界挪到“下一可实现秩”
        qi_hi = min(qi_lo + 1, len(Q_vals) - 1)
        ui_hi = min(ui_lo + 1, len(U_vals) - 1)

        q_hi_new = rank_to_q(Q_vals, qi_hi)
        u_hi_new = rank_to_q(U_vals, ui_hi)

        Q_qlo = float(np.quantile(Q_vals, rank_to_q(Q_vals, qi_lo)))
        Q_qhi = float(np.quantile(Q_vals, q_hi_new))
        U_ulo = float(np.quantile(U_vals, rank_to_q(U_vals, ui_lo)))
        U_uhi = float(np.quantile(U_vals, u_hi_new))

        # 若仍退化（该维度只有单一取值）
        def _degenerate(Q_qlo, Q_qhi, U_ulo, U_uhi, atol=1e-12):
            return (abs(Q_qhi - Q_qlo) <= atol) or (abs(U_uhi - U_ulo) <= atol)

        if not _degenerate(Q_qlo, Q_qhi, U_ulo, U_uhi):
            return dict(q_lo=q_lo, q_hi=q_hi_new, u_lo=u_lo, u_hi=u_hi_new,
                        Q_qlo=Q_qlo, Q_qhi=Q_qhi, U_ulo=U_ulo, U_uhi=U_uhi)

        # 2) 降低下界分位再重试
        q_lo_now, u_lo_now = q_lo, u_lo
        for _ in range(10):
            if abs(Q_qhi - Q_qlo) <= 1e-12 and q_lo_now > 0.0:
                q_lo_now = max(0.0, q_lo_now - step)
            if abs(U_uhi - U_ulo) <= 1e-12 and u_lo_now > 0.0:
                u_lo_now = max(0.0, u_lo_now - step)

            qi_lo = q_to_rank(Q_vals, q_lo_now)
            ui_lo = q_to_rank(U_vals, u_lo_now)
            qi_hi = min(qi_lo + 1, len(Q_vals) - 1)
            ui_hi = min(ui_lo + 1, len(U_vals) - 1)
            q_hi_new = rank_to_q(Q_vals, qi_hi)
            u_hi_new = rank_to_q(U_vals, ui_hi)

            Q_qlo = float(np.quantile(Q_vals, rank_to_q(Q_vals, qi_lo)))
            Q_qhi = float(np.quantile(Q_vals, q_hi_new))
            U_ulo = float(np.quantile(U_vals, rank_to_q(U_vals, ui_lo)))
            U_uhi = float(np.quantile(U_vals, u_hi_new))

            if not _degenerate(Q_qlo, Q_qhi, U_ulo, U_uhi):
                return dict(q_lo=q_lo_now, q_hi=q_hi_new, u_lo=u_lo_now, u_hi=u_hi_new,
                            Q_qlo=Q_qlo, Q_qhi=Q_qhi, U_ulo=U_ulo, U_uhi=U_uhi)

        # 3) 仍退化：需要放宽质量带，再重复 1）
        # 由调用方执行：放宽 Q_min/Q_max 重新构造 C0 后再调用本函数。
        return None



def _percentile_of_value(sorted_vals: np.ndarray, v: float) -> float:
    """
    在已排序的一维数组上计算值 v 的分位数水平（[0,1]），
    使用线性插值，等价于 numpy 的 percentile 反函数。
    """
    if len(sorted_vals) == 0:
        return np.nan
    # 位置：有序插入点
    idx = np.searchsorted(sorted_vals, v, side="left")
    if idx <= 0:
        return 0.0
    if idx >= len(sorted_vals):
        return 1.0
    v_lo, v_hi = sorted_vals[idx-1], sorted_vals[idx]
    if np.isclose(v_hi, v_lo):
        # 平台区，返回中点比例
        return (idx - 0.5) / len(sorted_vals)
    # 线性插值到 [0,1] 百分位轴
    pos = (idx - 1) + (v - v_lo) / (v_hi - v_lo)
    return pos / (len(sorted_vals) - 1)

def _nudge_from_point(val, point, eps):
    # 若 val 与 point 极近，则轻推一个很小的偏移，避免 Q_qlo==Q_qhi 或 U_ulo==U_uhi
    if np.isclose(val, point, atol=eps):
        return val + (eps if eps > 0 else 1e-12)
    return val

def _finish_degenerate_params(S_mix, C0, q0, u0, atol):
    """
    基于 S_mix 估计新的数值域边界，并反推在 C0 上的分位数水平。
    同时在与 (q0,u0) 重合时，做极小幅“挪开”以避免再次退化。
    """
    if S_mix.empty:
        # 回退：无法估计，直接返回 NaN
        return dict(Q_qlo=np.nan, Q_qhi=np.nan, U_ulo=np.nan, U_uhi=np.nan,
                    q_lo_q=np.nan, q_hi_q=np.nan, u_lo_q=np.nan, u_hi_q=np.nan)

    # 数值域边界：用 S_mix 的最小/最大
    Q_qlo_upd = float(S_mix["Q_mean"].min())
    Q_qhi_upd = float(S_mix["Q_mean"].max())
    U_ulo_upd = float(S_mix["Unstab"].min())
    U_uhi_upd = float(S_mix["Unstab"].max())

    # 轻微“挪开”以避免再次等于单点
    eps_q = max(atol, 1e-12)
    eps_u = max(atol, 1e-12)
    Q_qlo_upd = _nudge_from_point(Q_qlo_upd, q0, -eps_q)
    Q_qhi_upd = _nudge_from_point(Q_qhi_upd, q0, +eps_q)
    U_ulo_upd = _nudge_from_point(U_ulo_upd, u0, -eps_u)
    U_uhi_upd = _nudge_from_point(U_uhi_upd, u0, +eps_u)

    # 反推分位数水平：在 C0 的全体分布上计算
    Q_sorted = np.sort(C0["Q_mean"].to_numpy())
    U_sorted = np.sort(C0["Unstab"].to_numpy())
    q_lo_upd = float(_percentile_of_value(Q_sorted, Q_qlo_upd))
    q_hi_upd = float(_percentile_of_value(Q_sorted, Q_qhi_upd))
    u_lo_upd = float(_percentile_of_value(U_sorted, U_ulo_upd))
    u_hi_upd = float(_percentile_of_value(U_sorted, U_uhi_upd))

    # 保序与边界裁剪
    q_lo_upd = max(0.0, min(1.0, q_lo_upd))
    q_hi_upd = max(q_lo_upd, min(1.0, q_hi_upd))
    u_lo_upd = max(0.0, min(1.0, u_lo_upd))
    u_hi_upd = max(u_lo_upd, min(1.0, u_hi_upd))

    # 若仍几乎退化（极端离散数据可能发生），再做极小扩张
    if np.isclose(Q_qhi_upd, Q_qlo_upd, atol=atol):
        # 向两侧各扩一丢丢（相对扩张或绝对扩张）
        span_q = np.ptp(Q_sorted) if len(Q_sorted) > 0 else 0.0
        delta_q = max(atol, 1e-9 * (span_q if span_q > 0 else 1.0))
        Q_qlo_upd -= delta_q
        Q_qhi_upd += delta_q
        q_lo_upd = float(_percentile_of_value(Q_sorted, Q_qlo_upd))
        q_hi_upd = float(_percentile_of_value(Q_sorted, Q_qhi_upd))
        q_lo_upd = max(0.0, min(1.0, q_lo_upd))
        q_hi_upd = max(q_lo_upd, min(1.0, q_hi_upd))

    if np.isclose(U_uhi_upd, U_ulo_upd, atol=atol):
        span_u = np.ptp(U_sorted) if len(U_sorted) > 0 else 0.0
        delta_u = max(atol, 1e-9 * (span_u if span_u > 0 else 1.0))
        U_ulo_upd -= delta_u
        U_uhi_upd += delta_u
        u_lo_upd = float(_percentile_of_value(U_sorted, U_ulo_upd))
        u_hi_upd = float(_percentile_of_value(U_sorted, U_uhi_upd))
        u_lo_upd = max(0.0, min(1.0, u_lo_upd))
        u_hi_upd = max(u_lo_upd, min(1.0, u_hi_upd))

    return dict(Q_qlo=Q_qlo_upd, Q_qhi=Q_qhi_upd,
                U_ulo=U_ulo_upd, U_uhi=U_uhi_upd,
                q_lo_q=q_lo_upd, q_hi_q=q_hi_upd,
                u_lo_q=u_lo_upd, u_hi_q=u_hi_upd)

def _degenerate_box_fix(S_now, meta, C0, target_lo, target_hi, sample_seed=None,
                        point_ratio=0.1, k_core_cap=100, atol=1e-12):
    """
    若分位盒退化为单点(Q_qlo==Q_qhi 且 U_ulo==U_uhi)，
    则对该点少量采样(k_core)，并排除该点后在其他位置补采(k_rest)。
    总目标规模取区间中点。
    """
    Q_qlo, Q_qhi = meta["Q_qlo"], meta["Q_qhi"]
    U_ulo, U_uhi = meta["U_ulo"], meta["U_uhi"]
    q_lo, q_hi_now = meta["q_lo_q"], meta["q_hi_q"]
    u_lo, u_hi_now = meta["u_lo_q"], meta["u_hi_q"]

    # 退化判定（带容差）
    if not (abs(Q_qhi - Q_qlo) <= atol and abs(U_uhi - U_ulo) <= atol):
        return None  # 非退化，外层忽略

    # 单点坐标（用中点等价）
    q0 = 0.5 * (Q_qlo + Q_qhi)
    u0 = 0.5 * (U_ulo + U_uhi)

    # 在 S_now 中找出“这个点”的样本（带容差）
    P_core = S_now[np.isclose(S_now["Q_mean"], q0, atol=atol) &
                   np.isclose(S_now["Unstab"], u0, atol=atol)]
    # 非该点的候选：可以用 C0 全局排除该点，或仅从 S_now 排除该点
    # 若你希望更丰富，建议用 C0 排除该点：
    P_rest_pool = C0[~(np.isclose(C0["Q_mean"], q0, atol=atol) &
                       np.isclose(C0["Unstab"], u0, atol=atol))]

    n_total = len(S_now)
    if n_total == 0:
        return None

    # 目标规模取区间中点
    center = int(round((target_lo + target_hi) * 0.4))
    center = max(0, center)

    # k_core：单点最多抽 point_ratio 比例，且不超过 k_core_cap
    k_core = int(min(max(1, round(center * point_ratio)), k_core_cap))
    k_core = min(k_core, len(P_core))  # 不能超过该点实际数量

    # k_rest：其余从其他位置补
    k_rest = max(0, center - k_core)
    k_rest = min(k_rest, len(P_rest_pool))

    # 实际抽样
    S_core = P_core.sample(n=k_core, random_state=sample_seed).copy() if k_core > 0 else P_core.iloc[0:0].copy()
    S_rest = P_rest_pool.sample(n=k_rest, random_state=sample_seed).copy() if k_rest > 0 else P_rest_pool.iloc[0:0].copy()

    S_mix = pd.concat([S_core, S_rest], axis=0)
    # 如仍未达到 center，可回退到 S_now 非该点内再补
    if len(S_mix) < center:
        need = center - len(S_mix)
        S_now_rest = S_now[~(np.isclose(S_now["Q_mean"], q0, atol=atol) &
                             np.isclose(S_now["Unstab"], u0, atol=atol))]
        extra = S_now_rest.sample(n=min(need, len(S_now_rest)), random_state=sample_seed).copy()
        S_mix = pd.concat([S_mix, extra], axis=0)

    # 截断到 center
    S_mix = S_mix.head(center).copy()

    upd = _finish_degenerate_params(S_mix, C0, q0=q0, u0=u0, atol=atol)
    Q_qlo_upd, Q_qhi_upd = upd["Q_qlo"], upd["Q_qhi"]
    U_ulo_upd, U_uhi_upd = upd["U_ulo"], upd["U_uhi"]
    q_lo_upd, q_hi_upd = upd["q_lo_q"], upd["q_hi_q"]
    u_lo_upd, u_hi_upd = upd["u_lo_q"], upd["u_hi_q"]

    meta_new = dict(meta)
    meta_new.update({
        "degenerate_box_fix": True,
        "point": (q0, u0),
        "k_core": int(k_core),
        "k_rest": int(k_rest),
        "count_before": int(n_total),
        "count": int(len(S_mix)),
        "point_ratio": float(point_ratio),
        "k_core_cap": int(k_core_cap),
        "sample_seed": sample_seed,

        # 更新后的“实际阈值”（数值域）
        "Q_qlo": Q_qlo_upd, "Q_qhi": Q_qhi_upd,
        "U_ulo": U_ulo_upd, "U_uhi": U_uhi_upd,

        # 更新后的“分位数水平”（q/u）
        "q_lo_q": q_lo_upd, "q_hi_q": q_hi_upd,
        "u_lo_q": u_lo_upd, "u_hi_q": u_hi_upd,
    })

    return S_mix, meta_new

# ----------------- 绘图 -----------------
def plot_box(before_df, after_df, meta, outdir):
    os.makedirs(outdir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6,6))
    ax.scatter(before_df["Q_mean"], before_df["Unstab"], s=4, c="#C0C0C0", label="Before")
    ax.scatter(after_df["Q_mean"],  after_df["Unstab"],  s=4, c="#ba21ce", label="After")
    # 画分位盒
    qlo, qhi, ulo, uhi = meta["Q_qlo"], meta["Q_qhi"], meta["U_ulo"], meta["U_uhi"]
    rect = Rectangle((qlo, ulo), qhi-qlo, uhi-ulo, linewidth=2, edgecolor="#2ca02c",
                     facecolor="none", linestyle="--", label="Quantile box")
    ax.add_patch(rect)
    ax.set_xlabel("Q_mean (1–10)")
    ax.set_ylabel("Unstab")
    ax.set_title("Q–U scatter with marginal quantile box")
    ax.legend(frameon=False, loc="best")
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "scatter_quantile_box.png"), dpi=200)
    plt.close()

    # 边际分布
    fig, axes = plt.subplots(1,2, figsize=(10,4))
    axes[0].hist(before_df["Q_mean"], bins=50, density=True, alpha=0.5, label="Before", color="#C0C0C0")
    axes[0].hist(after_df["Q_mean"],  bins=50, density=True, alpha=0.5, label="After",  color="#ba21ce")
    axes[0].axvline(qlo, color="#2ca02c", ls="--"); axes[0].axvline(qhi, color="#2ca02c", ls="--")
    axes[0].set_title("Q_mean"); axes[0].legend(frameon=False)

    axes[1].hist(before_df["Unstab"], bins=50, density=True, alpha=0.5, label="Before", color="#C0C0C0")
    axes[1].hist(after_df["Unstab"],  bins=50, density=True, alpha=0.5, label="After",  color="#ba21ce")
    axes[1].axvline(ulo, color="#2ca02c", ls="--"); axes[1].axvline(uhi, color="#2ca02c", ls="--")
    axes[1].set_title("Unstab"); axes[1].legend(frameon=False)

    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "marginal_Q_U.png"), dpi=200, transparent=True)
    plt.close()




# 自定义图例句柄（与实际绘图无关，保证一定显示）
legend_handles = [
    Line2D([0], [0], marker='o', linestyle='None',
           markersize=6, markerfacecolor='#C0C0C0', markeredgecolor='none',
           label='Before'),
    Line2D([0], [0], marker='o', linestyle='None',
           markersize=6, markerfacecolor='#ba21ce', markeredgecolor='none',
           label='After'),
    Patch(edgecolor='#2ca02c', facecolor='none', linestyle='--',
          linewidth=2, label='Quantile box')
]



def plot_box2(before_df, after_df, meta, outdir):
    os.makedirs(outdir, exist_ok=True)

    qlo, qhi, ulo, uhi = meta["Q_qlo"], meta["Q_qhi"], meta["U_ulo"], meta["U_uhi"]

    fig = plt.figure(figsize=(8, 8))
    gs = GridSpec(4, 4, figure=fig, wspace=0.05, hspace=0.05)

    ax_scatter = fig.add_subplot(gs[1:, :3])
    ax_histx   = fig.add_subplot(gs[0, :3], sharex=ax_scatter)
    ax_histy   = fig.add_subplot(gs[1:, 3], sharey=ax_scatter)

    # ---- 中间散点 ----
    ax_scatter.scatter(before_df["Q_mean"], before_df["Unstab"], s=6, 
                       c="#C0C0C0", label="Before")
    ax_scatter.scatter(after_df["Q_mean"],  after_df["Unstab"],  s=6, 
                       c="#ba21ce", label="After")
    rect = Rectangle((qlo, ulo), qhi-qlo, uhi-ulo,
                     linewidth=2, edgecolor="#2ca02c", 
                     facecolor="none", linestyle="--", label="Quantile box")
    ax_scatter.add_patch(rect)

    ax_scatter.set_xlabel("Quality Score (Q)", fontsize=18)
    ax_scatter.set_ylabel("Instability Score (I)", fontsize=18)

    # ---- 上方Q直方图 ----
    ax_histx.hist(before_df["Q_mean"], bins=50, density=True,
                  alpha=0.5, color="#C0C0C0")
    ax_histx.hist(after_df["Q_mean"], bins=50, density=True,
                  alpha=0.5, color="#ba21ce")
    ax_histx.axvline(qlo, color="#2ca02c", ls="--")
    ax_histx.axvline(qhi, color="#2ca02c", ls="--")

    # ---- 右边U直方图 ----
    ax_histy.hist(before_df["Unstab"], bins=50, density=True,
                  alpha=0.5, color="#C0C0C0", orientation="horizontal")
    ax_histy.hist(after_df["Unstab"], bins=50, density=True,
                  alpha=0.5, color="#ba21ce", orientation="horizontal")
    ax_histy.axhline(ulo, color="#2ca02c", ls="--")
    ax_histy.axhline(uhi, color="#2ca02c", ls="--")

    # ---- 图例放到右上角 ----
    legend_handles = [
        Line2D([0], [0], marker='o', linestyle='None', 
               markersize=8, markerfacecolor='#C0C0C0', markeredgecolor='none', label='Before'),
        Line2D([0], [0], marker='o', linestyle='None', 
               markersize=8, markerfacecolor='#ba21ce', markeredgecolor='none', label='After'),
        # Patch(edgecolor='#2ca02c', facecolor='none', linestyle='--', 
        #       linewidth=2, label='Quantile box')
    ]

    leg = ax_scatter.legend(handles=legend_handles,
                            loc='upper right',
                            bbox_to_anchor=(1.3, 1.3),
                            fontsize=20,   # 图例字体
                            frameon=True, facecolor='white', framealpha=0.95,
                            borderaxespad=0.5, markerscale=1.6)
    # leg.set_zorder(10)
    leg.get_frame().set_alpha(0.0)

    # ---- 去掉多余边框 & 调整刻度字体 ----
    for ax in [ax_scatter, ax_histx, ax_histy]:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(labelsize=20)   # 坐标轴刻度字体大小

    plt.tight_layout()
    plt.savefig(
        os.path.join(outdir, "joint_quantile_box.png"),
        dpi=500,
        bbox_inches="tight",   # 自动裁剪白边
        pad_inches=0.1,         # 留少量间距，可设为0彻底去掉
        transparent=True       # 透明背景
    )
    plt.close()

# ---------- 主程序 ----------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", type=str, nargs="+", required=True,
                    help="12 个 JSON/JSONL 路径")
    ap.add_argument("--model_tags", type=str, nargs="*", default=None,
                    help="可选，与 inputs 对齐；不给则用父目录名")
    ap.add_argument("--run_ids", type=int, nargs="*", default=None,
                    help="可选，与 inputs 对齐；不给则从文件名末尾 _{0,1,2}.json 推断")
    ap.add_argument("--outdir", type=str, required=True)

    # 稳定性加权
    ap.add_argument("--alpha", type=float, default=0.5, help="R/A 加权")
    ap.add_argument("--beta",  type=float, default=0.6, help="intra/inter 加权")

    # 安全与过易
    ap.add_argument("--r_min_hard", type=float, default=2.0)
    ap.add_argument("--a_min_hard", type=float, default=2.0)
    ap.add_argument("--r_easy", type=float, default=9.0)
    ap.add_argument("--a_easy", type=float, default=9.0)
    ap.add_argument("--u_easy", type=float, default=0.8)

    # 绝对质量带（强约束）
    ap.add_argument("--Q_min", type=float, default=3.0)
    ap.add_argument("--Q_max", type=float, default=7.0)

    # 分位盒初始分位
    ap.add_argument("--q_lo", type=float, default=0.30)
    ap.add_argument("--q_hi", type=float, default=0.85)
    ap.add_argument("--u_lo", type=float, default=0.10)
    ap.add_argument("--u_hi_init", type=float, default=0.80)

    # 目标样本量
    ap.add_argument("--target_lo", type=int, default=10000)
    ap.add_argument("--target_hi", type=int, default=20000)

    # 二分与微调设置
    ap.add_argument("--max_iter", type=int, default=20)

    args = ap.parse_args()

    raw = read_many(args.inputs, args.model_tags, args.run_ids)
    if raw.empty:
        raise RuntimeError("未读到任何样本")
    

    S = compute_stats(raw, alpha=args.alpha, beta=args.beta)

    kept, meta = quantile_box_select(
        S,
        Q_min=args.Q_min, Q_max=args.Q_max,
        q_lo=args.q_lo, q_hi=args.q_hi,
        u_lo=args.u_lo, u_hi_init=args.u_hi_init,
        target_lo=args.target_lo, target_hi=args.target_hi,
        max_iter=args.max_iter
    )
    if kept.empty:
        raise RuntimeError("分位盒筛选后为空，请调整 Q_min/Q_max 或 q_lo/q_hi 或 u_lo/u_hi_init")

    os.makedirs(args.outdir, exist_ok=True)
    
    # import pdb;pdb.set_trace()
    # 只保存索引为 txt
    pd.Series(kept.index, name="index").to_csv(
        os.path.join(args.outdir, "kept_indices.txt"),
        index=False, header=False, encoding="utf-8"
    )

    # 保存索引 + 部分列为 csv
    kept_out = kept.copy()
    kept_out.insert(0, "index", kept.index)  # 把索引变成一列
    kept_out[["index", "Q_mean", "Unstab"]].to_csv(
        os.path.join(args.outdir, "kept_indices.csv"),
        index=False, encoding="utf-8"
    )

    try:
        plot_box(S, kept, meta, args.outdir)
        plot_box2(S, kept, meta, args.outdir)
        
    except Exception as e:
        print(f"[WARN] 绘图失败：{e}")

    print(f"[INFO] total={len(S)}, after_gates={len(S)}, kept={len(kept)}")
    print(f"[INFO] box params: Q∈[{meta['Q_qlo']:.3f},{meta['Q_qhi']:.3f}], U∈[{meta['U_ulo']:.3f},{meta['U_uhi']:.3f}]")
    if "approx" in meta:
        print("[INFO] used approximate closest solution to target size")
    print(f"[OK] indices -> {os.path.join(args.outdir,'kept_indices.txt')}")
    print(f"[OK] figures -> scatter_quantile_box.png, marginal_Q_U.png")

if __name__ == "__main__":
    main()
