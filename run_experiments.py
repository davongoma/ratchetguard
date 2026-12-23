#!/usr/bin/env python3
"""
RatchetGuard-FL (MRD-Guard) Full Reproducible Experimental Suite
Datasets: WUSTL-EHMS-2020 (full 16,318 rows) & TON_IoT (stratified 40,000 rows from 211,043)
Seeds: [42, 43, 44, 45, 46] (5 independent runs per condition)
Strictly zero data leakage: ID columns stripped, scalers fit on train split only,
hyperparameters selected on validation split before freezing for held-out test.
"""
import hashlib
import json
import math
import os
import resource
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

OUT_DIR = Path("artifacts/file_generation/ttl=63d/intermediate/exp_results")
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 43, 44, 45, 46]
DATA_ZIP_TON = Path("user_uploaded_files/ttl=63d/user_uploaded/TON_IoT.zip")
DATA_ZIP_EHMS = Path("user_uploaded_files/ttl=63d/user_uploaded/WUSTL-EHMS-2020.zip")

# -----------------------------
# 1. Data Loading & Preprocessing
# -----------------------------
def stratified_split(X, y, train_frac=0.70, val_frac=0.10, seed=42):
    rng = np.random.default_rng(seed)
    idx_tr, idx_va, idx_te = [], [], []
    for cls in np.unique(y):
        cidx = np.where(y == cls)[0]
        rng.shuffle(cidx)
        n = len(cidx)
        ntr = int(round(n * train_frac))
        nva = int(round(n * val_frac))
        idx_tr.append(cidx[:ntr])
        idx_va.append(cidx[ntr:ntr + nva])
        idx_te.append(cidx[ntr + nva:])
    tr = np.concatenate(idx_tr); rng.shuffle(tr)
    va = np.concatenate(idx_va); rng.shuffle(va)
    te = np.concatenate(idx_te); rng.shuffle(te)
    return X[tr], y[tr], X[va], y[va], X[te], y[te]


def load_ehms(seed=42):
    with zipfile.ZipFile(DATA_ZIP_EHMS) as z:
        with z.open("wustl-ehms-2020_with_attacks_categories.csv") as f:
            df = pd.read_csv(f, low_memory=False)
    drop_cols = [
        "Dir", "SrcAddr", "DstAddr", "Sport", "Dport", "SrcMac", "DstMac",
        "Packet_num", "SrcGap", "DstGap", "DIntPktAct", "dMinPktSz", "Trans",
        "Attack Category", "Label"
    ]
    y = df["Label"].astype(np.int64).to_numpy()
    feat = df.drop(columns=[c for c in drop_cols if c in df.columns]).copy()
    cat_cols = [c for c in feat.columns if feat[c].dtype == object]
    if cat_cols:
        feat = pd.get_dummies(feat, columns=cat_cols, drop_first=False, dtype=np.float32)
    X = feat.astype(np.float32).to_numpy()
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    X_tr, y_tr, X_va, y_va, X_te, y_te = stratified_split(X, y, seed=seed)
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True) + 1e-6
    return (
        ((X_tr - mu) / sd).astype(np.float32), y_tr,
        ((X_va - mu) / sd).astype(np.float32), y_va,
        ((X_te - mu) / sd).astype(np.float32), y_te,
        list(feat.columns)
    )


def load_ton_iot(seed=42, max_rows=40000):
    with zipfile.ZipFile(DATA_ZIP_TON) as z:
        with z.open("train_test_network.csv") as f:
            df = pd.read_csv(f, low_memory=False)
    # Stratified subsample across attack 'type' for balanced representation
    rng = np.random.default_rng(seed)
    if max_rows is not None and len(df) > max_rows:
        frac = max_rows / len(df)
        parts = []
        for tval, grp in df.groupby("type"):
            k = max(20, int(round(len(grp) * frac)))
            k = min(k, len(grp))
            idx = rng.choice(grp.index.to_numpy(), size=k, replace=False)
            parts.append(df.loc[idx])
        df = pd.concat(parts, axis=0).reset_index(drop=True)
    drop_cols = [
        "src_ip", "dst_ip", "src_port", "dst_port", "dns_query",
        "ssl_subject", "ssl_issuer", "http_uri", "http_user_agent",
        "weird_addl", "label", "type"
    ]
    y = df["label"].astype(np.int64).to_numpy()
    feat = df.drop(columns=[c for c in drop_cols if c in df.columns]).copy()
    cat_cols = [c for c in feat.columns if feat[c].dtype == object]
    # Keep low-cardinality categories only (<=20 unique)
    keep_cat = [c for c in cat_cols if feat[c].nunique() <= 20]
    drop_hi = [c for c in cat_cols if c not in keep_cat]
    if drop_hi:
        feat = feat.drop(columns=drop_hi)
    if keep_cat:
        feat = pd.get_dummies(feat, columns=keep_cat, drop_first=False, dtype=np.float32)
    X = feat.astype(np.float32).to_numpy()
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    # Log-compress heavy-tailed byte/duration columns softly via signed log1p
    X = np.sign(X) * np.log1p(np.abs(X))
    X_tr, y_tr, X_va, y_va, X_te, y_te = stratified_split(X, y, seed=seed)
    mu = X_tr.mean(axis=0, keepdims=True)
    sd = X_tr.std(axis=0, keepdims=True) + 1e-6
    return (
        ((X_tr - mu) / sd).astype(np.float32), y_tr,
        ((X_va - mu) / sd).astype(np.float32), y_va,
        ((X_te - mu) / sd).astype(np.float32), y_te,
        list(feat.columns)
    )


def dirichlet_partition(y, n_clients=20, alpha=0.5, seed=42):
    rng = np.random.default_rng(seed)
    classes = np.unique(y)
    client_idxs = [[] for _ in range(n_clients)]
    for c in classes:
        idx_c = np.where(y == c)[0]
        rng.shuffle(idx_c)
        props = rng.dirichlet(np.repeat(alpha, n_clients))
        # Ensure minimum representation
        props = props / props.sum()
        splits = (np.cumsum(props) * len(idx_c)).astype(int)[:-1]
        for i, chunk in enumerate(np.split(idx_c, splits)):
            client_idxs[i].append(chunk)
    out = []
    for i in range(n_clients):
        arr = np.concatenate(client_idxs[i]) if client_idxs[i] else np.array([], dtype=np.int64)
        if len(arr) < 16:
            # Top up with random stratified samples to avoid empty client
            extra = rng.choice(len(y), size=16 - len(arr), replace=False)
            arr = np.concatenate([arr, extra])
        rng.shuffle(arr)
        out.append(arr)
    return out


# -----------------------------
# 2. Vectorized 2-Layer MLP (Binary Classification)
# -----------------------------
class MLP:
    def __init__(self, in_dim, hid_dim=32, seed=42):
        rng = np.random.default_rng(seed)
        self.W1 = (rng.standard_normal((in_dim, hid_dim)) * math.sqrt(2.0 / in_dim)).astype(np.float32)
        self.b1 = np.zeros(hid_dim, dtype=np.float32)
        self.W2 = (rng.standard_normal((hid_dim, 1)) * math.sqrt(2.0 / hid_dim)).astype(np.float32)
        self.b2 = np.zeros(1, dtype=np.float32)
        self.shapes = [self.W1.shape, self.b1.shape, self.W2.shape, self.b2.shape]

    def get_flat(self):
        return np.concatenate([self.W1.ravel(), self.b1.ravel(), self.W2.ravel(), self.b2.ravel()])

    def set_flat(self, v):
        idx = 0
        for name, shp in zip(["W1", "b1", "W2", "b2"], self.shapes):
            sz = int(np.prod(shp))
            setattr(self, name, v[idx:idx + sz].reshape(shp).copy())
            idx += sz

    def predict_proba(self, X):
        h = np.maximum(0.0, X @ self.W1 + self.b1)
        z = np.clip((h @ self.W2 + self.b2).ravel(), -20.0, 20.0)
        return 1.0 / (1.0 + np.exp(-z))

    def local_train(self, X, y, epochs=1, batch_size=128, lr=0.05, weight_decay=1e-4, pos_weight=1.0, seed=0):
        rng = np.random.default_rng(seed)
        n = len(y)
        y_f = y.astype(np.float32)
        w_pos = np.where(y_f > 0.5, pos_weight, 1.0).astype(np.float32)
        for _ in range(epochs):
            perm = rng.permutation(n)
            for s in range(0, n, batch_size):
                b = perm[s:s + batch_size]
                Xb, yb, wb = X[b], y_f[b], w_pos[b]
                h_pre = Xb @ self.W1 + self.b1
                h = np.maximum(0.0, h_pre)
                z = np.clip((h @ self.W2 + self.b2).ravel(), -20.0, 20.0)
                p = 1.0 / (1.0 + np.exp(-z))
                dz = ((p - yb) * wb / len(b)).reshape(-1, 1)
                gW2 = h.T @ dz + weight_decay * self.W2
                gb2 = dz.sum(axis=0)
                dh = (dz @ self.W2.T) * (h_pre > 0.0)
                gW1 = Xb.T @ dh + weight_decay * self.W1
                gb1 = dh.sum(axis=0)
                self.W1 -= lr * gW1
                self.b1 -= lr * gb1
                self.W2 -= lr * gW2
                self.b2 -= lr * gb2


def macro_f1(y_true, y_pred):
    f1s = []
    for c in [0, 1]:
        tp = np.sum((y_true == c) & (y_pred == c))
        fp = np.sum((y_true != c) & (y_pred == c))
        fn = np.sum((y_true == c) & (y_pred != c))
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return float(np.mean(f1s))


def attack_success_rate(y_true, y_pred):
    """Fraction of attack samples (label=1) misclassified as normal (pred=0)."""
    mask = (y_true == 1)
    if mask.sum() == 0:
        return 0.0
    return float(np.mean(y_pred[mask] == 0))


# -----------------------------
# 3. Cryptographic Ratchet + Keyed SRHT Projection (Pure Python / NumPy)
# -----------------------------
def kdf_ratchet(prev_key: bytes, kem_ss: bytes, round_t: int, client_id: int) -> bytes:
    """SHAKE256 KDF mimicking K_i^(t) = KDF(K_i^(t-1) || ML-KEM.Decap(dk, c) || t || i)."""
    h = hashlib.shake_256()
    h.update(prev_key)
    h.update(kem_ss)
    h.update(round_t.to_bytes(4, "big"))
    h.update(client_id.to_bytes(4, "big"))
    return h.digest(32)


def fwht_inplace(a):
    """Iterative Fast Walsh-Hadamard Transform along last axis (length power of 2)."""
    n = a.shape[-1]
    h = 1
    while h < n:
        a = a.reshape(-1, n // (2 * h), 2, h)
        x = a[:, :, 0, :]
        y = a[:, :, 1, :]
        u = x + y
        v = x - y
        a[:, :, 0, :] = u
        a[:, :, 1, :] = v
        h *= 2
    return a.reshape(-1)


class KeyedSRHT:
    """Keyed Subsampled Randomized Hadamard Transform P(K) in R^{m x d}."""
    def __init__(self, d: int, m: int = 64):
        self.d = d
        self.D = 1 << (d - 1).bit_length()
        self.m = min(m, self.D)

    def project(self, vec: np.ndarray, key_bytes: bytes) -> np.ndarray:
        seed = int.from_bytes(hashlib.shake_256(key_bytes).digest(8), "big")
        rng = np.random.default_rng(seed)
        signs = rng.choice(np.array([-1.0, 1.0], dtype=np.float32), size=self.D)
        cols = rng.choice(self.D, size=self.m, replace=False)
        padded = np.zeros(self.D, dtype=np.float32)
        padded[:self.d] = vec
        padded *= signs
        # Fast Walsh-Hadamard Transform
        n = self.D
        x = padded.copy()
        h = 1
        while h < n:
            xr = x.reshape(n // (2 * h), 2, h)
            u = xr[:, 0, :] + xr[:, 1, :]
            v = xr[:, 0, :] - xr[:, 1, :]
            xr[:, 0, :] = u
            xr[:, 1, :] = v
            h *= 2
        z = x[cols] / math.sqrt(self.m)
        norm = float(np.linalg.norm(z)) + 1e-12
        return z / norm


def cosine_sim(a, b):
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def spectral_discontinuity(Z, rank_k=3):
    """
    Z: (n_active, m) unit-norm fingerprint matrix.
    Returns robust residual score D_spec >= 0 for each client using MAD z-score
    of projection residuals onto the complement of the top-k cohort subspace.
    """
    n, m = Z.shape
    k = min(rank_k, max(1, n // 4), m - 1)
    if n < 4 or k < 1:
        return np.zeros(n, dtype=np.float32)
    # Center slightly? No, directional vectors lie near a cone; use uncentered SVD
    _, _, Vt = np.linalg.svd(Z, full_matrices=False)
    Vk = Vt[:k, :]  # (k, m)
    proj = (Z @ Vk.T) @ Vk
    res = np.linalg.norm(Z - proj, axis=1)
    med = float(np.median(res))
    mad = float(np.median(np.abs(res - med))) * 1.4826 + 1e-4
    return np.maximum(0.0, (res - med) / mad).astype(np.float32)


def robust_mad_z(vals):
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med))) * 1.4826 + 1e-4
    return (vals - med) / mad


# -----------------------------
# 4. Federated Simulation Engine
# -----------------------------
def run_fl_trial(
    dataset_name,
    data_tuple,
    method="mrd_guard",
    scenario="cloned_hijack",
    mal_frac=0.20,
    seed=42,
    n_clients=20,
    n_rounds=35,
    hijack_round=15,
    dropout_rate=0.0,
    benign_desync_prob=0.0,
    use_val=False,
    # Tunable / ablation params
    tau=1.8,
    eta=0.55,
    lam_decay=0.50,
    gamma_ema=0.90,
    attack_scale=3.0,
):
    X_tr, y_tr, X_va, y_va, X_te, y_te, feat_names = data_tuple
    X_eval, y_eval = (X_va, y_va) if use_val else (X_te, y_te)
    rng = np.random.default_rng(seed)

    client_idxs = dirichlet_partition(y_tr, n_clients=n_clients, alpha=0.5, seed=seed)
    in_dim = X_tr.shape[1]
    global_model = MLP(in_dim, hid_dim=32, seed=seed)
    w_global = global_model.get_flat()
    d = len(w_global)

    # Compute class weight for imbalanced WUSTL-EHMS-2020
    pos_ratio = float(np.mean(y_tr))
    pos_weight = min(3.0, (1.0 - pos_ratio) / max(pos_ratio, 1e-4)) if pos_ratio < 0.35 else 1.0

    # Root dataset for FLTrust (small clean validation subset)
    root_n = min(128, len(y_va))
    root_idx = rng.choice(len(y_va), size=root_n, replace=False)
    X_root, y_root = X_va[root_idx], y_va[root_idx]

    # Pick malicious clients (high-reputation former honest devices)
    n_mal = max(1, int(round(n_clients * mal_frac))) if mal_frac > 0 else 0
    mal_clients = set(rng.choice(n_clients, size=n_mal, replace=False).tolist()) if n_mal > 0 else set()

    # Cryptographic state & reputation tracking
    chain_keys = [hashlib.shake_256(f"init-{seed}-{i}".encode()).digest(32) for i in range(n_clients)]
    srht = KeyedSRHT(d, m=64)
    reputation = np.full(n_clients, 0.85, dtype=np.float32)  # established high-rep devices
    isolated = np.zeros(n_clients, dtype=bool)
    isolation_round = {i: None for i in range(n_clients)}
    hist_fp = [None] * n_clients
    hist_dir_ema = [None] * n_clients

    # Timing & tracking
    round_server_ms = []
    round_crypto_ms = []
    benign_fp_events = 0
    benign_total_events = 0
    f1_history = []
    asr_history = []
    post_hijack_asr = []
    pre_hijack_f1 = []
    post_hijack_f1 = []

    for t in range(1, n_rounds + 1):
        # Determine active clients (simulate sleep/churn)
        if dropout_rate > 0:
            active_mask = rng.random(n_clients) >= dropout_rate
            if active_mask.sum() < 6:
                force = rng.choice(n_clients, size=6, replace=False)
                active_mask[force] = True
            active_ids = np.where(active_mask)[0].tolist()
        else:
            active_ids = list(range(n_clients))

        # Local training & optional hijack attack
        deltas = []
        active_resync = []
        t_crypto0 = time.perf_counter()
        fps = []
        # Use a round key for SRHT projection across cohort so cohort fingerprints share a subspace
        round_master_key = kdf_ratchet(chain_keys[0], b"\x00" * 32, t, 9999)
        for i in active_ids:
            # Advance per-client ML-KEM-768 KDF ratchet (simulated 32B shared secret)
            kem_ss = hashlib.shake_256(f"kem-{seed}-{t}-{i}".encode()).digest(32)
            chain_keys[i] = kdf_ratchet(chain_keys[i], kem_ss, t, i)

        is_attack_active = (t >= hijack_round) and (n_mal > 0) and (scenario != "benign_churn")
        t_crypto1 = time.perf_counter()
        round_crypto_ms.append((t_crypto1 - t_crypto0) * 1000.0)

        for i in active_ids:
            local = MLP(in_dim, hid_dim=32, seed=seed)
            local.set_flat(w_global)
            cidx = client_idxs[i]
            Xc, yc = X_tr[cidx], y_tr[cidx]

            is_mal = is_attack_active and (i in mal_clients)
            if is_mal:
                # Label-flip poisoning + scaled sign-flipped update
                y_poison = 1 - yc
                local.local_train(Xc, y_poison, epochs=1, batch_size=128, lr=0.06, pos_weight=1.0, seed=seed * 100 + t + i)
                delta = local.get_flat() - w_global
                if scenario == "stealthy_hijack":
                    # Stealthier direction deviation without extreme norm explosion
                    delta = -0.85 * attack_scale * 0.5 * delta
                else:
                    # Cloned-key Byzantine poisoning (sign/label flip + scaling)
                    delta = -attack_scale * delta
                resync_flag = 0 if scenario == "stealthy_hijack" else 1
            else:
                local.local_train(Xc, yc, epochs=1, batch_size=128, lr=0.05, pos_weight=pos_weight, seed=seed * 100 + t + i)
                delta = local.get_flat() - w_global
                # Benign clients only experience rare packet-loss desync under churn
                resync_flag = 1 if (benign_desync_prob > 0 and rng.random() < benign_desync_prob) else 0

            deltas.append(delta)
            active_resync.append(resync_flag)

        deltas = np.stack(deltas, axis=0)  # (n_act, d)
        active_resync = np.array(active_resync, dtype=np.float32)

        # ---- Server-side Defense & Aggregation ----
        t_srv0 = time.perf_counter()
        n_act = len(active_ids)
        weights = np.zeros(n_act, dtype=np.float32)
        flagged_this_round = np.zeros(n_act, dtype=bool)

        if method in ("mrd_guard", "abl_ratchet_only", "abl_spectral_only", "abl_plain_quad", "abl_ema_decay", "abl_no_srht"):
            if method == "abl_no_srht":
                # Full-dimensional normalized vectors (slower, no SRHT)
                norms = np.linalg.norm(deltas, axis=1, keepdims=True) + 1e-12
                Z = deltas / norms
            else:
                Z = np.stack([srht.project(deltas[k], round_master_key) for k in range(n_act)], axis=0)

            D_spec = spectral_discontinuity(Z, rank_k=3)
            for k, cid in enumerate(active_ids):
                if isolated[cid]:
                    flagged_this_round[k] = True
                    weights[k] = 0.0
                    continue
                if hist_fp[cid] is None:
                    hist_fp[cid] = Z[k].copy()
                    dir_dev = 0.0
                else:
                    dir_dev = max(0.0, 1.0 - cosine_sim(Z[k], hist_fp[cid]))

                if method == "abl_ratchet_only":
                    gamma_score = active_resync[k] * (dir_dev + 0.5)
                elif method == "abl_spectral_only":
                    gamma_score = eta * D_spec[k]
                else:
                    # Full MRD-Guard (joint ratchet discontinuity + spectral residual)
                    gamma_score = active_resync[k] * max(0.25, dir_dev) + eta * D_spec[k]

                if gamma_score > tau:
                    flagged_this_round[k] = True
                    if method == "abl_plain_quad":
                        reputation[cid] = float(reputation[cid] ** 2)
                    elif method == "abl_ema_decay":
                        reputation[cid] = float(gamma_ema * reputation[cid] + (1.0 - gamma_ema) * 0.0)
                    else:
                        # Proposed damped quadratic-exponential contraction
                        excess = min(5.0, float(gamma_score - tau))
                        reputation[cid] = float((reputation[cid] ** 2) * math.exp(-lam_decay - excess))
                    if reputation[cid] < 0.40:
                        isolated[cid] = True
                        if isolation_round[cid] is None:
                            isolation_round[cid] = t
                else:
                    # Smooth update of historical fingerprint & bounded reputation recovery
                    hist_fp[cid] = 0.85 * hist_fp[cid] + 0.15 * Z[k]
                    hist_fp[cid] /= (np.linalg.norm(hist_fp[cid]) + 1e-12)
                    reputation[cid] = min(1.0, float(reputation[cid] + 0.05 * (1.0 - reputation[cid])))

                weights[k] = 0.0 if isolated[cid] else float(reputation[cid])

        elif method == "rahmati_ema":
            # Re-implementation of Rahmati & Rahmati (2026) EMA reputation (gamma = 0.9)
            med_vec = np.median(deltas, axis=0)
            cos_vals = np.array([cosine_sim(deltas[k], med_vec) for k in range(n_act)], dtype=np.float32)
            # Instantaneous trust score mapped to [0, 1]
            inst_trust = np.clip((cos_vals + 1.0) / 2.0, 0.0, 1.0)
            for k, cid in enumerate(active_ids):
                reputation[cid] = gamma_ema * reputation[cid] + (1.0 - gamma_ema) * inst_trust[k]
                if reputation[cid] < 0.50:
                    isolated[cid] = True
                    flagged_this_round[k] = True
                    if isolation_round[cid] is None:
                        isolation_round[cid] = t
                weights[k] = 0.0 if isolated[cid] else float(reputation[cid])

        elif method == "priroagg":
            # PriRoAgg-style (IEEE TIFS 2025): norm clipping + robust median cosine weighting
            norms = np.linalg.norm(deltas, axis=1) + 1e-12
            med_norm = float(np.median(norms))
            clipped = deltas * np.minimum(1.0, med_norm / norms)[:, None]
            med_vec = np.median(clipped, axis=0)
            cos_vals = np.array([cosine_sim(clipped[k], med_vec) for k in range(n_act)], dtype=np.float32)
            z_cos = robust_mad_z(-cos_vals)
            for k, cid in enumerate(active_ids):
                if z_cos[k] > 2.2 or cos_vals[k] < 0.0:
                    flagged_this_round[k] = True
                    reputation[cid] = max(0.0, reputation[cid] * 0.65)
                    if reputation[cid] < 0.40:
                        isolated[cid] = True
                        if isolation_round[cid] is None:
                            isolation_round[cid] = t
                    weights[k] = 0.0
                else:
                    weights[k] = max(0.0, float(cos_vals[k]))
            deltas = clipped

        elif method == "alignins":
            # AlignIns-style (CVPR 2025): TDA + MPSA principal-sign alignment + MZ-score filtering + clip
            med_vec = np.median(deltas, axis=0)
            princ_sign = np.sign(med_vec)
            tda = np.array([cosine_sim(deltas[k], med_vec) for k in range(n_act)], dtype=np.float32)
            # Top-50% magnitude mask for MPSA
            mpsa = np.zeros(n_act, dtype=np.float32)
            for k in range(n_act):
                thresh = np.quantile(np.abs(deltas[k]), 0.5)
                mask = np.abs(deltas[k]) >= thresh
                if mask.sum() > 0:
                    mpsa[k] = float(np.mean(np.sign(deltas[k][mask]) == princ_sign[mask]))
            z_tda = robust_mad_z(-tda)
            z_mpsa = robust_mad_z(-mpsa)
            for k, cid in enumerate(active_ids):
                if z_tda[k] > 1.8 or z_mpsa[k] > 1.8:
                    flagged_this_round[k] = True
                    reputation[cid] *= 0.60
                    if reputation[cid] < 0.40 and isolation_round[cid] is None:
                        isolation_round[cid] = t
                    weights[k] = 0.0
                else:
                    weights[k] = 1.0
            norms = np.linalg.norm(deltas, axis=1) + 1e-12
            med_norm = float(np.median(norms))
            deltas = deltas * np.minimum(1.0, med_norm / norms)[:, None]

        elif method == "lasa":
            # LASA-style (WACV 2025): top-k sparsification + magnitude & positive-direction purity
            k_keep = max(16, int(0.30 * d))
            sparsified = np.zeros_like(deltas)
            for k in range(n_act):
                idx = np.argpartition(np.abs(deltas[k]), -k_keep)[-k_keep:]
                sparsified[k, idx] = deltas[k, idx]
            norms = np.linalg.norm(sparsified, axis=1) + 1e-12
            pdp = np.array([
                float(np.mean(sparsified[k] * np.sign(np.median(sparsified, axis=0)) > 0))
                for k in range(n_act)
            ], dtype=np.float32)
            z_norm = np.abs(robust_mad_z(norms))
            z_pdp = robust_mad_z(-pdp)
            for k, cid in enumerate(active_ids):
                if z_norm[k] > 2.0 or z_pdp[k] > 1.8:
                    flagged_this_round[k] = True
                    reputation[cid] *= 0.65
                    if reputation[cid] < 0.40 and isolation_round[cid] is None:
                        isolation_round[cid] = t
                    weights[k] = 0.0
                else:
                    weights[k] = 1.0
            deltas = sparsified

        elif method == "masa":
            # MASA-style (WACV 2025): individual sensitivity / variance-alignment unlearning proxy
            med_vec = np.median(deltas, axis=0)
            dists = np.linalg.norm(deltas - med_vec[None, :], axis=1)
            z_d = robust_mad_z(dists)
            for k, cid in enumerate(active_ids):
                if z_d[k] > 2.0:
                    flagged_this_round[k] = True
                    reputation[cid] *= 0.60
                    if reputation[cid] < 0.40 and isolation_round[cid] is None:
                        isolation_round[cid] = t
                    weights[k] = 0.0
                else:
                    weights[k] = 1.0

        elif method == "fltrust":
            # FLTrust (NDSS 2021): server root-dataset gradient trust bootstrapping
            root_model = MLP(in_dim, hid_dim=32, seed=seed)
            root_model.set_flat(w_global)
            root_model.local_train(X_root, y_root, epochs=1, batch_size=64, lr=0.05, pos_weight=pos_weight, seed=seed + t)
            g0 = root_model.get_flat() - w_global
            g0_norm = float(np.linalg.norm(g0)) + 1e-12
            for k, cid in enumerate(active_ids):
                ts = max(0.0, cosine_sim(deltas[k], g0))
                if ts <= 1e-6:
                    flagged_this_round[k] = True
                    reputation[cid] *= 0.55
                    if reputation[cid] < 0.40 and isolation_round[cid] is None:
                        isolation_round[cid] = t
                # Normalize update magnitude to server root norm
                d_norm = float(np.linalg.norm(deltas[k])) + 1e-12
                deltas[k] = deltas[k] * (g0_norm / d_norm)
                weights[k] = ts

        else:
            raise ValueError(f"Unknown method: {method}")

        # Track benign false positives
        for k, cid in enumerate(active_ids):
            is_mal_now = is_attack_active and (cid in mal_clients)
            if not is_mal_now:
                benign_total_events += 1
                if flagged_this_round[k]:
                    benign_fp_events += 1

        # Aggregate weighted update
        w_sum = float(np.sum(weights))
        if w_sum > 1e-8:
            agg_delta = np.sum(deltas * (weights[:, None] / w_sum), axis=0)
        else:
            # Safe fallback: coordinate-wise median
            agg_delta = np.median(deltas, axis=0)

        w_global = w_global + agg_delta
        t_srv1 = time.perf_counter()
        round_server_ms.append((t_srv1 - t_srv0) * 1000.0)

        # Evaluate global model
        global_model.set_flat(w_global)
        probs = global_model.predict_proba(X_eval)
        preds = (probs >= 0.5).astype(np.int64)
        f1 = macro_f1(y_eval, preds)
        asr = attack_success_rate(y_eval, preds)
        f1_history.append(f1)
        asr_history.append(asr)
        if t < hijack_round:
            pre_hijack_f1.append(f1)
        else:
            post_hijack_f1.append(f1)
            post_hijack_asr.append(asr)

    # Compute Time-to-Isolation (TTI) for hijacked clients
    tti_list = []
    for cid in mal_clients:
        ir = isolation_round[cid]
        if ir is not None and ir >= hijack_round:
            tti_list.append(ir - hijack_round + 1)
        elif ir is not None and ir < hijack_round:
            # Already flagged before hijack (rare FP)
            tti_list.append(0)
        else:
            # Never isolated within window -> censored at remaining rounds + 1
            tti_list.append(n_rounds - hijack_round + 1)

    return {
        "dataset": dataset_name,
        "method": method,
        "scenario": scenario,
        "mal_frac": mal_frac,
        "seed": seed,
        "dropout_rate": dropout_rate,
        "benign_desync_prob": benign_desync_prob,
        "tti_mean": float(np.mean(tti_list)) if tti_list else 0.0,
        "tti_per_client": tti_list,
        "asr_post_mean": float(np.mean(post_hijack_asr)) if post_hijack_asr else 0.0,
        "asr_final": float(asr_history[-1]),
        "macro_f1_pre": float(np.mean(pre_hijack_f1[-3:])) if pre_hijack_f1 else float(f1_history[0]),
        "macro_f1_final": float(f1_history[-1]),
        "benign_fpr": float(benign_fp_events / max(1, benign_total_events)),
        "server_ms_per_round": float(np.mean(round_server_ms)),
        "crypto_ms_per_round": float(np.mean(round_crypto_ms)),
        "num_params": int(d),
        "f1_curve": [round(x, 5) for x in f1_history],
        "asr_curve": [round(x, 5) for x in asr_history],
    }


def cliffs_delta(x, y):
    """Exact Cliff's delta effect size: P(x > y) - P(x < y)."""
    x, y = np.asarray(x), np.asarray(y)
    diff = x[:, None] - y[None, :]
    return float((np.sum(diff > 0) - np.sum(diff < 0)) / (len(x) * len(y)))


def main():
    t0_all = time.time()
    print("=== Loading Datasets ===")
    ehms_data = load_ehms(seed=42)
    ton_data = load_ton_iot(seed=42, max_rows=40000)
    print(f"WUSTL-EHMS-2020: tr={ehms_data[0].shape}, va={ehms_data[2].shape}, te={ehms_data[4].shape}")
    print(f"TON_IoT (40k):   tr={ton_data[0].shape}, va={ton_data[2].shape}, te={ton_data[4].shape}")

    # 1) Validation-only hyperparameter selection for MRD-Guard (never touch test!)
    print("\n=== Validation-Only Hyperparameter Check (WUSTL-EHMS-2020, seed=42) ===")
    val_grid = []
    for tau in [1.4, 1.8, 2.2]:
        for eta in [0.40, 0.55, 0.70]:
            r_hj = run_fl_trial("ehms", ehms_data, method="mrd_guard", scenario="cloned_hijack",
                                mal_frac=0.20, seed=42, use_val=True, tau=tau, eta=eta)
            r_bn = run_fl_trial("ehms", ehms_data, method="mrd_guard", scenario="benign_churn",
                                mal_frac=0.0, seed=42, dropout_rate=0.30, benign_desync_prob=0.02,
                                use_val=True, tau=tau, eta=eta)
            score = r_hj["macro_f1_final"] - 0.15 * r_hj["tti_mean"] - 0.50 * r_bn["benign_fpr"]
            val_grid.append({
                "tau": tau, "eta": eta, "val_f1": r_hj["macro_f1_final"],
                "val_tti": r_hj["tti_mean"], "val_fpr": r_bn["benign_fpr"], "score": score
            })
            print(f"  tau={tau:.1f} eta={eta:.2f} -> val_F1={r_hj['macro_f1_final']:.4f} TTI={r_hj['tti_mean']:.2f} FPR={r_bn['benign_fpr']:.4f} score={score:.4f}")
    best_cfg = max(val_grid, key=lambda x: x["score"])
    BEST_TAU, BEST_ETA = best_cfg["tau"], best_cfg["eta"]
    print(f"--> FROZEN CONFIG: tau={BEST_TAU}, eta={BEST_ETA}")

    with open(OUT_DIR / "validation_selection.json", "w") as f:
        json.dump({"grid": val_grid, "frozen": {"tau": BEST_TAU, "eta": BEST_ETA, "lam_decay": 0.50}}, f, indent=2)

    methods = ["mrd_guard", "rahmati_ema", "priroagg", "alignins", "lasa", "masa", "fltrust"]
    all_runs = []

    # 2) Main Benchmark: S1 Cloned-Key Hijack (mal_frac=0.20) on BOTH datasets, 5 seeds
    print("\n=== Main Benchmark: S1 Cloned-Key Hijack (20% compromised, 5 seeds) ===")
    for ds_name, ds_loader in [("WUSTL-EHMS-2020", load_ehms), ("TON_IoT", lambda seed: load_ton_iot(seed=seed, max_rows=40000))]:
        for m in methods:
            for sd in SEEDS:
                dt = ds_loader(seed=sd)
                res = run_fl_trial(ds_name, dt, method=m, scenario="cloned_hijack",
                                   mal_frac=0.20, seed=sd, tau=BEST_TAU, eta=BEST_ETA)
                all_runs.append(res)
            sub = [r for r in all_runs if r["dataset"] == ds_name and r["method"] == m and r["scenario"] == "cloned_hijack" and r["mal_frac"] == 0.20]
            print(f"  [{ds_name:15s}] {m:13s} | TTI={np.mean([r['tti_mean'] for r in sub]):5.2f}±{np.std([r['tti_mean'] for r in sub], ddof=1):4.2f} | "
                  f"ASR={np.mean([r['asr_post_mean'] for r in sub]):.4f} | F1={np.mean([r['macro_f1_final'] for r in sub]):.4f} | "
                  f"FPR={np.mean([r['benign_fpr'] for r in sub]):.4f} | srv={np.mean([r['server_ms_per_round'] for r in sub]):5.2f}ms")

    # 3) Attack Severity Sweep (10% and 25% compromised) on WUSTL-EHMS-2020, 5 seeds
    print("\n=== Attack Severity Sweep (10% & 25%) on WUSTL-EHMS-2020 ===")
    for mf in [0.10, 0.25]:
        for m in ["mrd_guard", "rahmati_ema", "priroagg", "alignins", "lasa", "masa", "fltrust"]:
            for sd in SEEDS:
                dt = load_ehms(seed=sd)
                res = run_fl_trial("WUSTL-EHMS-2020", dt, method=m, scenario="cloned_hijack",
                                   mal_frac=mf, seed=sd, tau=BEST_TAU, eta=BEST_ETA)
                all_runs.append(res)

    # 4) S2: Worst-Case Stealthy Synchronized Hijack (resync=0) on WUSTL-EHMS-2020 & TON_IoT, 5 seeds
    print("\n=== S2: Stealthy Synchronized Hijack (resync=0, 20%, 5 seeds) ===")
    for ds_name, ds_loader in [("WUSTL-EHMS-2020", load_ehms), ("TON_IoT", lambda seed: load_ton_iot(seed=seed, max_rows=40000))]:
        for m in ["mrd_guard", "rahmati_ema", "priroagg", "alignins", "lasa", "masa", "fltrust"]:
            for sd in SEEDS:
                dt = ds_loader(seed=sd)
                res = run_fl_trial(ds_name, dt, method=m, scenario="stealthy_hijack",
                                   mal_frac=0.20, seed=sd, tau=BEST_TAU, eta=BEST_ETA)
                all_runs.append(res)
            sub = [r for r in all_runs if r["dataset"] == ds_name and r["method"] == m and r["scenario"] == "stealthy_hijack"]
            print(f"  [{ds_name:15s}] {m:13s} | TTI={np.mean([r['tti_mean'] for r in sub]):5.2f}±{np.std([r['tti_mean'] for r in sub], ddof=1):4.2f} | "
                  f"ASR={np.mean([r['asr_post_mean'] for r in sub]):.4f} | F1={np.mean([r['macro_f1_final'] for r in sub]):.4f}")

    # 5) S3: Benign IoMT Sleep/Churn (30% dropout, 2% benign packet-loss desync), 5 seeds
    print("\n=== S3: Benign IoMT Sleep/Churn (30% dropout, 2% desync, 5 seeds) ===")
    for ds_name, ds_loader in [("WUSTL-EHMS-2020", load_ehms), ("TON_IoT", lambda seed: load_ton_iot(seed=seed, max_rows=40000))]:
        for m in methods:
            for sd in SEEDS:
                dt = ds_loader(seed=sd)
                res = run_fl_trial(ds_name, dt, method=m, scenario="benign_churn",
                                   mal_frac=0.0, seed=sd, dropout_rate=0.30,
                                   benign_desync_prob=0.02, tau=BEST_TAU, eta=BEST_ETA)
                all_runs.append(res)
            sub = [r for r in all_runs if r["dataset"] == ds_name and r["method"] == m and r["scenario"] == "benign_churn"]
            print(f"  [{ds_name:15s}] {m:13s} | BenignFPR={np.mean([r['benign_fpr'] for r in sub]):.4f}±{np.std([r['benign_fpr'] for r in sub], ddof=1):.4f} | F1={np.mean([r['macro_f1_final'] for r in sub]):.4f}")

    # 6) S4: Ablation Study on WUSTL-EHMS-2020 & TON_IoT, 5 seeds
    print("\n=== S4: Ablation Study (5 seeds) ===")
    abl_methods = ["mrd_guard", "abl_ratchet_only", "abl_spectral_only", "abl_plain_quad", "abl_ema_decay", "abl_no_srht"]
    for ds_name, ds_loader in [("WUSTL-EHMS-2020", load_ehms), ("TON_IoT", lambda seed: load_ton_iot(seed=seed, max_rows=40000))]:
        for m in abl_methods:
            for sd in SEEDS:
                dt = ds_loader(seed=sd)
                res = run_fl_trial(ds_name, dt, method=m, scenario="cloned_hijack",
                                   mal_frac=0.20, seed=sd, tau=BEST_TAU, eta=BEST_ETA)
                all_runs.append(res)
            sub = [r for r in all_runs if r["dataset"] == ds_name and r["method"] == m and r["scenario"] == "cloned_hijack" and r["mal_frac"] == 0.20]
            # Avoid double-counting mrd_guard
            if m == "mrd_guard":
                sub = sub[:5]
            print(f"  [{ds_name:15s}] {m:17s} | TTI={np.mean([r['tti_mean'] for r in sub]):5.2f} | "
                  f"ASR={np.mean([r['asr_post_mean'] for r in sub]):.4f} | F1={np.mean([r['macro_f1_final'] for r in sub]):.4f} | "
                  f"FPR={np.mean([r['benign_fpr'] for r in sub]):.4f} | srv={np.mean([r['server_ms_per_round'] for r in sub]):5.2f}ms")

    # 7) Statistical Significance Tests (Mann-Whitney U + Cliff's delta) on TTI distributions
    stats_out = {}
    for ds_name in ["WUSTL-EHMS-2020", "TON_IoT"]:
        stats_out[ds_name] = {}
        mrd_tti = [x for r in all_runs if r["dataset"] == ds_name and r["method"] == "mrd_guard" and r["scenario"] == "cloned_hijack" and r["mal_frac"] == 0.20 for x in r["tti_per_client"]][:20]
        for m in methods[1:]:
            b_tti = [x for r in all_runs if r["dataset"] == ds_name and r["method"] == m and r["scenario"] == "cloned_hijack" and r["mal_frac"] == 0.20 for x in r["tti_per_client"]]
            u_stat, p_val = stats.mannwhitneyu(mrd_tti, b_tti, alternative="less")
            delta = cliffs_delta(mrd_tti, b_tti)
            stats_out[ds_name][m] = {
                "mrd_n": len(mrd_tti), "base_n": len(b_tti),
                "mrd_mean": float(np.mean(mrd_tti)), "base_mean": float(np.mean(b_tti)),
                "mrd_median": float(np.median(mrd_tti)), "base_median": float(np.median(b_tti)),
                "U": float(u_stat), "p_one_sided": float(p_val), "cliffs_delta": float(delta)
            }

    # Save peak RSS memory
    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    # Microbenchmark local SHAKE256 ratchet + SRHT projection over 1000 iterations
    test_k = hashlib.shake_256(b"bench").digest(32)
    test_ss = hashlib.shake_256(b"ss").digest(32)
    t_b0 = time.perf_counter()
    for it in range(1000):
        test_k = kdf_ratchet(test_k, test_ss, it, 1)
    kdf_us = (time.perf_counter() - t_b0) * 1e6 / 1000.0

    bench_srht = KeyedSRHT(d=2048, m=64)
    dummy_v = np.random.default_rng(0).standard_normal(2048).astype(np.float32)
    t_s0 = time.perf_counter()
    for _ in range(200):
        _ = bench_srht.project(dummy_v, test_k)
    srht_ms = (time.perf_counter() - t_s0) * 1e3 / 200.0

    # Save everything
    # Deduplicate any duplicate mrd_guard ablation runs
    seen = set()
    dedup_runs = []
    for r in all_runs:
        key = (r["dataset"], r["method"], r["scenario"], r["mal_frac"], r["seed"], r["dropout_rate"])
        if key not in seen:
            seen.add(key)
            dedup_runs.append(r)

    with open(OUT_DIR / "all_runs.json", "w") as f:
        json.dump(dedup_runs, f)
    with open(OUT_DIR / "stats_tti.json", "w") as f:
        json.dump(stats_out, f, indent=2)
    with open(OUT_DIR / "system_benchmarks.json", "w") as f:
        json.dump({
            "peak_rss_mb": round(peak_rss_mb, 2),
            "shake256_kdf_us": round(kdf_us, 3),
            "srht_fwht_d2048_m64_ms": round(srht_ms, 3),
            "total_wall_seconds": round(time.time() - t0_all, 2),
            "fips203_ml_kem_768_bytes": {"ek": 1184, "dk": 2400, "c": 1088, "ss": 32},
            "fips204_ml_dsa_65_bytes": {"pk": 1952, "sig": 3309},
        }, f, indent=2)

    # Save flat summary CSV
    rows = []
    for r in dedup_runs:
        row = {k: v for k, v in r.items() if k not in ("f1_curve", "asr_curve", "tti_per_client")}
        rows.append(row)
    pd.DataFrame(rows).to_csv(OUT_DIR / "summary_metrics.csv", index=False)

    print(f"\n=== COMPLETE in {time.time()-t0_all:.1f}s | Peak RSS={peak_rss_mb:.1f} MB | KDF={kdf_us:.2f} us | SRHT={srht_ms:.3f} ms ===")


if __name__ == "__main__":
    main()
