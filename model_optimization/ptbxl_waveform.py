"""PTB-XL 100Hz 12-lead WFDB waveform acquisition, preprocessing, SE-ResNet1D training, and multimodal fusion."""

from __future__ import annotations

import ctypes
import importlib.util
import json
import math
import os
import shutil
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from model_evaluation.metrics import (
    bootstrap_binary_confidence_intervals,
    compute_binary_metrics,
    select_validation_threshold,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PHYSIONET_PTBXL_BASE = "https://physionet.org/files/ptb-xl/1.0.3"
USER_AGENT = "ShiftGuard-Academic-Research/0.2 (Python urllib)"


def _get_windows_or_posix_ram_gb() -> tuple[float | None, float | None]:
    """Read total and free physical RAM without requiring external psutil."""
    try:
        import psutil  # type: ignore

        vm = psutil.virtual_memory()
        return round(vm.total / 1e9, 2), round(vm.available / 1e9, 2)
    except Exception:
        pass
    if os.name == "nt":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            return round(stat.ullTotalPhys / 1e9, 2), round(stat.ullAvailPhys / 1e9, 2)
    return None, None


def inspect_compute_environment(root_dir: Path | None = None) -> dict[str, Any]:
    """Check RAM, CPU, disk free space, GPU/CUDA, and optional ML packages upfront (Section 10)."""
    root = root_dir or PROJECT_ROOT
    total_ram_gb, avail_ram_gb = _get_windows_or_posix_ram_gb()
    disk = shutil.disk_usage(root)
    has_torch = importlib.util.find_spec("torch") is not None
    cuda_available = False
    gpu_name = None
    if has_torch:
        try:
            import torch  # type: ignore

            cuda_available = bool(torch.cuda.is_available())
            if cuda_available:
                gpu_name = str(torch.cuda.get_device_name(0))
        except Exception:
            pass

    return {
        "cpu_logical_cores": int(os.cpu_count() or 1),
        "total_ram_gb": total_ram_gb,
        "available_ram_gb": avail_ram_gb,
        "disk_free_gb": round(disk.free / 1e9, 2),
        "cuda_available": cuda_available,
        "gpu_name": gpu_name,
        "packages": {
            "torch": has_torch,
            "wfdb": importlib.util.find_spec("wfdb") is not None,
            "lightgbm": importlib.util.find_spec("lightgbm") is not None,
            "catboost": importlib.util.find_spec("catboost") is not None,
            "optuna": importlib.util.find_spec("optuna") is not None,
            "xgboost": importlib.util.find_spec("xgboost") is not None,
        },
        "ptbxl_100hz_estimated_disk_gb": 1.65,
        "ptbxl_100hz_cached_tensor_gb": 0.52,
    }


def _download_single_url(url: str, dest: Path, timeout: int = 30) -> tuple[bool, str]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        return True, "cached"
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "*/*"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if getattr(resp, "status", 200) >= 400:
                return False, f"http_{getattr(resp, 'status', 'err')}"
            payload = resp.read()
        if not payload or payload[:15].lstrip().lower().startswith((b"<!doctype html", b"<html")):
            return False, "html_or_empty"
        tmp.write_bytes(payload)
        tmp.replace(dest)
        return True, "downloaded"
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        return False, str(exc)


def parse_wfdb_hea_and_dat(hea_path: Path, dat_path: Path, target_len: int = 1000) -> np.ndarray:
    """Parse WFDB 16-bit signed binary (.dat + .hea) into float32 (12, target_len) array with zero truncation leaks."""
    lines = [ln.strip() for ln in hea_path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip() and not ln.startswith("#")]
    if not lines:
        raise ValueError(f"Empty WFDB header: {hea_path}")
    header_parts = lines[0].split()
    n_sig = int(header_parts[1])
    gains: list[float] = []
    baselines: list[float] = []
    for sig_line in lines[1 : 1 + n_sig]:
        tokens = sig_line.split()
        # Format: file fmt gain/unit ... adc_zero initial_val
        gain_tok = tokens[2].split("/")[0] if len(tokens) > 2 else "1000"
        gain_val = float(gain_tok.split("(")[0]) if "(" in gain_tok else float(gain_tok)
        baseline_val = 0.0
        if "(" in tokens[2] and ")" in tokens[2]:
            baseline_val = float(tokens[2].split("(")[1].split(")")[0])
        elif len(tokens) > 4:
            try:
                baseline_val = float(tokens[4])
            except ValueError:
                baseline_val = 0.0
        gains.append(gain_val if gain_val != 0.0 else 1000.0)
        baselines.append(baseline_val)

    raw_i16 = np.fromfile(dat_path, dtype="<i2")
    if raw_i16.size < n_sig or raw_i16.size % n_sig != 0:
        raise ValueError(f"Corrupt WFDB dat size {raw_i16.size} for {n_sig} leads in {dat_path}")
    sig = raw_i16.reshape(-1, n_sig).astype(np.float32)  # (T, C)
    gains_arr = np.asarray(gains, dtype=np.float32)[None, :]
    base_arr = np.asarray(baselines, dtype=np.float32)[None, :]
    mv = (sig - base_arr) / gains_arr  # (T, 12) in mV

    # Handle rare variable-length signals deterministically without leakage
    t_len = mv.shape[0]
    if t_len < target_len:
        pad = np.zeros((target_len - t_len, mv.shape[1]), dtype=np.float32)
        mv = np.vstack([mv, pad])
    elif t_len > target_len:
        mv = mv[:target_len, :]

    if mv.shape[1] != 12:
        out = np.zeros((target_len, 12), dtype=np.float32)
        c_copy = min(12, mv.shape[1])
        out[:, :c_copy] = mv[:, :c_copy]
        mv = out

    return mv.T.astype(np.float32)  # (12, 1000)


def preprocess_ecg_signal(signal_12xT: np.ndarray) -> np.ndarray:
    """Apply baseline wander detrending (~0.6s moving average) and per-lead robust standardization."""
    x = np.asarray(signal_12xT, dtype=np.float32)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    # Moving-average high-pass baseline wander removal (window=61 samples @ 100Hz ~= 0.61s)
    k = 61
    pad = k // 2
    padded = np.pad(x, ((0, 0), (pad, pad)), mode="edge")
    csum = np.cumsum(padded, axis=1, dtype=np.float64)
    csum = np.pad(csum, ((0, 0), (1, 0)), mode="constant", constant_values=0.0)
    baseline = ((csum[:, k:] - csum[:, :-k]) / float(k)).astype(np.float32)
    detrended = x - baseline

    # Per-lead standardization strictly within this single recording (zero cross-patient leakage)
    med = np.median(detrended, axis=1, keepdims=True)
    centered = detrended - med
    std = np.std(centered, axis=1, keepdims=True)
    normed = np.where(std > 1e-4, centered / std, 0.0)
    return np.clip(normed, -12.0, 12.0).astype(np.float16)


def prepare_ptbxl_waveforms(
    root_dir: Path | None = None,
    max_workers: int = 12,
    download_if_missing: bool = True,
) -> dict[str, Any]:
    """Ensure patient-disjoint PTB-XL 100Hz WFDB signals matching `ptbxl_ecg_structured` are cached cleanly."""
    root = root_dir or PROJECT_ROOT
    cache_dir = root / "datasets" / "interim" / "ptbxl_waveforms_100hz"
    cache_dir.mkdir(parents=True, exist_ok=True)
    meta_cache = cache_dir / "waveform_manifest.json"
    required_files = [
        cache_dir / "X_train_wf.npy",
        cache_dir / "X_val_wf.npy",
        cache_dir / "X_test_wf.npy",
        cache_dir / "y_train.npy",
        cache_dir / "y_val.npy",
        cache_dir / "y_test.npy",
        cache_dir / "train_groups.npy",
        meta_cache,
    ]
    if all(p.is_file() for p in required_files):
        info = json.loads(meta_cache.read_text(encoding="utf-8"))
        if info.get("status") == "ready":
            return info

    env = inspect_compute_environment(root)
    meta_path = root / "datasets" / "processed" / "ptbxl_structured_metadata.csv"
    unig_path = root / "datasets" / "raw" / "ecg" / "unig_features.csv"
    if not meta_path.is_file() or not unig_path.is_file():
        return {"status": "blocked_missing_ptbxl_metadata"}

    meta_df = pd.read_csv(
        meta_path,
        usecols=["ecg_id", "patient_id", "strat_fold", "filename_lr", "ecg_superclass_norm"],
    )
    unig_ids = pd.read_csv(unig_path, usecols=["ecg_id"])
    merged = meta_df.merge(unig_ids, on="ecg_id", how="inner")
    merged["target"] = (merged["ecg_superclass_norm"] == 0).astype(int)

    wfdb_root = root / "datasets" / "raw" / "ecg" / "ptbxl_wfdb"
    # Check how many .hea/.dat pairs already exist locally
    missing_tasks: list[tuple[str, Path]] = []
    for rel in merged["filename_lr"].astype(str).tolist():
        for ext in (".hea", ".dat"):
            dest = wfdb_root / f"{rel}{ext}"
            if not (dest.is_file() and dest.stat().st_size > 0):
                missing_tasks.append((f"{PHYSIONET_PTBXL_BASE}/{rel}{ext}", dest))

    if missing_tasks and not download_if_missing:
        return {
            "status": "blocked_waveforms_not_downloaded",
            "missing_files": len(missing_tasks),
            "total_records": int(len(merged)),
        }

    if missing_tasks and float(env["disk_free_gb"]) < 2.2:
        return {
            "status": "blocked_insufficient_disk",
            "disk_free_gb": env["disk_free_gb"],
            "missing_files": len(missing_tasks),
        }

    failed_downloads = 0
    if missing_tasks:
        print(
            f"  -> [ptbxl_wfdb] Downloading {len(missing_tasks)} 100Hz WFDB files ({len(merged)} ECG records) from PhysioNet...",
            flush=True,
        )
        t_dl = time.perf_counter()
        completed = 0
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = [pool.submit(_download_single_url, url, dest, 35) for url, dest in missing_tasks]
            for fut in as_completed(futures):
                ok, _ = fut.result()
                if not ok:
                    failed_downloads += 1
                completed += 1
                if completed % 4000 == 0 or completed == len(missing_tasks):
                    elapsed = time.perf_counter() - t_dl
                    print(
                        f"     downloaded/checked {completed}/{len(missing_tasks)} files in {elapsed:.1f}s (errors={failed_downloads})",
                        flush=True,
                    )
                if completed >= 40 and failed_downloads > 25 and failed_downloads > 0.5 * completed:
                    return {
                        "status": "blocked_network_download_failed",
                        "attempted": completed,
                        "failed": failed_downloads,
                    }

    # Build patient-disjoint preprocessed float16 arrays matching strat_fold 1-8 / 9 / 10
    split_specs = {
        "train": merged[merged["strat_fold"].isin({1, 2, 3, 4, 5, 6, 7, 8})].reset_index(drop=True),
        "val": merged[merged["strat_fold"] == 9].reset_index(drop=True),
        "test": merged[merged["strat_fold"] == 10].reset_index(drop=True),
    }

    parse_failures = 0
    counts: dict[str, int] = {}
    print("  -> [ptbxl_wfdb] Detrending & caching float16 (12x1000) waveform tensors...", flush=True)
    for split_name, frame in split_specs.items():
        n_rows = len(frame)
        arr = np.zeros((n_rows, 12, 1000), dtype=np.float16)
        for i, rel in enumerate(frame["filename_lr"].astype(str).tolist()):
            hea_p = wfdb_root / f"{rel}.hea"
            dat_p = wfdb_root / f"{rel}.dat"
            try:
                raw_sig = parse_wfdb_hea_and_dat(hea_p, dat_p, target_len=1000)
                arr[i] = preprocess_ecg_signal(raw_sig)
            except Exception:
                parse_failures += 1
        np.save(cache_dir / f"X_{split_name}_wf.npy", arr)
        np.save(cache_dir / f"y_{split_name}.npy", frame["target"].to_numpy(dtype=np.int64))
        counts[split_name] = int(n_rows)

    np.save(cache_dir / "train_groups.npy", split_specs["train"]["patient_id"].to_numpy())
    # Verify patient disjointness strictly
    tr_p = set(split_specs["train"]["patient_id"].tolist())
    va_p = set(split_specs["val"]["patient_id"].tolist())
    te_p = set(split_specs["test"]["patient_id"].tolist())
    if (tr_p & va_p) or (tr_p & te_p) or (va_p & te_p):
        raise AssertionError("Patient ID overlap detected across PTB-XL waveform splits!")

    info = {
        "status": "ready",
        "source": f"{PHYSIONET_PTBXL_BASE} (100Hz records100)",
        "sampling_rate_hz": 100,
        "signal_shape": [12, 1000],
        "counts": counts,
        "parse_failures": int(parse_failures),
        "failed_downloads": int(failed_downloads),
        "patient_overlap": 0,
        "cache_dir": str(cache_dir),
    }
    meta_cache.write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


def _build_waveform_models():
    """Construct SE-ResNet1D and LightTCN PyTorch architectures only when torch is available."""
    import torch
    import torch.nn as nn

    class SEBlock1D(nn.Module):
        def __init__(self, channels: int, reduction: int = 8) -> None:
            super().__init__()
            hidden = max(4, channels // reduction)
            self.fc = nn.Sequential(
                nn.Linear(channels, hidden),
                nn.SiLU(),
                nn.Linear(hidden, channels),
                nn.Sigmoid(),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            s = x.mean(dim=-1)
            w = self.fc(s).unsqueeze(-1)
            return x * w

    class ResBlock1D(nn.Module):
        def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 7, stride: int = 1, dropout: float = 0.15) -> None:
            super().__init__()
            pad = kernel_size // 2
            self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, stride=stride, padding=pad, bias=False)
            self.bn1 = nn.BatchNorm1d(out_ch)
            self.act = nn.SiLU()
            self.drop = nn.Dropout(dropout)
            self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, stride=1, padding=pad, bias=False)
            self.bn2 = nn.BatchNorm1d(out_ch)
            self.se = SEBlock1D(out_ch)
            self.shortcut = (
                nn.Sequential(nn.Conv1d(in_ch, out_ch, 1, stride=stride, bias=False), nn.BatchNorm1d(out_ch))
                if (in_ch != out_ch or stride != 1)
                else nn.Identity()
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = self.drop(self.act(self.bn1(self.conv1(x))))
            out = self.se(self.bn2(self.conv2(out)))
            return self.act(out + self.shortcut(x))

    class SEResNet1DECG(nn.Module):
        """Multi-scale 12-lead ECG residual CNN with Squeeze-and-Excitation pooling."""

        def __init__(self, in_leads: int = 12, base_ch: int = 32, dropout: float = 0.25) -> None:
            super().__init__()
            b1 = base_ch // 2
            b2 = base_ch - b1
            self.stem3 = nn.Conv1d(in_leads, b1, kernel_size=5, stride=2, padding=2, bias=False)
            self.stem15 = nn.Conv1d(in_leads, b2, kernel_size=15, stride=2, padding=7, bias=False)
            self.stem_bn = nn.BatchNorm1d(base_ch)
            self.stem_act = nn.SiLU()
            self.layer1 = ResBlock1D(base_ch, base_ch, kernel_size=7, stride=1, dropout=0.10)
            self.layer2 = ResBlock1D(base_ch, base_ch * 2, kernel_size=7, stride=2, dropout=0.15)
            self.layer3 = ResBlock1D(base_ch * 2, base_ch * 3, kernel_size=5, stride=2, dropout=0.15)
            self.layer4 = ResBlock1D(base_ch * 3, base_ch * 4, kernel_size=5, stride=2, dropout=0.20)
            feat_dim = base_ch * 4 * 2
            self.head = nn.Sequential(
                nn.Dropout(dropout),
                nn.Linear(feat_dim, 64),
                nn.SiLU(),
                nn.Dropout(dropout * 0.5),
                nn.Linear(64, 1),
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.stem_act(self.stem_bn(torch.cat([self.stem3(x), self.stem15(x)], dim=1)))
            h = self.layer4(self.layer3(self.layer2(self.layer1(h))))
            pooled = torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=1)
            return self.head(pooled).squeeze(-1)

    class LightTCNECG(nn.Module):
        """Lightweight dilated temporal 1D CNN for fast architecture comparison."""

        def __init__(self, in_leads: int = 12, ch: int = 48) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv1d(in_leads, ch, kernel_size=9, stride=2, padding=4, bias=False),
                nn.BatchNorm1d(ch),
                nn.GELU(),
                nn.Conv1d(ch, ch, kernel_size=5, dilation=2, padding=4, bias=False),
                nn.BatchNorm1d(ch),
                nn.GELU(),
                nn.Dropout(0.15),
                nn.Conv1d(ch, ch * 2, kernel_size=5, stride=2, dilation=2, padding=4, bias=False),
                nn.BatchNorm1d(ch * 2),
                nn.GELU(),
                nn.Conv1d(ch * 2, ch * 2, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm1d(ch * 2),
                nn.GELU(),
            )
            self.fc = nn.Sequential(nn.Dropout(0.25), nn.Linear(ch * 4, 1))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.net(x)
            return self.fc(torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=1)).squeeze(-1)

    return SEResNet1DECG, LightTCNECG


def _augment_ecg_batch(xb: "Any", rng: np.random.Generator) -> "Any":
    """Morphology-preserving ECG waveform augmentation (zero polarity flips!)."""
    import torch

    bsz, n_leads, n_t = xb.shape
    out = xb.clone()
    # Small amplitude jitter 0.90-1.10
    scales = torch.as_tensor(rng.uniform(0.90, 1.10, size=(bsz, 1, 1)).astype(np.float32), device=out.device)
    out = out * scales
    # Small time circular shift <= 20 samples (0.2s)
    shift = int(rng.integers(-20, 21))
    if shift != 0:
        out = torch.roll(out, shifts=shift, dims=2)
    # Mild additive sensor noise
    out = out + 0.025 * torch.randn_like(out)
    # Mild single-lead cutout (p=0.12)
    if rng.random() < 0.12:
        drop_lead = int(rng.integers(0, n_leads))
        out[:, drop_lead, :] = 0.0
    return out


def _train_single_torch_model(
    model_fn: Any,
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    use_focal: bool,
    seed: int,
    device_str: str,
    label: str,
) -> tuple[Any, dict[str, np.ndarray], list[dict[str, Any]]]:
    import gc
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, Dataset

    class _IndexedECGDataset(Dataset):
        def __init__(self, X_mmap: np.ndarray, y_arr: np.ndarray) -> None:
            self.X = X_mmap
            self.y = y_arr

        def __len__(self) -> int:
            return len(self.y)

        def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
            return torch.from_numpy(np.array(self.X[idx], dtype=np.float32)), torch.tensor(float(self.y[idx]), dtype=torch.float32)

    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device(device_str)

    pos_cnt = max(float(np.sum(y_tr == 1)), 1.0)
    neg_cnt = max(float(np.sum(y_tr == 0)), 1.0)
    pos_w = torch.tensor([neg_cnt / pos_cnt], dtype=torch.float32, device=device)

    model = model_fn().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1), eta_min=lr * 0.05)

    def _loss_fn(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce = nn.functional.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        if use_focal:
            pt = torch.exp(-bce)
            alpha = torch.where(targets > 0.5, torch.tensor(0.55, device=device), torch.tensor(0.45, device=device))
            return (alpha * ((1.0 - pt) ** 1.5) * bce).mean()
        w = torch.where(targets > 0.5, pos_w, torch.ones_like(targets))
        return (w * bce).mean()

    tr_ds = _IndexedECGDataset(X_tr, y_tr)
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, drop_last=False)

    def _predict_probs(X_arr: np.ndarray) -> np.ndarray:
        model.eval()
        preds: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(X_arr), batch_size * 2):
                xb = torch.from_numpy(np.array(X_arr[start : start + batch_size * 2], dtype=np.float32)).to(device)
                probs = torch.sigmoid(model(xb)).detach().cpu().numpy()
                preds.append(probs)
        return np.concatenate(preds, axis=0)

    gc.collect()

    best_auc = -1.0
    best_state: dict[str, Any] | None = None
    history: list[dict[str, Any]] = []

    for ep in range(1, epochs + 1):
        t_ep = time.perf_counter()
        model.train()
        total_loss = 0.0
        n_batches = 0
        for xb_half, yb in tr_loader:
            xb = _augment_ecg_batch(xb_half.float().to(device), rng)
            yb = yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = _loss_fn(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            total_loss += float(loss.item())
            n_batches += 1
        scheduler.step()

        va_probs = _predict_probs(X_va)
        va_auc = float(roc_auc_score(y_va, va_probs)) if len(np.unique(y_va)) == 2 else 0.5
        va_acc = float(np.mean((va_probs >= 0.50).astype(int) == y_va))
        ep_dur = round(time.perf_counter() - t_ep, 2)
        history.append({"epoch": ep, "train_loss": round(total_loss / max(n_batches, 1), 5), "val_auc": round(va_auc, 5), "val_acc": round(va_acc, 5), "sec": ep_dur})
        print(f"    [{label}] epoch {ep}/{epochs} ({ep_dur}s) | loss={history[-1]['train_loss']:.4f} | val AUC={va_auc:.4f} Acc={va_acc:.4f}", flush=True)
        if va_auc > best_auc:
            best_auc = va_auc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    return model, {"val": _predict_probs(X_va), "_predict_fn": _predict_probs}, history  # type: ignore[dict-item]


def run_ptbxl_waveform_and_fusion(
    tabular_oof_probs: np.ndarray | None = None,
    tabular_val_probs: np.ndarray | None = None,
    tabular_test_probs: np.ndarray | None = None,
    tabular_label: str = "tabular_champion",
    root_dir: Path | None = None,
    mode: str = "full",
    seed: int = 42,
) -> dict[str, Any]:
    """Train LightTCN + SE-ResNet1D on PTB-XL 100Hz waveforms and fuse with 279-feature tabular OOF probabilities."""
    root = root_dir or PROJECT_ROOT
    env = inspect_compute_environment(root)
    report_path = root / "reports" / "optimization" / "ptbxl_waveform_benchmark.json"
    out_model_dir = root / "saved_models" / "ecg_abnormality_ptbxl" / "waveform_resnet1d"
    out_fusion_dir = root / "saved_models" / "ecg_abnormality_ptbxl" / "waveform_tabular_fusion"

    if not env["packages"]["torch"]:
        res = {
            "status": "blocked_missing_pytorch",
            "compute_env": env,
            "note": "PyTorch is not installed in the Python environment; install `torch` to train 12-lead ResNet1D waveform models.",
        }
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
        return res

    wf_prep = prepare_ptbxl_waveforms(root_dir=root, download_if_missing=True)
    if wf_prep.get("status") != "ready":
        res = {"status": wf_prep.get("status", "waveform_unavailable"), "prep_details": wf_prep, "compute_env": env}
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
        return res

    cache_dir = Path(wf_prep["cache_dir"])
    X_tr = np.load(cache_dir / "X_train_wf.npy", mmap_mode="r")
    X_va = np.load(cache_dir / "X_val_wf.npy", mmap_mode="r")
    X_te = np.load(cache_dir / "X_test_wf.npy", mmap_mode="r")
    y_tr = np.load(cache_dir / "y_train.npy")
    y_va = np.load(cache_dir / "y_val.npy")
    y_te = np.load(cache_dir / "y_test.npy")
    tr_groups = np.load(cache_dir / "train_groups.npy", allow_pickle=True)

    device_str = "cuda" if env["cuda_available"] else "cpu"
    epochs = (14 if mode == "full" else 8) if device_str == "cuda" else (8 if mode == "full" else 5)
    oof_epochs = (10 if mode == "full" else 6) if device_str == "cuda" else (5 if mode == "full" else 4)
    batch_size = 128

    import torch

    SEResNet1DECG, LightTCNECG = _build_waveform_models()
    candidates: list[dict[str, Any]] = []

    print(f"=== Phase 2 Waveform Training on PTB-XL 100Hz ({device_str}, mode={mode}, epochs={epochs}) ===", flush=True)
    t0 = time.perf_counter()
    # Focus on SE-ResNet1D (Weighted BCE) first so even CPU/quick mode gets deep waveform signal fast
    res_bce_model, res_bce_res, res_bce_hist = _train_single_torch_model(
        lambda: SEResNet1DECG(in_leads=12, base_ch=32, dropout=0.25),
        X_tr,
        y_tr,
        X_va,
        y_va,
        epochs=epochs,
        batch_size=batch_size,
        lr=1.2e-3,
        use_focal=False,
        seed=seed,
        device_str=device_str,
        label="waveform_se_resnet1d_bce",
    )
    bce_va_p = res_bce_res["val"]
    candidates.append(
        {
            "label": "waveform_se_resnet1d_bce",
            "val_auc": float(roc_auc_score(y_va, bce_va_p)),
            "val_acc": float(np.mean((bce_va_p >= 0.50).astype(int) == y_va)),
            "history": res_bce_hist,
            "model": res_bce_model,
            "val_probs": bce_va_p,
            "predict_fn": res_bce_res["_predict_fn"],
        }
    )

    if mode == "full":
        tcn_model, tcn_res, tcn_hist = _train_single_torch_model(
            lambda: LightTCNECG(in_leads=12, ch=48),
            X_tr,
            y_tr,
            X_va,
            y_va,
            epochs=max(epochs - 2, 4),
            batch_size=batch_size,
            lr=1.5e-3,
            use_focal=False,
            seed=seed,
            device_str=device_str,
            label="waveform_light_tcn",
        )
        tcn_va_p = tcn_res["val"]
        candidates.append(
            {
                "label": "waveform_light_tcn",
                "val_auc": float(roc_auc_score(y_va, tcn_va_p)),
                "val_acc": float(np.mean((tcn_va_p >= 0.50).astype(int) == y_va)),
                "history": tcn_hist,
                "model": tcn_model,
                "val_probs": tcn_va_p,
                "predict_fn": tcn_res["_predict_fn"],
            }
        )

        res_foc_model, res_foc_res, res_foc_hist = _train_single_torch_model(
            lambda: SEResNet1DECG(in_leads=12, base_ch=32, dropout=0.25),
            X_tr,
            y_tr,
            X_va,
            y_va,
            epochs=epochs,
            batch_size=batch_size,
            lr=1.2e-3,
            use_focal=True,
            seed=seed + 7,
            device_str=device_str,
            label="waveform_se_resnet1d_focal",
        )
        foc_va_p = res_foc_res["val"]
        candidates.append(
            {
                "label": "waveform_se_resnet1d_focal",
                "val_auc": float(roc_auc_score(y_va, foc_va_p)),
                "val_acc": float(np.mean((foc_va_p >= 0.50).astype(int) == y_va)),
                "history": res_foc_hist,
                "model": res_foc_model,
                "val_probs": foc_va_p,
                "predict_fn": res_foc_res["_predict_fn"],
            }
        )

    best_wf = max(candidates, key=lambda c: c["val_auc"])
    wf_va_probs = best_wf["val_probs"]
    wf_thr_rep = select_validation_threshold(y_va, wf_va_probs, min_sensitivity=0.82, score_kind="probability")
    wf_thr = float(wf_thr_rep["selected_threshold"])
    wf_te_probs = best_wf["predict_fn"](X_te)

    # Save best waveform model checkpoint + val/test probabilities
    out_model_dir.mkdir(parents=True, exist_ok=True)
    torch.save(best_wf["model"].state_dict(), out_model_dir / "model_weights.pt")
    np.save(out_model_dir / "val_probs.npy", wf_va_probs)
    np.save(out_model_dir / "test_probs.npy", wf_te_probs)

    wf_test_sel = compute_binary_metrics(y_te, (wf_te_probs >= wf_thr).astype(int), wf_te_probs)
    wf_test_def = compute_binary_metrics(y_te, (wf_te_probs >= 0.50).astype(int), wf_te_probs)

    # Generate 3-fold patient-disjoint OOF waveform predictions in full mode; use fast validation-weighted fusion in quick mode
    wf_oof_probs = np.zeros(len(y_tr), dtype=np.float64)
    has_oof_wf = False
    if mode == "full" and tabular_oof_probs is not None and tabular_val_probs is not None and tabular_test_probs is not None:
        print("  -> [waveform] Generating 3-fold patient-disjoint OOF predictions for multimodal stacking...", flush=True)
        sgkf = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)
        use_focal_best = "focal" in best_wf["label"]
        use_tcn_best = "light_tcn" in best_wf["label"]
        for fold_idx, (f_tr, f_va) in enumerate(sgkf.split(np.zeros(len(y_tr)), y_tr, groups=tr_groups), 1):
            m_fn = (lambda: LightTCNECG(in_leads=12, ch=48)) if use_tcn_best else (lambda: SEResNet1DECG(in_leads=12, base_ch=32, dropout=0.25))
            _, f_res, _ = _train_single_torch_model(
                m_fn,
                X_tr[f_tr],
                y_tr[f_tr],
                X_tr[f_va],
                y_tr[f_va],
                epochs=oof_epochs,
                batch_size=batch_size,
                lr=1.2e-3,
                use_focal=use_focal_best,
                seed=seed + fold_idx * 11,
                device_str=device_str,
                label=f"{best_wf['label']}_oof_f{fold_idx}",
            )
            wf_oof_probs[f_va] = f_res["val"]
        np.save(out_model_dir / "oof_probs.npy", wf_oof_probs)
        has_oof_wf = True

    # Multimodal Fusion Evaluation (strictly validation-selected, test evaluated ONCE)
    fusion_summary: dict[str, Any] | None = None
    if tabular_val_probs is not None and tabular_test_probs is not None:
        eps = 1e-6
        tab_va = np.clip(tabular_val_probs, eps, 1.0 - eps)
        tab_te = np.clip(tabular_test_probs, eps, 1.0 - eps)
        wf_va = np.clip(wf_va_probs, eps, 1.0 - eps)
        wf_te = np.clip(wf_te_probs, eps, 1.0 - eps)

        fusion_cands: list[dict[str, Any]] = []
        # 1. Weighted probability grid strictly evaluated on validation
        for w_wf in (0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80):
            va_p = w_wf * wf_va + (1.0 - w_wf) * tab_va
            te_p = w_wf * wf_te + (1.0 - w_wf) * tab_te
            cand_entry = {
                "strategy": f"weighted_avg_wf{int(w_wf*100)}_tab{int((1-w_wf)*100)}",
                "val_auc": float(roc_auc_score(y_va, va_p)),
                "val_acc": float(np.mean((va_p >= 0.50).astype(int) == y_va)),
                "val_probs": va_p,
                "test_probs": te_p,
            }
            if has_oof_wf and tabular_oof_probs is not None:
                tab_oof = np.clip(tabular_oof_probs, eps, 1.0 - eps)
                wf_oof = np.clip(wf_oof_probs, eps, 1.0 - eps)
                cand_entry["oof_auc"] = float(roc_auc_score(y_tr, w_wf * wf_oof + (1.0 - w_wf) * tab_oof))
            fusion_cands.append(cand_entry)

        # 2. Out-of-fold Logit-Space Stacking Meta-Learner (when OOF arrays exist)
        if has_oof_wf and tabular_oof_probs is not None:
            tab_oof = np.clip(tabular_oof_probs, eps, 1.0 - eps)
            wf_oof = np.clip(wf_oof_probs, eps, 1.0 - eps)
            X_meta_oof = np.column_stack([np.log(tab_oof / (1.0 - tab_oof)), np.log(wf_oof / (1.0 - wf_oof)), tab_oof * wf_oof])
            X_meta_va = np.column_stack([np.log(tab_va / (1.0 - tab_va)), np.log(wf_va / (1.0 - wf_va)), tab_va * wf_va])
            X_meta_te = np.column_stack([np.log(tab_te / (1.0 - tab_te)), np.log(wf_te / (1.0 - wf_te)), tab_te * wf_te])
            for c_val in (0.25, 1.0):
                meta_lr = LogisticRegression(C=c_val, max_iter=1000, random_state=seed)
                meta_lr.fit(X_meta_oof, y_tr)
                va_p = meta_lr.predict_proba(X_meta_va)[:, 1]
                te_p = meta_lr.predict_proba(X_meta_te)[:, 1]
                oof_p = meta_lr.predict_proba(X_meta_oof)[:, 1]
                fusion_cands.append(
                    {
                        "strategy": f"oof_logit_stacking_C{c_val}",
                        "oof_auc": float(roc_auc_score(y_tr, oof_p)),
                        "val_auc": float(roc_auc_score(y_va, va_p)),
                        "val_acc": float(np.mean((va_p >= 0.50).astype(int) == y_va)),
                        "val_probs": va_p,
                        "test_probs": te_p,
                        "meta_model": meta_lr,
                    }
                )

        best_fus = max(fusion_cands, key=lambda c: 0.5 * c["val_auc"] + 0.5 * c["val_acc"])
        fus_thr_rep = select_validation_threshold(y_va, best_fus["val_probs"], min_sensitivity=0.82, score_kind="probability")
        fus_thr = float(fus_thr_rep["selected_threshold"])
        fus_te_p = best_fus["test_probs"]
        fus_sel = compute_binary_metrics(y_te, (fus_te_p >= fus_thr).astype(int), fus_te_p)
        fus_def = compute_binary_metrics(y_te, (fus_te_p >= 0.50).astype(int), fus_te_p)
        fus_ci = bootstrap_binary_confidence_intervals(
            y_te, (fus_te_p >= fus_thr).astype(int), fus_te_p, n_resamples=400, random_state=seed
        )

        out_fusion_dir.mkdir(parents=True, exist_ok=True)
        np.save(out_fusion_dir / "val_probs.npy", best_fus["val_probs"])
        np.save(out_fusion_dir / "test_probs.npy", fus_te_p)
        if "meta_model" in best_fus:
            joblib.dump(best_fus["meta_model"], out_fusion_dir / "meta_stacker.joblib")

        fusion_summary = {
            "tabular_source": tabular_label,
            "waveform_source": best_wf["label"],
            "selected_fusion_strategy": best_fus["strategy"],
            "validation_selected_threshold": fus_thr,
            "threshold_selection": fus_thr_rep,
            "test_metrics_at_selected_threshold": fus_sel,
            "test_metrics_at_default_threshold": fus_def,
            "test_bootstrap_95ci": fus_ci,
            "all_fusion_candidates_val": [
                {k: round(v, 6) if isinstance(v, float) else v for k, v in c.items() if k not in {"val_probs", "test_probs", "meta_model"}}
                for c in fusion_cands
            ],
        }
        (out_fusion_dir / "fusion_metadata.json").write_text(json.dumps(fusion_summary, indent=2), encoding="utf-8")

    benchmark = {
        "status": "completed",
        "compute_env": env,
        "device_used": device_str,
        "duration_sec": round(time.perf_counter() - t0, 2),
        "waveform_prep": wf_prep,
        "waveform_candidates": [
            {"label": c["label"], "val_auc": round(c["val_auc"], 6), "val_acc": round(c["val_acc"], 6), "history": c["history"]}
            for c in candidates
        ],
        "selected_waveform_model": best_wf["label"],
        "waveform_selected_threshold": wf_thr,
        "waveform_test_metrics_at_selected": wf_test_sel,
        "waveform_test_metrics_at_default": wf_test_def,
        "multimodal_fusion": fusion_summary,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(benchmark, indent=2), encoding="utf-8")
    return benchmark
