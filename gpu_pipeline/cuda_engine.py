"""CUDA GPU-accelerated neural network & face embedding engine (PyTorch CUDA)."""

from __future__ import annotations

import time
from typing import Any

from nn_scratch.face import make_synthetic_faces


def get_gpu_status() -> dict[str, Any]:
    """Query CUDA GPU hardware availability, VRAM, and compute capability."""
    try:
        import torch
    except ImportError:
        return {"available": False, "reason": "torch not installed", "device": "cpu"}

    if not torch.cuda.is_available():
        return {"available": False, "reason": "CUDA unavailable", "device": "cpu"}

    props = torch.cuda.get_device_properties(0)
    return {
        "available": True,
        "device": "cuda:0",
        "name": props.name,
        "cuda_version": torch.version.cuda or "unknown",
        "torch_version": torch.__version__,
        "capability": f"sm_{props.major}{props.minor}",
        "total_vram_mb": round(props.total_memory / (1024 * 1024)),
        "allocated_vram_mb": round(torch.cuda.memory_allocated(0) / (1024 * 1024), 2),
    }


class FacePipelineCUDA:
    """PyTorch CUDA CNN Face Embedding Encoder trained on RTX GPU."""

    def __init__(self, image_size: int = 24, emb_dim: int = 16) -> None:
        import torch
        import torch.nn as nn
        import torch.nn.functional as F

        self.torch = torch
        self.F = F
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.image_size = image_size
        self.emb_dim = emb_dim

        class _Encoder(nn.Module):
            def __init__(self, sz: int, dim: int) -> None:
                super().__init__()
                flat_dim = 24 * (sz // 4) * (sz // 4)
                self.net = nn.Sequential(
                    nn.Conv2d(3, 16, kernel_size=3, padding=1),
                    nn.ReLU(),
                    nn.MaxPool2d(2),
                    nn.Conv2d(16, 24, kernel_size=3, padding=1),
                    nn.ReLU(),
                    nn.MaxPool2d(2),
                    nn.Flatten(),
                    nn.Linear(flat_dim, dim),
                )

            def forward(self, x):
                return F.normalize(self.net(x), p=2, dim=-1)

        self.model = _Encoder(image_size, emb_dim).to(self.device)
        self.gallery: dict[str, list[float]] = {}
        self.names: list[str] = []

    def train_synthetic(self, epochs: int = 30, seed: int = 42) -> dict[str, Any]:
        import random

        torch = self.torch
        torch.manual_seed(seed)
        imgs_chw, labels, names = make_synthetic_faces(
            samples_per_id=8, size=self.image_size, noise=0.04, seed=seed
        )
        x_gpu = torch.tensor(imgs_chw, dtype=torch.float32, device=self.device)
        by_id: dict[int, list[int]] = {}
        for idx, lbl in enumerate(labels):
            by_id.setdefault(lbl, []).append(idx)

        rng = random.Random(seed)
        opt = torch.optim.AdamW(self.model.parameters(), lr=0.008, weight_decay=1e-4)
        losses: list[float] = []

        self.model.train()
        for _ in range(epochs):
            idx_a, idx_b, same = [], [], []
            for pid in range(len(names)):
                pool = by_id[pid]
                for _ in range(2):
                    i1, i2 = rng.sample(pool, 2)
                    idx_a.append(i1)
                    idx_b.append(i2)
                    same.append(1.0)
                    other = rng.choice([k for k in range(len(names)) if k != pid])
                    idx_a.append(rng.choice(pool))
                    idx_b.append(rng.choice(by_id[other]))
                    same.append(0.0)

            ya = torch.tensor(same, dtype=torch.float32, device=self.device)
            opt.zero_grad()
            ea = self.model(x_gpu[idx_a])
            eb = self.model(x_gpu[idx_b])
            sims = (ea * eb).sum(dim=-1)
            pos_loss = ya * (1.0 - sims).pow(2)
            neg_loss = (1.0 - ya) * torch.relu(sims - 0.2).pow(2)
            loss = (pos_loss + neg_loss).mean()
            loss.backward()
            opt.step()
            losses.append(round(float(loss.item()), 4))

        if self.device.type == "cuda":
            torch.cuda.synchronize()

        self.model.eval()
        with torch.no_grad():
            embs = self.model(x_gpu)
            sim_mat = (embs @ embs.T).cpu().tolist()

        same_sims, diff_sims = [], []
        for i in range(len(labels)):
            for j in range(i + 1, len(labels)):
                if labels[i] == labels[j]:
                    same_sims.append(sim_mat[i][j])
                else:
                    diff_sims.append(sim_mat[i][j])

        embs_cpu = embs.cpu().tolist()
        self.names = names
        self.gallery = {name: embs_cpu[by_id[pid][0]] for pid, name in enumerate(names)}
        params = sum(p.numel() for p in self.model.parameters())

        return {
            "device": str(self.device),
            "gpu_name": get_gpu_status().get("name", "CPU"),
            "params": params,
            "losses": losses,
            "mean_same_sim": round(sum(same_sims) / max(1, len(same_sims)), 4),
            "mean_diff_sim": round(sum(diff_sims) / max(1, len(diff_sims)), 4),
            "names": names,
        }

    def embed_chw(self, img_chw: list[list[list[float]]]) -> list[float]:
        torch = self.torch
        self.model.eval()
        with torch.no_grad():
            x = torch.tensor([img_chw], dtype=torch.float32, device=self.device)
            return self.model(x)[0].cpu().tolist()


def benchmark_cuda_vs_cpu(matrix_size: int = 1024, iters: int = 15) -> dict[str, Any]:
    """Benchmark FP32 GEMM throughput (GFLOP/s) on PyTorch CPU vs NVIDIA RTX CUDA GPU."""
    import torch

    n = matrix_size
    flops_per_mm = 2.0 * (n ** 3)

    a_cpu = torch.randn(n, n, dtype=torch.float32)
    b_cpu = torch.randn(n, n, dtype=torch.float32)
    _ = a_cpu @ b_cpu
    t0 = time.perf_counter()
    for _ in range(iters):
        _ = a_cpu @ b_cpu
    cpu_sec = time.perf_counter() - t0
    cpu_gflops = (flops_per_mm * iters) / max(cpu_sec, 1e-9) / 1e9

    status = get_gpu_status()
    if not status["available"]:
        return {
            "matrix_size": n,
            "iters": iters,
            "cuda_available": False,
            "cpu_sec": round(cpu_sec, 4),
            "cpu_gflops": round(cpu_gflops, 1),
            "gpu_sec": None,
            "gpu_gflops": None,
            "gpu_speedup": None,
            "gpu_name": "Unavailable",
        }

    a_gpu = a_cpu.cuda()
    b_gpu = b_cpu.cuda()
    _ = a_gpu @ b_gpu
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    for _ in range(iters):
        _ = a_gpu @ b_gpu
    torch.cuda.synchronize()
    gpu_sec = time.perf_counter() - t1
    gpu_gflops = (flops_per_mm * iters) / max(gpu_sec, 1e-9) / 1e9

    return {
        "matrix_size": n,
        "iters": iters,
        "cuda_available": True,
        "gpu_name": status["name"],
        "vram_mb": status["total_vram_mb"],
        "cpu_sec": round(cpu_sec, 4),
        "cpu_gflops": round(cpu_gflops, 1),
        "gpu_sec": round(gpu_sec, 4),
        "gpu_gflops": round(gpu_gflops, 1),
        "gpu_speedup": round(cpu_sec / max(gpu_sec, 1e-9), 1),
    }
