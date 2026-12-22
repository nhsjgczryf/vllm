"""Compare the native extension with the plugin's packed Numba path."""

import os
import random
import time

import numpy as np
import torch

from pixelprune.patches import packed_pred2d as pp


def run(dtype):
    assert pp._packed is not None and pp.njit is not None
    torch.set_num_threads(1)
    torch.manual_seed(57)
    rng = random.Random(57)
    grid = torch.tensor([[1, 64, 64]])
    native = pp._packed
    pixels = torch.empty((4096, 1536))
    for kind in ["noise", "flat", "mixed", "low-contrast"]:
        pixels.uniform_(-1, 1)
        if kind == "flat":
            pixels.zero_()
        elif kind == "mixed":
            pixels[:3072].zero_()
        elif kind == "low-contrast":
            pixels.mul_(0.01)
        raw = ((pixels + 1) * 127.5).round().byte()
        data = raw if dtype == torch.uint8 else raw.float() / 127.5 - 1
        for tau in [0, 4 / 255]:
            os.environ["PIXELPRUNE_THRESHOLD"] = str(tau)
            times = {"cpp": [], "numba": []}
            cpu = {"cpp": [], "numba": []}
            for run_id in range(57):
                results = {}
                for name in rng.sample(list(times), 2):
                    pp._packed = native if name == "cpp" else None
                    start = time.perf_counter_ns()
                    thread = time.thread_time_ns()
                    results[name] = pp.select_packed(data, grid, 2)[0]
                    elapsed = (time.thread_time_ns() - thread) / 1e6
                    duration = (time.perf_counter_ns() - start) / 1e6
                    if run_id >= 6:
                        times[name].append(duration)
                        cpu[name].append(elapsed)
                assert torch.equal(results["cpp"], results["numba"])
            print(
                dtype,
                kind,
                round(tau * 255),
                len(results["cpp"]),
                "thread_ms",
                {
                    k: np.percentile(v, [50, 95]).round(4).tolist()
                    for k, v in cpu.items()
                },
                "wall_ms",
                {
                    k: np.percentile(v, [50, 95]).round(4).tolist()
                    for k, v in times.items()
                },
                flush=True,
            )
    pp._packed = native


if __name__ == "__main__":
    run(torch.uint8)
    run(torch.float32)
