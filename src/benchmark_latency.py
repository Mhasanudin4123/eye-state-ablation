"""E5: efficiency benchmark (params, CPU/GPU latency, throughput, optional ONNX export).

python src/benchmark_latency.py --img-size 96 --out results/E5_latency.csv
"""
import argparse
import time

import pandas as pd
import torch

from models import build_model, count_params

DEFAULT = ["notebook_cnn", "mobilenetv3_small_100", "resnet18", "efficientnet_b0",
           "convnext_atto", "deit_tiny_patch16_224", "inception_v3"]


@torch.no_grad()
def bench(model, x, n_warm=10, n_iter=100):
    for _ in range(n_warm):
        model(x)
    if x.is_cuda:
        torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(n_iter):
        model(x)
    if x.is_cuda:
        torch.cuda.synchronize()
    return (time.perf_counter() - t) / n_iter * 1000  # ms / batch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=DEFAULT)
    ap.add_argument("--img-size", type=int, default=96)
    ap.add_argument("--onnx", action="store_true")
    ap.add_argument("--out", default="results/E5_latency.csv")
    a = ap.parse_args()
    rows = []
    for name in a.models:
        m = build_model(name, a.img_size, pretrained=False).eval()
        r = dict(model=name, img_size=a.img_size, params_M=count_params(m) / 1e6)
        r["cpu_ms_b1"] = bench(m, torch.randn(1, 3, a.img_size, a.img_size), n_iter=50)
        if torch.cuda.is_available():
            g = m.cuda()
            r["gpu_ms_b1"] = bench(g, torch.randn(1, 3, a.img_size, a.img_size, device="cuda"))
            ms = bench(g, torch.randn(256, 3, a.img_size, a.img_size, device="cuda"), n_iter=30)
            r["gpu_img_per_s_b256"] = 256 / (ms / 1000)
            m = m.cpu()
        if a.onnx:
            path = a.out.replace(".csv", f"_{name}.onnx")
            torch.onnx.export(m, torch.randn(1, 3, a.img_size, a.img_size), path, opset_version=17)
            r["onnx"] = path
        print(r)
        rows.append(r)
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print("saved", a.out)


if __name__ == "__main__":
    main()
