# -*- coding: utf-8 -*-
"""
Export BiSeNetV2 (Cityscapes, n_classes=19) to ONNX (static 512x1024, NCHW).

- ckpt (.pth): E:\File\PycharmProject\MCC_LHL\download\model_final_v2_city.pth
- repo:       E:\File\PycharmProject\MCC_LHL\third_party\BiSeNet   (CoinCheung/BiSeNet)
- output:     <project_root>\weights\bisenetv2_cityscapes_1024x512.onnx
"""

import sys
from pathlib import Path
import torch

# ---- 固定路径（按你给的路径） ----
CKPT_PATH = Path(r"E:\File\PycharmProject\MCC_LHL\download\model_final_v2_city.pth")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_DIR = PROJECT_ROOT / "github_code" / "BiSeNet-master"     # 你刚 clone/解压的目录
OUT_DIR = PROJECT_ROOT / "weights"
OUT_PATH = OUT_DIR / "bisenetv2_cityscapes_1024x512.onnx"

# ---- 把仓库加到 sys.path，并按 CoinCheung 结构导入 ----
# CoinCheung/BiSeNet 的 BiSeNetV2 一般在 lib/models/bisenetv2.py
sys.path.insert(0, str(REPO_DIR))
try:
    from lib.models.bisenetv2 import BiSeNetV2   # ← 关键：按该仓库的实际结构导入
except Exception as e:
    raise ImportError(
        f"无法从 {REPO_DIR} 导入 BiSeNetV2（尝试 from lib.models.bisenetv2 import BiSeNetV2 失败）。\n"
        f"请确认该目录存在并包含 lib/models/bisenetv2.py。\n"
        f"原始错误：{e}"
    )

def clean_state_dict(state):
    new_state = {}
    for k, v in state.items():
        nk = k
        if nk.startswith("module."): nk = nk[len("module."):]
        if nk.startswith("net."):    nk = nk[len("net."):]
        new_state[nk] = v
    return new_state

def main():
    print(f"[INFO] Project root     : {PROJECT_ROOT}")
    print(f"[INFO] Checkpoint (.pth): {CKPT_PATH}")
    print(f"[INFO] Repo dir         : {REPO_DIR}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if not CKPT_PATH.exists():
        raise FileNotFoundError(f"Checkpoint not found: {CKPT_PATH}")
    if not (REPO_DIR / "lib" / "models" / "bisenetv2.py").exists():
        raise FileNotFoundError(f"未找到 {REPO_DIR}/lib/models/bisenetv2.py，请检查仓库放置位置是否正确")

    # 1) 构建模型
    n_classes = 19
    model = BiSeNetV2(n_classes)
    # 2) 加载权重
    ckpt = torch.load(str(CKPT_PATH), map_location="cpu")
    state = ckpt.get("state_dict", ckpt)
    state = clean_state_dict(state)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:    print(f"[WARN] Missing keys: {list(missing)}")
    if unexpected: print(f"[WARN] Unexpected keys: {list(unexpected)}")
    model.eval()

    # 3) 导出 ONNX（静态 512x1024，OpenCV DNN 最省心）
    dummy = torch.randn(1, 3, 512, 1024)
    print(f"[INFO] Exporting to ONNX: {OUT_PATH}")
    torch.onnx.export(
        model, dummy, str(OUT_PATH),
        input_names=["input"], output_names=["logits"],
        opset_version=12, do_constant_folding=True
    )
    print("[INFO] Export done.")

    # 4) 可选：onnxruntime 快速自检
    try:
        import onnxruntime as ort
        import numpy as np
        sess = ort.InferenceSession(str(OUT_PATH), providers=["CPUExecutionProvider"])
        y = sess.run(None, {"input": dummy.numpy().astype("float32")})
        print(f"[INFO] ORT ok. logits shape: {y[0].shape} (期望 ~[1,19,512,1024])")
    except Exception as e:
        print(f"[WARN] Skip ORT check: {e}")

    print("[OK] ONNX saved:", OUT_PATH)

if __name__ == "__main__":
    main()
