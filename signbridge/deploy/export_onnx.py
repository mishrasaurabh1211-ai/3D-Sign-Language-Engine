"""Export a trained SignConvGRU checkpoint to ONNX and verify numerical parity."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch

from signbridge.models.baseline import SignConvGRU


def export_model(
    ckpt_path: Path,
    out_path: Path,
    in_features: int = 570,
    hidden_dim: int = 256,
    num_classes: int = 250,
    max_len: int = 64,
    opset_version: int = 17,
) -> Path:
    """Export SignConvGRU to ONNX and check PyTorch vs ONNX Runtime outputs."""
    device = torch.device("cpu")
    model = SignConvGRU(
        in_features=in_features,
        hidden_dim=hidden_dim,
        num_classes=num_classes,
    ).to(device)
    state_dict = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()

    dummy_x = torch.randn(1, max_len, in_features, dtype=torch.float32)
    dummy_mask = torch.ones(1, max_len, dtype=torch.float32)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        (dummy_x, dummy_mask),
        str(out_path),
        input_names=["features", "mask"],
        output_names=["logits"],
        dynamic_axes={
            "features": {0: "batch_size", 1: "seq_len"},
            "mask": {0: "batch_size", 1: "seq_len"},
            "logits": {0: "batch_size"},
        },
        opset_version=opset_version,
        do_constant_folding=True,
    )

    onnx_model = onnx.load(str(out_path))
    onnx.checker.check_model(onnx_model)

    with torch.no_grad():
        pt_out = model(dummy_x, dummy_mask).numpy()

    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    ort_out = np.asarray(
        sess.run(
            ["logits"],
            {"features": dummy_x.numpy(), "mask": dummy_mask.numpy()},
        )[0],
        dtype=np.float32,
    )

    max_diff = float(np.max(np.abs(pt_out - ort_out)))
    np.testing.assert_allclose(pt_out, ort_out, rtol=1e-3, atol=1e-4)

    size_mb = out_path.stat().st_size / (1024**2)
    print(f"Exported: {out_path} ({size_mb:.2f} MB)")
    print(f"Parity check passed | max_abs_diff={max_diff:.6e}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Export SignConvGRU checkpoint to ONNX.")
    parser.add_argument(
        "--ckpt",
        type=Path,
        default=Path("artifacts/models/convgru_fold0_best.pt"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("artifacts/models/convgru_fold0.onnx"),
    )
    parser.add_argument("--max-len", type=int, default=64)
    parser.add_argument("--opset", type=int, default=17)
    args = parser.parse_args()

    export_model(
        ckpt_path=args.ckpt,
        out_path=args.out,
        max_len=args.max_len,
        opset_version=args.opset,
    )


if __name__ == "__main__":
    main()