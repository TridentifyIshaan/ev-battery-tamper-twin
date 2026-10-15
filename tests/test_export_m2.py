"""ONNX FP32 / INT8 export of Model M2 (skipped when onnx / onnxruntime are absent)."""
import numpy as np
import pytest
import torch

pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")

from battery_loader import MambaSSM, TemporalConvNet  # noqa: E402
from battery_loader.export_m2 import export_onnx, quantize_int8, run_onnx  # noqa: E402
from battery_loader.sequence_models import SelectiveScanFn, selective_scan_reference  # noqa: E402

SEQ = 64


def _windows(n, seed=0):
    return np.random.default_rng(seed).standard_normal((n, SEQ, 4)).astype(np.float32)


def test_reference_scan_matches_kernel():
    torch.manual_seed(0)
    a = torch.rand(2, 32, 8, 4) * 0.95
    b, c, u = torch.randn(2, 32, 8, 4), torch.randn(2, 32, 4), torch.randn(2, 32, 8)
    torch.testing.assert_close(selective_scan_reference(u, a, b, c), SelectiveScanFn.apply(u, a, b, c))


@pytest.mark.parametrize("make", [
    lambda: TemporalConvNet(in_channels=4, num_channels=(8, 16), kernel_size=3, dropout=0.0, head_hidden=16),
    lambda: MambaSSM(in_channels=4, d_model=16, d_state=4, num_layers=2, dropout=0.0, head_hidden=16),
])
def test_onnx_fp32_matches_torch_and_int8_runs(tmp_path, make):
    torch.manual_seed(0)
    model = make().eval()
    x = _windows(6)
    with torch.no_grad():
        ref = model(torch.from_numpy(x))[0].reshape(-1).numpy()
    fp32 = export_onnx(model, tmp_path / "m_fp32.onnx", seq_len=SEQ)
    np.testing.assert_allclose(run_onnx(fp32, x), ref, atol=1e-3, rtol=1e-4)

    int8 = quantize_int8(fp32, tmp_path / "m_int8.onnx", _windows(8, seed=1))
    q = run_onnx(int8, x)
    import onnx
    ops = {n.op_type for n in onnx.load(str(int8)).graph.node}
    assert {"QuantizeLinear", "DequantizeLinear"} <= ops   # (file size only shrinks at real model scale)
    assert np.all(np.isfinite(q))
    assert np.max(np.abs(q - ref)) < 0.25 * (np.ptp(ref) + 1.0)
