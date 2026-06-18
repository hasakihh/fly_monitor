

from __future__ import annotations

from pathlib import Path

from ultralytics.utils import IS_COLAB, LOGGER, YAML


def onnx2rknn(
    f_onnx: str,
    name: str = "rk3588",
    metadata: dict | None = None,
    prefix: str = "",
) -> Path:
    from ultralytics.utils.checks import check_requirements

    LOGGER.info(f"\n{prefix} starting export with rknn-toolkit2...")
    check_requirements("rknn-toolkit2")
    check_requirements("onnx<1.19.0")

    if IS_COLAB:

        import builtins

        builtins.exit = lambda: None

    from rknn.api import RKNN

    export_path = Path(f"{Path(f_onnx).stem}_rknn_model")
    export_path.mkdir(exist_ok=True)

    rknn = RKNN(verbose=False)
    rknn.config(mean_values=[[0, 0, 0]], std_values=[[255, 255, 255]], target_platform=name)
    rknn.load_onnx(model=f_onnx)
    rknn.build(do_quantization=False)
    rknn.export_rknn(str(export_path / f"{Path(f_onnx).stem}-{name}.rknn"))
    if metadata:
        YAML.save(export_path / "metadata.yaml", metadata)
    return export_path
