import contextlib
import pickle
import types
from pathlib import Path

import torch
import torch.nn as nn

from ultralytics.nn.extra_modules import *
from ultralytics.nn.modules import Concat, Conv, Detect, DWConv, SPPF
from ultralytics.utils import DEFAULT_CFG_DICT, DEFAULT_CFG_KEYS, LOGGER, yaml_load
from ultralytics.utils.checks import check_suffix, check_yaml
from ultralytics.utils.downloads import attempt_download_asset
from ultralytics.utils.torch_utils import (
    fuse_conv_and_bn,
    initialize_weights,
    intersect_dicts,
    model_info,
)

DETECT_CLASS = (Detect,)
V10_DETECT_CLASS = ()
SEGMENT_CLASS = ()
POSE_CLASS = ()
OBB_CLASS = ()


class BaseModel(nn.Module):
    def forward(self, x, *args, **kwargs):
        return self.predict(x, *args, **kwargs)

    def predict(self, x, profile=False, visualize=False, augment=False, embed=None):
        if augment:
            return self._predict_augment(x)
        return self._predict_once(x, profile, visualize, embed)

    def _predict_once(self, x, profile=False, visualize=False, embed=None):
        y = []
        embeddings = []
        for m in self.model:
            if m.f != -1:
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
            x = m(x)
            y.append(x if m.i in self.save else None)
            if embed and m.i in embed:
                embeddings.append(nn.functional.adaptive_avg_pool2d(x, (1, 1)).squeeze(-1).squeeze(-1))
                if m.i == max(embed):
                    return torch.unbind(torch.cat(embeddings, 1), dim=0)
        return x

    def _predict_augment(self, x):
        LOGGER.warning("Model does not support augment=True prediction. Reverting to single-scale prediction.")
        return self._predict_once(x)

    def fuse(self, verbose=True):
        if not self.is_fused():
            for m in self.model.modules():
                if isinstance(m, (Conv, DWConv)) and hasattr(m, "bn"):
                    m.conv = fuse_conv_and_bn(m.conv, m.bn)
                    delattr(m, "bn")
                    m.forward = m.forward_fuse
            self.info(verbose=verbose)
        return self

    def is_fused(self, thresh=10):
        bn = tuple(v for k, v in nn.__dict__.items() if "Norm" in k)
        return sum(isinstance(v, bn) for v in self.modules()) < thresh

    def info(self, detailed=False, verbose=True, imgsz=640):
        return model_info(self, detailed=detailed, verbose=verbose, imgsz=imgsz)

    def _apply(self, fn):
        self = super()._apply(fn)
        m = self.model[-1]
        if isinstance(m, DETECT_CLASS):
            m.stride = fn(m.stride)
            m.anchors = fn(m.anchors)
            m.strides = fn(m.strides)
        return self

    def load(self, weights, verbose=True):
        model = weights["model"] if isinstance(weights, dict) else weights
        csd = model.float().state_dict()
        csd = intersect_dicts(csd, self.state_dict())
        self.load_state_dict(csd, strict=False)
        if verbose:
            LOGGER.info(f"Transferred {len(csd)}/{len(self.model.state_dict())} items from pretrained weights")


class DetectionModel(BaseModel):
    def __init__(self, cfg=None, ch=3, nc=None, verbose=True):
        super().__init__()
        if cfg is None:
            self.yaml = {"nc": nc or 0}
            self.model = nn.Sequential()
            self.save = []
            self.names = {}
            self.stride = torch.tensor([32.0])
            self.inplace = True
            return
        raise NotImplementedError("This release loads the bundled .pt model only. YAML model construction is not included.")

    @property
    def end2end(self):
        return getattr(self.model[-1], "end2end", False)

    @end2end.setter
    def end2end(self, value):
        self.set_head_attr(end2end=value)

    def set_head_attr(self, **kwargs):
        head = self.model[-1]
        for key, value in kwargs.items():
            if not hasattr(head, key):
                LOGGER.warning(f"Head has no attribute '{key}'.")
                continue
            setattr(head, key, value)

    def init_criterion(self):
        raise NotImplementedError("Training is not included in this release.")


class ClassificationModel(BaseModel):
    pass


class SegmentationModel(DetectionModel):
    pass


class Ensemble(nn.ModuleList):
    def forward(self, x, augment=False, profile=False, visualize=False):
        y = [module(x, augment, profile, visualize)[0] for module in self]
        y = torch.cat(y, 2)
        return y, None


@contextlib.contextmanager
def temporary_modules(modules=None, attributes=None):
    if modules is None:
        modules = {}
    if attributes is None:
        attributes = {}
    import sys
    from importlib import import_module

    try:
        for old, new in attributes.items():
            old_module, old_attr = old.rsplit(".", 1)
            new_module, new_attr = new.rsplit(".", 1)
            setattr(import_module(old_module), old_attr, getattr(import_module(new_module), new_attr))
        for old, new in modules.items():
            sys.modules[old] = import_module(new)
        yield
    finally:
        for old in modules:
            if old in sys.modules:
                del sys.modules[old]


class SafeClass:
    def __init__(self, *args, **kwargs):
        pass

    def __call__(self, *args, **kwargs):
        pass


class SafeUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        safe_modules = ("torch", "collections", "collections.abc", "builtins", "math", "numpy")
        return super().find_class(module, name) if module in safe_modules else SafeClass


def torch_safe_load(weight, safe_only=False):
    check_suffix(file=weight, suffix=".pt")
    file = attempt_download_asset(weight)
    with temporary_modules(
        modules={
            "ultralytics.yolo.utils": "ultralytics.utils",
            "ultralytics.yolo.v8": "ultralytics.models.yolo",
            "ultralytics.yolo.data": "ultralytics.data",
        },
        attributes={
            "ultralytics.nn.modules.block.Silence": "torch.nn.Identity",
            "ultralytics.nn.tasks.YOLOv10DetectionModel": "ultralytics.nn.tasks.DetectionModel",
        },
    ):
        if safe_only:
            safe_pickle = types.ModuleType("safe_pickle")
            safe_pickle.Unpickler = SafeUnpickler
            safe_pickle.load = lambda file_obj: SafeUnpickler(file_obj).load()
            with open(file, "rb") as f:
                ckpt = torch.load(f, pickle_module=safe_pickle)
        else:
            ckpt = torch.load(file, map_location="cpu")
    if not isinstance(ckpt, dict):
        ckpt = {"model": ckpt.model}
    return ckpt, file


def attempt_load_one_weight(weight, device=None, inplace=True, fuse=False):
    ckpt, weight = torch_safe_load(weight)
    args = {**DEFAULT_CFG_DICT, **(ckpt.get("train_args", {}))}
    model = (ckpt.get("ema") or ckpt["model"]).to(device).float()
    model.args = {k: v for k, v in args.items() if k in DEFAULT_CFG_KEYS}
    model.args["task"] = "detect"
    model.pt_path = weight
    model.task = "detect"
    if not hasattr(model, "stride"):
        model.stride = torch.tensor([32.0])
    model = model.fuse().eval() if fuse and hasattr(model, "fuse") else model.eval()
    for m in model.modules():
        if hasattr(m, "inplace"):
            m.inplace = inplace
        elif isinstance(m, nn.Upsample) and not hasattr(m, "recompute_scale_factor"):
            m.recompute_scale_factor = None
    return model, ckpt


def attempt_load_weights(weights, device=None, inplace=True, fuse=False):
    ensemble = Ensemble()
    for weight in weights if isinstance(weights, list) else [weights]:
        model, _ = attempt_load_one_weight(weight, device=device, inplace=inplace, fuse=fuse)
        ensemble.append(model)
    if len(ensemble) == 1:
        return ensemble[-1]
    for key in "names", "nc", "yaml":
        setattr(ensemble, key, getattr(ensemble[0], key))
    ensemble.stride = ensemble[int(torch.argmax(torch.tensor([m.stride.max() for m in ensemble])))].stride
    return ensemble


def parse_model(d, ch, verbose=True, warehouse_manager=None):
    raise NotImplementedError("YAML model construction is not included in this release.")


def yaml_model_load(path):
    yaml_file = check_yaml(path)
    data = yaml_load(yaml_file)
    data["yaml_file"] = str(path)
    return data


def guess_model_scale(model_path):
    return ""


def guess_model_task(model):
    return "detect"


initialize_weights = initialize_weights
SPPF = SPPF
Concat = Concat
