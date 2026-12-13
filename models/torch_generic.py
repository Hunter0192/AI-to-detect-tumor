"""Generic PyTorch wrapper for members who train in PyTorch.

models.json examples:
  TorchScript (preferred, no class needed):
    {"framework": "pytorch", "module": "models.torch_generic", "class": "TorchSegModel",
     "path": "weights/B_task2.pt", "options": {"size": 256, "channels": 3}}
  state_dict + builder function "module:function" that returns an nn.Module:
    "options": {"builder": "models.member_b_task2:build", "size": 256, "channels": 3}

The network must output logits or probabilities of shape (1, 1, H, W) or (1, H, W).
torch is imported inside load(), never at module import."""
import importlib

import cv2
import numpy as np

from models.base import SegModel


class TorchSegModel(SegModel):
    framework = "pytorch"
    name = "PyTorch model"

    def __init__(self, size: int = 256, channels: int = 3, builder: str = None,
                 mean=None, std=None, threshold: float = 0.5, logits: bool = True):
        self.size, self.channels, self.builder = size, channels, builder
        self.mean = np.array(mean if mean is not None else [0.0] * channels, np.float32)
        self.std = np.array(std if std is not None else [1.0] * channels, np.float32)
        self.threshold, self.logits = threshold, logits

    def load(self, path):
        import torch
        self._torch = torch
        self._dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = "GPU" if self._dev.type == "cuda" else "CPU"
        if self.builder:
            mod, fn = self.builder.split(":")
            net = getattr(importlib.import_module(mod), fn)()
            state = torch.load(path, map_location=self._dev, weights_only=True)
            net.load_state_dict(state.get("state_dict", state) if isinstance(state, dict) else state)
        else:
            net = torch.jit.load(path, map_location=self._dev)
        self.net = net.to(self._dev).eval()

    def warmup(self):
        self.predict(np.zeros((self.size, self.size, 3), np.uint8))

    def predict(self, image, clicks=None):
        torch = self._torch
        h, w = image.shape[:2]
        img = self.to_gray(image)[..., None] if self.channels == 1 else image
        x = cv2.resize(img, (self.size, self.size), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        x = x.reshape(self.size, self.size, self.channels)
        x = (x - self.mean) / self.std
        t = torch.from_numpy(x.transpose(2, 0, 1)[None]).to(self._dev)
        with torch.no_grad():
            out = self.net(t)
            out = torch.sigmoid(out) if self.logits else out
        prob = out.squeeze().float().cpu().numpy()
        prob = cv2.resize(prob, (w, h), interpolation=cv2.INTER_LINEAR)
        return (prob > self.threshold).astype(np.uint8)
