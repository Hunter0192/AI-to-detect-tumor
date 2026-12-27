"""Slot D, Task 2: combined + GlobalContext U-Net (Figshare brain MRI), PyTorch.

The network code is models/member_d_task2_net.py, an unchanged copy of the training script
(model_def.py), so the GUI rebuilds exactly the trained network. The weights file is the
training checkpoint (best.pt): its "config" says how to rebuild the network and
"model_state" holds the trained weights.

Preprocessing is the same as the member's hand-off infer.py: grayscale, INTER_AREA resize to
256x256, per-image foreground percentile normalisation, a second CLAHE channel, flip
test-time augmentation, threshold 0.5, probability resized back to the original size.
torch is imported inside load(), never at module import."""
import cv2
import numpy as np

from models.base import SegModel


class GlobalContextUNetModel(SegModel):
    name = "combined + GlobalContext U-Net"
    framework = "pytorch"

    def __init__(self, use_tta: bool = True):
        self.use_tta = use_tta
        self.size, self.clahe, self.threshold = 256, True, 0.5
        self.net = None

    def load(self, path):
        import torch
        from models import member_d_task2_net as net_code
        self._torch, self._net_code = torch, net_code
        # weights_only=True: tensors and plain values only; the checkpoint also stores the torch version
        with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
            ck = torch.load(path, map_location="cpu", weights_only=True)
        cfg = ck["config"]
        self.size = int(cfg["image_size"])
        self.clahe = bool(cfg["clahe"])
        self.threshold = float(cfg.get("threshold", 0.5))
        net = net_code.build_from_config(cfg)
        net.load_state_dict(ck["model_state"])
        self._dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = "GPU" if self._dev.type == "cuda" else "CPU"
        self.net = net.to(self._dev).eval()

    def warmup(self):
        self.predict(np.zeros((self.size, self.size, 3), np.uint8))

    def _to_tensor(self, gray):
        small = cv2.resize(gray, (self.size, self.size), interpolation=cv2.INTER_AREA)
        channels = [self._net_code.normalize_mri(small)]
        if self.clahe:
            enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(small)
            channels.append(self._net_code.normalize_mri(enhanced))
        x = np.ascontiguousarray(np.stack(channels, axis=-1).transpose(2, 0, 1))
        return self._torch.from_numpy(x)[None].to(self._dev)

    def predict(self, image, clicks=None):
        torch = self._torch
        gray = self.to_gray(image)
        h, w = gray.shape
        x = self._to_tensor(gray)
        with torch.no_grad():
            p = torch.sigmoid(self.net(x).float())
            if self.use_tta:
                p = 0.5 * (p + torch.sigmoid(self.net(torch.flip(x, dims=(-1,))).float()).flip(-1))
        prob = cv2.resize(p[0, 0].cpu().numpy(), (w, h), interpolation=cv2.INTER_LINEAR)
        return (prob >= self.threshold).astype(np.uint8)
