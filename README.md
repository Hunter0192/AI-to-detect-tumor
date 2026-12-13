# MVI Task 3 GUI · v0.11 — First real PyTorch model

**Stage 1 · the shell — Aries (A)** · builds on [v0.10](../v0.10)

## What it adds
- Taisei's Task 2 combined + GlobalContext U-Net (Figshare, PyTorch): `models/member_d_task2.py` rebuilds the network with the training script (`models/member_d_task2_net.py`, unchanged copy of `model_def.py`) from the checkpoint's config, loads `model_state` with `map_location="cpu"` and `weights_only=True`, `eval()`, predicts in `torch.no_grad()`. Same preprocessing as the member's `infer.py` (256×256, MRI + CLAHE channels, flip TTA, threshold 0.5).
- Generic PyTorch wrapper `models/torch_generic.py` (TorchScript or state_dict + builder) for other members.
- `requirements-torch.txt` (torch 2.7.1; CPU build: `--index-url https://download.pytorch.org/whl/cpu`).

## How to use it
- Install torch once, then switch between the PyTorch and TensorFlow models in the dropdown, loading and running each.

## Done when
The PyTorch model runs from the dropdown; switching between the PyTorch and TensorFlow models several times works without errors or freezing.

## Notes
- Checked: on the member's sample image the GUI mask is identical to the member's own infer.py output (Dice 0.884 against the ground truth).

## Known issues / not yet
- The weights file is the training checkpoint `best.pt` (it also holds the optimizer state, so it is ~11 MB).
- Loading takes ~6 s on CPU (torch import + warm-up).

## Files changed since v0.10
- added: `models/member_d_task2.py`
- added: `models/member_d_task2_net.py`
- added: `models/torch_generic.py`
- added: `requirements-torch.txt`
- added: `weights/D_task2_globalcontext.pt`
- changed: `config/models.json`
- changed: `core/registry.py`
- changed: `requirements.txt`
- changed: `tests/test_io_and_models.py`
- changed: `tests/test_registry.py`

## Run
From this folder (uses the shared virtual environment in `task3_gui\.venv`):

```powershell
cd "D:\MVI Project\task3_gui\v0.11"
..\.venv\Scripts\python app.py
```

Tests:

```powershell
..\.venv\Scripts\python -m pytest -q
```

## Screenshot

![screenshot](screenshot.png)
