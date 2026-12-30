# MVI Task 3 GUI: version roadmap

The app is built in small versions. Each one adds a single feature and ends with something you can run and see working.

Each version is one GitHub issue and one pull request (PR). Nothing merges until a teammate reviews it, and Aries (A) merges it into `main`. The PR note (what it does, how to use it, known issues, a screenshot) also goes to Taisei (D) for section 5.2.

| Member | Role |
|---|---|
| A · Aries | Integration lead |
| B · Jamal | Metrics, visuals and design |
| C · Ahmed | Language and culture |
| D · Taisei | Audio, credits and quality |

**Languages:** English and Arabic. Arabic is written right to left, so in Arabic the whole layout mirrors. Aries builds the layout so it can flip from the start (v0.3), but the app stays English-only until Ahmed's stage adds the Arabic text and the language switch.

> Image upload comes before the metrics. Dice and HD95 compare a prediction against a ground-truth mask, so an image and a mask must be loaded and a prediction made before there's anything to score.

---

## Model contract (agreed before v0.6)

Members use different frameworks: some PyTorch, some TensorFlow, and OpenCV for Task 1. The GUI never imports PyTorch or TensorFlow itself. Only each model's own wrapper does, so the GUI treats every model the same.

| Task | Call | Returns |
|---|---|---|
| Task 1 (image processing) | `predict(image, seeds)`, where `seeds` is a list of one or more `(x, y)` pixels the user clicked | H×W mask of 0/1, same size as input |
| Task 2 (deep learning) | `predict(image)` | H×W mask of 0/1, same size as input |

- Every wrapper is a class with `name`, `load(path)` and `predict(...)`.
- In: `image` is a NumPy array, H×W×3, `uint8`, RGB. Out: a NumPy `uint8` array of 0/1. No PyTorch tensors or TensorFlow tensors go in or out. Each wrapper does its own conversion (for example HWC to NCHW for PyTorch), resizing and preprocessing, exactly as in training.
- Import `torch` or `tensorflow` inside `load()`, not at the top of the file. The app then starts fast, and a member without one framework installed can still run everything else.
- PyTorch wrappers: rebuild the network from the model class, load the `state_dict` with `map_location="cpu"`, call `model.eval()`, and predict inside `torch.no_grad()`.
- TensorFlow wrappers: rebuild the network from its config, load the weights, call the model with `training=False`.
- Each model has one line in `models.json`: name, owner, task (1 or 2), framework (`opencv`, `pytorch` or `tensorflow`), wrapper file, weights file.
- A deep-learning model needs its trained weights file. A settings JSON such as `final_config.json` only says how to rebuild the network (see v0.10).
- `requirements.txt` pins both frameworks: the TensorFlow/Keras 3 versions used to save the TensorFlow weights, and the CPU build of PyTorch used by the PyTorch members. Everyone installs from this one file.

---

## Stage 1: the shell (Aries, one after another)

| Version | Adds | Done when | Issue | PR merged |
|---|---|---|---|---|
| v0.1 | Empty window | A CustomTkinter window opens with grey placeholder areas: top bar, left panel, centre, status bar | [ ] | [ ] |
| v0.2 | Left panel widgets, no logic | Model dropdown, Load model, Open image, Open mask and Run buttons are all visible; clicking does nothing yet | [ ] | [ ] |
| v0.3 | Mirrorable layout (English only) | Every panel and widget is placed through one layout setting (`direction = "ltr"` or `"rtl"`). A temporary developer switch flips it: the side panel moves to the right, the image panels reverse order, and text aligns right. The default and all text stay English, left to right | [ ] | [ ] |
| v0.4 | Open image | Choosing a PNG shows it in the "Original" panel and its file name under the button | [ ] | [ ] |
| v0.5 | Open mask | The mask shows in the "Ground truth" panel; a warning appears if its size doesn't match the image | [ ] | [ ] |
| v0.6 | Load model | The dropdown reads `models.json`; Load model loads the dummy Otsu model and the status says "loaded" | [ ] | [ ] |
| v0.7 | Run (Task 2) | Run shows the dummy prediction in the "Prediction" panel, the progress bar moves, and the window doesn't freeze | [ ] | [ ] |
| v0.8 | Click to pick points | Each click on the "Original" image adds a numbered marker, so several points can be picked. Each click is converted from screen position back to the original image's pixel coordinates (the panel shows a resized image). The status bar shows how many points are picked, and a Clear points button removes them all | [ ] | [ ] |
| v0.9 | Task 1 click segmentation | With a Task 1 model selected, Run passes all the clicked points to `predict(image, seeds)`. A dummy Task 1 model (region growing with `cv2.floodFill` from each point, joined into one mask) shows its result in the "Prediction" panel. Clicking Run with no points picked asks the user to click the image first | [ ] | [ ] |
| v0.10 | First real TensorFlow model | The PSO_2 model is wrapped as `SegModel`: the network is rebuilt from `final_config.json` with the training code's model-building function, its trained weights (`final.weights.h5`, saved with Keras 3) are loaded in, the input is resized to 256×256 inside `predict()`, and it's registered in `models.json` and runs from the dropdown | [ ] | [ ] |
| v0.11 | First real PyTorch model | One PyTorch member's Task 2 model is wrapped to the same contract, registered in `models.json`, and runs from the dropdown. Switching between the PyTorch and TensorFlow models several times works without errors and without freezing the window | [ ] | [ ] |

After v0.11 the app works end to end for both tasks. From here, stages 2, 3 and 4 run at the same time.

---

## Stage 2: results (Jamal)

| Version | Adds | Done when | Issue | PR merged |
|---|---|---|---|---|
| v0.12 | Boundary overlay | Ground-truth outline (blue, solid) and prediction outline (orange, dashed) are drawn over the original image | [ ] | [ ] |
| v0.13 | Dice + IoU | Both numbers appear in the metrics table after Run | [ ] | [ ] |
| v0.14 | Accuracy + HD95 | All four numbers show; HD95 is labelled in px; N/A shows when a mask is empty or missing | [ ] | [ ] |
| v0.15 | Opacity slider + contour switches | The slider fades the overlay; each outline can be hidden separately | [ ] | [ ] |
| v0.16 | Metric tooltips | Hovering the (i) icon shows a plain explanation, e.g. "Dice 0.85 ≈ 85% overlap" | [ ] | [ ] |
| v0.17 | Zoom | +/− buttons zoom the image panels, and Task 1 clicks still land on the right pixels when zoomed | [ ] | [ ] |

---

## Stage 3: Arabic and inclusivity (Ahmed)

| Version | Adds | Done when | Issue | PR merged |
|---|---|---|---|---|
| v0.18 | Arabic text test | A test label shows Arabic correctly: letters joined, words in the right order, using a font that has Arabic characters. If Tkinter shows the letters disconnected or reversed, fix it with `arabic-reshaper` + `python-bidi` and add both to `requirements.txt` | [x] #1 | [ ] #5 |
| v0.19 | Language switch for buttons | The EN/AR switch changes every button and label. Choosing Arabic also turns on the mirrored layout from v0.3, and choosing English turns it off. The developer switch from v0.3 is removed | [x] #2 | [ ] #6 |
| v0.20 | Translate everything else | Status messages, errors and tooltips also switch language. Numbers, file names and units (px) stay left to right inside Arabic text | [x] #3 | [ ] #7 |
| v0.21 | Text size | A−/A+ changes font size and the layout still fits at the largest size, in both English and Arabic | [x] #4 | [ ] #8 |

---

## Stage 4: sound, errors and credits (Taisei)

| Version | Adds | Done when | Issue | PR merged |
|---|---|---|---|---|
| v0.22 | Sounds + mute | Sounds play for model loaded, prediction finished, error, and the prompt to add input; the mute switch works | [ ] | [ ] |
| v0.23 | Error handling | Opening a .txt file, clicking Run before loading a model, clicking Run on a Task 1 model with no points picked, a missing model file, or a weights file that doesn't match its network each shows a clear message instead of crashing | [ ] | [ ] |
| v0.24 | Credits window | The Credits button opens a popup filled from `credits.json`, and the popup mirrors in Arabic too | [ ] | [ ] |

---

## Stage 5: finish (everyone)

| Version | Adds | Done when | Issue | PR merged |
|---|---|---|---|---|
| v0.25 | Real models | All 8 models (each member's Task 1 and Task 2, PyTorch and TensorFlow) are in the dropdown and run on a fresh install from `requirements.txt` | [ ] | [ ] |
| v1.0 | Test and fix | Taisei's test table passes in both English and Arabic, the outsider usability test is done, and the bugs are fixed | [ ] | [ ] |

---

## Reminders for every version

- Keep `main` runnable: merge only reviewed PRs.
- Place every new widget through the layout setting from v0.3, so it flips in Arabic.
- Every label uses `t("key")` once v0.19 is in, so new text gets translated.
- Log what you did as you go, for the credits window and Chapter 5.
