# Computer Vision Final Project: Motorcyclist & Helmet Detection in Low Light (Multinex + YOLO)

[Bahasa Indonesia](README.md) | **English**

This repository contains a pipeline for **detecting objects in dark photos and videos**. Dark images are first brightened with **Multinex** (an ultra-lightweight *low-light image enhancement* model, CVPR 2026) and then passed to **YOLO (Ultralytics)** for detection.

The pipeline works with two kinds of detection models:

| Model | File | Classes | Notes |
|---|---|---|---|
| Default Ultralytics YOLO | `yolo11n.pt` | 80 COCO classes (`person`, `bicycle`, `car`, ...) | General-purpose Ultralytics model |
| My model | `tio.pt` | `Helm`, `Non-Helm`, `Pemotor` | YOLO26s that I trained myself to detect motorcyclists and helmet use (`Helm` = helmet, `Non-Helm` = no helmet, `Pemotor` = motorcyclist) |

```
image/video ──► brightness check ──► (dark?) Multinex ──► YOLO ──► results + ringkasan.csv
```

## References

- **Multinex repository (GitHub):** https://github.com/albrateanu/Multinex
- **Paper (CVPR 2026):** [Multinex: Lightweight Low-light Image Enhancement via Multi-prior Retinex](https://openaccess.thecvf.com/content/CVPR2026/papers/Brateanu_Multinex_Lightweight_Low-light_Image_Enhancement_via_Multi-prior_Retinex_CVPR_2026_paper.pdf)
- **Ultralytics YOLO:** https://github.com/ultralytics/ultralytics

Multinex decomposes an image into several illumination and color representations (taken from multiple color spaces at once) and fuses them in a *Retinex residual* formulation to correct exposure. The model is tiny: about **45K parameters** (Multinex) and **0.7K parameters** (Multinex-Nano), which makes it well suited as a pre-processing step before detection.

## Folder Structure

```
UAS_Viskom/
├── multinex_yolo.py        # main Multinex + YOLO pipeline script
├── tio.pt                  # my YOLO model (Helm / Non-Helm / Pemotor)
├── yolo11n.pt              # default Ultralytics YOLO model (COCO)
├── 6.jpg                   # test photo, normal exposure (brightest)
├── 6hitam.jpg              # test photo, dark exposure
├── 6hitamkuadrat.jpg       # test photo, darkest exposure
├── hasil/                  # comparison outputs + ringkasan.csv
└── Multinex/               # unmodified copy of the original Multinex repo + pretrained weights
```

## Usage

### 1. Setup (with venv)

Requires **Python 3.9 or newer**.

**Linux / macOS**

```bash
cd UAS_Viskom
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

**Windows (PowerShell)**

```powershell
cd UAS_Viskom
python -m venv venv
venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

> For an NVIDIA GPU, first install the CUDA build of PyTorch following https://pytorch.org/get-started/locally/, then run `pip install -r requirements.txt`.

The `Multinex/` folder and its checkpoints in `Multinex/pretrained_weights/` are already included in this repository, so there is no need to clone it again. The script imports the Multinex architecture directly from that folder, so `basicsr` does not need to be installed.

### 2. Running with the default YOLO model (Ultralytics)

```bash
# single image, save a side-by-side comparison without vs. with Multinex
python multinex_yolo.py --source 6hitamkuadrat.jpg --weights yolo11n.pt --compare

# only specific classes (COCO class names or ids)
python multinex_yolo.py --source 6hitamkuadrat.jpg --weights yolo11n.pt --classes person motorcycle --compare
```

If `yolo11n.pt` is missing, Ultralytics downloads it automatically.

### 3. Running with my model (`tio.pt`)

```bash
# single image
python multinex_yolo.py --source 6hitamkuadrat.jpg --weights tio.pt --compare

# a whole folder of images
python multinex_yolo.py --source . --weights tio.pt --compare --out hasil

# only the Non-Helm and Pemotor classes
python multinex_yolo.py --source 6hitam.jpg --weights tio.pt --classes Non-Helm Pemotor --compare

# video or webcam
python multinex_yolo.py --source video.mp4 --weights tio.pt
python multinex_yolo.py --source 0 --weights tio.pt --show
```

### 4. Arguments

| Argument | Default | Description |
|---|---|---|
| `--source` | (required) | Image, image folder, video, stream URL, or webcam index (`0`) |
| `--weights` | `yolo11n.pt` | YOLO weights (`.pt`), e.g. `tio.pt` |
| `--classes` | all | Class filter, by name or id (e.g. `--classes Helm Non-Helm`) |
| `--conf` | `0.25` | Detection confidence threshold |
| `--iou` | `0.7` | IoU threshold for NMS |
| `--imgsz` | `640` | YOLO input size |
| `--device` | `auto` | `auto`, `cpu`, `cuda:0`, or `mps` |
| `--multinex-repo` | `Multinex` | Path to the Multinex repo folder |
| `--variant` | `full` | `full` (Multinex, 45K) or `nano` (Multinex-Nano, 0.7K) |
| `--ckpt` | `LOL-v2-real` | `LOL-v2-real`, `LOL-v2-synthetic`, `LOL-v1`, `dagger_NoRef`, or a path to a `.pth` |
| `--enhance` | `auto` | `auto` (only when dark), `always`, or `off` |
| `--dark-thresh` | `0.25` | Mean brightness threshold (0–1). Images below this value count as dark |
| `--compare` | off | Save results without and with Multinex side by side |
| `--save-enhanced` | off | Also save the enhanced image (image mode) |
| `--out` | `hasil` | Output folder |
| `--show` | off | Show a preview window (press `q` to quit) |

Outputs are `<name>_compare.jpg` images (or `<name>_det.jpg` without `--compare`), an `.mp4` file for video input, and `ringkasan.csv` ("summary") with brightness, enhancement status, detection count, and mean confidence per image or frame.

## Results

All results below use the default Multinex settings (`--variant full --ckpt LOL-v2-real`, `--enhance auto`, `--dark-thresh 0.25`) with `--compare`. In every image, **left = without Multinex** and **right = with Multinex**. (The on-image labels are in Indonesian: "Tanpa Multinex" = without Multinex, "Dengan Multinex" = with Multinex, "objek" = objects.)

The test photos show the same scene (a motorcyclist without a helmet in front of shophouses at night) at three exposure levels. Mean brightness (HSV V channel, 0–1) is computed with the same formula the script uses:

| Photo | Exposure | Mean brightness | Enhanced (auto) |
|---|---|---|---|
| `6.jpg` | normal (original photo) | 0.179 | yes |
| `6hitam.jpg` | dark | 0.064 | yes |
| `6hitamkuadrat.jpg` | darkest | 0.015 | yes |

> Assumption: the exposure order is inferred from the file names and their brightness ("hitam" = darkened, "hitamkuadrat" = darkened further). All three are below the 0.25 threshold, so Multinex is active on every photo.

### My model (`tio.pt`) at three exposure levels

**1. Normal exposure: `6.jpg`**

![6_compare](hasil/6_compare.jpg)

**2. Dark exposure: `6hitam.jpg`**

![6hitam_compare](hasil/6hitam_compare.jpg)

**3. Darkest exposure: `6hitamkuadrat.jpg`**

![6hitamkuadrat_compare](hasil/6hitamkuadrat_compare.jpg)

| Photo | Without Multinex | With Multinex |
|---|---|---|
| `6.jpg` (normal) | 2 objects: Pemotor, Non-Helm **0.89** | 2 objects: Pemotor, Non-Helm **0.89** |
| `6hitam.jpg` (dark) | 2 objects: Pemotor, Non-Helm **0.84** | 2 objects: Pemotor, Non-Helm **0.88** |
| `6hitamkuadrat.jpg` (darkest) | **1 object**: Non-Helm **0.43** (Pemotor not detected) | **2 objects**: Pemotor, Non-Helm **0.85** |

The Non-Helm confidence values are read from the labels in the images. The Pemotor confidence label is hidden behind the Non-Helm label in the images, so it is not listed. For the darkest photo, `hasil/ringkasan.csv` records:

| file | brightness | enhanced | det_raw | conf_raw | det_enh | conf_enh |
|---|---|---|---|---|---|---|
| 6hitamkuadrat.jpg | 0.0153 | 1 | 1 | 0.4288 | 2 | 0.8181 |

That is, mean confidence rises from **0.43 to 0.82**, and the number of detections rises from **1 to 2**.

### Default YOLO model on the darkest exposure ("default")

File: `hasil/6hitamkuadrat_compare defailt.jpg`

![6hitamkuadrat_compare_default](hasil/6hitamkuadrat_compare%20defailt.jpg)

| Photo | Without Multinex | With Multinex |
|---|---|---|
| `6hitamkuadrat.jpg` (darkest) | 1 object: person **0.84** | 2 objects: person **0.82**, bicycle **0.30** |

> Assumption: the "default" result was produced with `yolo11n.pt` (the script's default model and the one in this folder).

### Analysis

1. **Multinex helps most when the image is very dark.** At normal exposure, `tio.pt` gives exactly the same result with and without Multinex (Non-Helm 0.89). At dark exposure, Non-Helm confidence rises slightly (0.84 to 0.88). At the darkest exposure, without Multinex my model only finds Non-Helm with low confidence (0.43) and misses Pemotor. After Multinex, both objects are detected again and Non-Helm confidence rises to 0.85, almost the same as on the normal photo.
2. **My model is better suited to the helmet use case.** The default model only recognizes `person` and has no helmet class, so it cannot tell whether a rider is wearing a helmet. It also mislabels the motorcycle as `bicycle` (0.30) on the enhanced image. `tio.pt` directly outputs `Pemotor` and `Non-Helm`.
3. **The default model already detects people well in the dark image** (person 0.84 without Multinex). So for the default model on this photo, Multinex's main effect is that the vehicle appears as an object, not a better person detection.
4. **Limitations:** the enhanced version of the darkest photo shows noise and color banding, because very little information remains in the original. The test also uses only one scene, so the results cannot be generalized yet.

## License

- **Multinex** (the `Multinex/` folder and its pretrained weights) is licensed under **PolyForm Noncommercial 1.0.0**: it may only be used for non-commercial research and education. Commercial use requires written permission from the Multinex authors. See `Multinex/LICENSE` and `Multinex/COMMERCIAL_USE.md`.
- **Ultralytics YOLO** is licensed under **AGPL-3.0**. Models trained with Ultralytics (including `tio.pt`) and code that uses them are bound by AGPL-3.0 terms unless covered by an Ultralytics Enterprise license.
- This repository was made for a Computer Vision course final exam project (non-commercial).

## Citing Multinex

```bibtex
@inproceedings{multinex2026,
  title     = {Multinex: Lightweight Low-light Image Enhancement via Multi-prior Retinex},
  author    = {Alexandru Brateanu and Tingting Mu and Codruta O. Ancuti and Cosmin Ancuti},
  booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  year      = {2026}
}
```
