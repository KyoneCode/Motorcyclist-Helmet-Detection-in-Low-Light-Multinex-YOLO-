#!/usr/bin/env python3
"""
multinex_yolo.py
Pipeline: frame -> (opsional) Multinex low-light enhancement -> YOLO (Ultralytics) detection.

- Jalan di CPU maupun GPU (otomatis, atau pilih dengan --device).
- Bobot YOLO bebas diganti lewat --weights (model.pt milikmu sendiri juga bisa).
- Kelas tidak di-hardcode: default semua kelas model, filter opsional dengan --classes.
- Mode enhancement: always / auto (hanya saat frame gelap) / off.
- --compare: jalankan deteksi tanpa & dengan Multinex, simpan berdampingan + ringkasan CSV.

Multinex: https://github.com/albrateanu/Multinex (lisensi PolyForm Noncommercial,
hanya untuk riset/pendidikan). Skrip ini mengimpor arsitektur langsung dari repo yang
sudah di-clone, jadi tidak perlu install basicsr.
"""

import argparse
import contextlib
import csv
import io
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
VID_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".wmv", ".mpg", ".mpeg"}

# Konfigurasi network_g, disalin dari Options/*.yaml di repo Multinex.
_ILLUM = {"mean": False, "rec709": True, "vmax": True, "lightness": True, "ycgco": False, "l2norm": True}
_CHROMA = {"yuv_uv": False, "ycbcr_cbcr": True, "opponent": False, "chroma_rg": True, "hsv_s": True}
CFG_FULL = dict(
    in_ch=3, out_ch=3, base_channels=40, width_mult=2.0, use_depthwise=True, act="ReLU",
    per_illum_proj=False, per_chroma_proj=False, use_illum_attn=True, use_chroma_attn=True,
    illum_mid=3, chroma_mid=3, reduction_ratio=8, luma_head_act=None, chroma_head_act=None,
    retinex_residual=True, eps=1e-9, illum_flags=_ILLUM, chroma_flags=_CHROMA, target_params=45000,
)
CFG_NANO = dict(
    in_ch=3, out_ch=3, base_channels=3, width_mult=1.0, use_depthwise=True, act="ReLU",
    per_illum_proj=False, per_chroma_proj=False, use_illum_attn=True, use_chroma_attn=True,
    illum_mid=1, chroma_mid=1, reduction_ratio=3, luma_head_act=None, chroma_head_act=None,
    retinex_residual=True, eps=1e-9, illum_flags=_ILLUM,
    chroma_flags={**_CHROMA, "litags": False}, target_params=300,
)


# ----------------------------------------------------------------------------- utils
def pick_device(arg):
    if arg and arg != "auto":
        return arg
    if torch.cuda.is_available():
        return "cuda:0"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def mean_brightness(bgr):
    """Kecerahan rata-rata 0..1 (kanal V di HSV)."""
    return float(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[..., 2].mean()) / 255.0


# -------------------------------------------------------------------------- Multinex
class MultinexEnhancer:
    def __init__(self, repo, variant="full", ckpt="LOL-v2-real", device="cpu"):
        arch_dir = Path(repo) / "basicsr" / "models" / "archs"
        if not arch_dir.is_dir():
            sys.exit(f"[ERROR] Folder arsitektur Multinex tidak ditemukan: {arch_dir}\n"
                     f"        Clone dulu: git clone https://github.com/albrateanu/Multinex")
        sys.path.insert(0, str(arch_dir))
        if variant == "nano":
            from MultinexNano_arch import MultinexNano as Net  # butuh einops
            cfg, prefix = CFG_NANO, "Multinex-Nano"
        else:
            from Multinex_arch import Multinex as Net
            cfg, prefix = CFG_FULL, "Multinex"

        ckpt_path = Path(ckpt)
        if not ckpt_path.is_file():  # nama pendek -> file di pretrained_weights/
            name = f"{prefix}_dagger_NoRef.pth" if ckpt == "dagger_NoRef" else f"{prefix}_{ckpt}.pth"
            ckpt_path = Path(repo) / "pretrained_weights" / name
        if not ckpt_path.is_file():
            sys.exit(f"[ERROR] Checkpoint Multinex tidak ditemukan: {ckpt_path}")

        with contextlib.redirect_stdout(io.StringIO()):  # arsitektur mencetak log saat init
            net = Net(**cfg)
        state = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
        state = state.get("params", state.get("params_ema", state))
        state = {k.replace("module.", "", 1): v for k, v in state.items()}
        net.load_state_dict(state, strict=True)
        self.net = net.to(device).eval()
        self.device = device
        n = sum(p.numel() for p in net.parameters())
        print(f"[Multinex] {variant} | {ckpt_path.name} | {n:,} parameter | device={device}")

    @torch.inference_mode()
    def __call__(self, bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        x = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(self.device)
        y = self.net(x).clamp_(0, 1)[0].permute(1, 2, 0).cpu().numpy()
        return cv2.cvtColor((y * 255.0 + 0.5).astype(np.uint8), cv2.COLOR_RGB2BGR)


# ------------------------------------------------------------------------------ YOLO
def resolve_classes(names, classes_arg):
    """--classes boleh berisi nama atau id, misal: car truck bus  atau  2 5 7."""
    if not classes_arg:
        return None
    lookup = {str(v).lower(): int(k) for k, v in names.items()}
    ids = []
    for c in classes_arg:
        for tok in c.split(","):
            tok = tok.strip()
            if not tok:
                continue
            if tok.isdigit():
                ids.append(int(tok))
            elif tok.lower() in lookup:
                ids.append(lookup[tok.lower()])
            else:
                sys.exit(f"[ERROR] Kelas '{tok}' tidak ada di model. Kelas tersedia: {list(names.values())}")
    return sorted(set(ids))


def detect(model, bgr, args, class_ids):
    r = model.predict(bgr, conf=args.conf, iou=args.iou, imgsz=args.imgsz, classes=class_ids,
                      device=args.device, verbose=False)[0]
    n = len(r.boxes)
    mconf = float(r.boxes.conf.mean()) if n else 0.0
    return r.plot(), n, mconf


def label(img, text):
    cv2.putText(img, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return img


# ------------------------------------------------------------------------- per frame
def process_frame(bgr, model, enhancer, args, class_ids):
    bright = mean_brightness(bgr)
    if args.enhance == "off" or enhancer is None:
        use_enh = False
    elif args.enhance == "always":
        use_enh = True
    else:  # auto
        use_enh = bright < args.dark_thresh

    row = {"brightness": round(bright, 4), "enhanced": int(use_enh)}
    enh = enhancer(bgr) if use_enh else bgr

    if args.compare:
        raw_vis, n_raw, c_raw = detect(model, bgr, args, class_ids)
        enh_vis, n_enh, c_enh = detect(model, enh, args, class_ids) if use_enh else (raw_vis.copy(), n_raw, c_raw)
        label(raw_vis, f"Tanpa Multinex: {n_raw} objek")
        label(enh_vis, f"Dengan Multinex: {n_enh} objek" + ("" if use_enh else " (tidak gelap, skip)"))
        vis = np.hstack([raw_vis, enh_vis])
        row.update(det_raw=n_raw, conf_raw=round(c_raw, 4), det_enh=n_enh, conf_enh=round(c_enh, 4))
    else:
        vis, n, c = detect(model, enh, args, class_ids)
        label(vis, f"{'Multinex ON' if use_enh else 'Multinex OFF'} | {n} objek | V={bright:.2f}")
        row.update(det=n, conf=round(c, 4))
    return vis, enh, row


# ---------------------------------------------------------------------------- main
def parse_args():
    p = argparse.ArgumentParser(description="Multinex (low-light enhancement) + YOLO detection")
    p.add_argument("--source", required=True, help="gambar, folder gambar, video, atau index webcam (0)")
    p.add_argument("--weights", default="yolo11n.pt",
                   help="bobot YOLO Ultralytics (.pt). Ganti dengan model milikmu, misal runs/detect/train/weights/best.pt")
    p.add_argument("--classes", nargs="*", default=None,
                   help="filter kelas (nama atau id), misal: --classes car truck bus. Default: semua kelas model")
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.7)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default="auto", help="auto | cpu | cuda:0 | mps")
    p.add_argument("--multinex-repo", default="Multinex", help="path ke repo Multinex yang sudah di-clone")
    p.add_argument("--variant", choices=["full", "nano"], default="full", help="Multinex (45K) atau Multinex-Nano (0.7K)")
    p.add_argument("--ckpt", default="LOL-v2-real",
                   help="LOL-v2-real | LOL-v2-synthetic | LOL-v1 | dagger_NoRef | path ke .pth")
    p.add_argument("--enhance", choices=["auto", "always", "off"], default="auto",
                   help="auto = hanya saat frame gelap (lihat --dark-thresh)")
    p.add_argument("--dark-thresh", type=float, default=0.25,
                   help="ambang kecerahan rata-rata (0..1); di bawah ini dianggap gelap")
    p.add_argument("--compare", action="store_true", help="simpan hasil tanpa vs dengan Multinex berdampingan")
    p.add_argument("--save-enhanced", action="store_true", help="simpan juga gambar hasil enhancement (mode gambar)")
    p.add_argument("--out", default="hasil", help="folder output")
    p.add_argument("--show", action="store_true", help="tampilkan jendela preview (tekan q untuk berhenti)")
    return p.parse_args()


def main():
    args = parse_args()
    args.device = pick_device(args.device)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    from ultralytics import YOLO
    model = YOLO(args.weights)
    class_ids = resolve_classes(model.names, args.classes)
    print(f"[YOLO] {args.weights} | {len(model.names)} kelas | filter={class_ids or 'semua'} | device={args.device}")

    enhancer = None
    if args.enhance != "off":
        enhancer = MultinexEnhancer(args.multinex_repo, args.variant, args.ckpt, args.device)

    rows = []
    src = args.source
    src_path = Path(src)

    if src.isdigit() or src_path.suffix.lower() in VID_EXTS or src.startswith(("rtsp://", "http://", "https://")):
        cap = cv2.VideoCapture(int(src) if src.isdigit() else src)
        if not cap.isOpened():
            sys.exit(f"[ERROR] Tidak bisa membuka sumber video: {src}")
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        name = "webcam" if src.isdigit() else src_path.stem
        out_path = out_dir / f"{name}_{'compare' if args.compare else 'det'}.mp4"
        writer, idx, t0 = None, 0, time.time()
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            vis, _, row = process_frame(frame, model, enhancer, args, class_ids)
            if writer is None:
                h, w = vis.shape[:2]
                writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
            writer.write(vis)
            rows.append({"frame": idx, **row})
            idx += 1
            if idx % 30 == 0:
                print(f"  frame {idx} | {idx / (time.time() - t0):.1f} fps")
            if args.show:
                cv2.imshow("multinex_yolo", vis)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        cap.release()
        if writer:
            writer.release()
        print(f"[OK] Video disimpan: {out_path}")
    else:
        if src_path.is_dir():
            files = sorted(f for f in src_path.rglob("*") if f.suffix.lower() in IMG_EXTS)
        elif src_path.is_file():
            files = [src_path]
        else:
            sys.exit(f"[ERROR] Source tidak ditemukan: {src}")
        for f in files:
            img = cv2.imread(str(f))
            if img is None:
                print(f"[WARN] gagal membaca {f}")
                continue
            vis, enh, row = process_frame(img, model, enhancer, args, class_ids)
            cv2.imwrite(str(out_dir / f"{f.stem}_{'compare' if args.compare else 'det'}.jpg"), vis)
            if args.save_enhanced and row["enhanced"]:
                cv2.imwrite(str(out_dir / f"{f.stem}_enhanced.png"), enh)
            rows.append({"file": f.name, **row})
            if args.show:
                cv2.imshow("multinex_yolo", vis)
                if cv2.waitKey(0) & 0xFF == ord("q"):
                    break
        print(f"[OK] {len(rows)} gambar disimpan di: {out_dir}")

    if args.show:
        cv2.destroyAllWindows()

    if rows:
        csv_path = out_dir / "ringkasan.csv"
        with open(csv_path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        n_enh = sum(r["enhanced"] for r in rows)
        print(f"[OK] Ringkasan per frame: {csv_path} | {n_enh}/{len(rows)} frame di-enhance")
        if args.compare:
            raw = sum(r["det_raw"] for r in rows)
            enh = sum(r["det_enh"] for r in rows)
            print(f"[BANDING] total deteksi tanpa Multinex = {raw} | dengan Multinex = {enh}")


if __name__ == "__main__":
    main()
