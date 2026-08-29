import os
import cv2
import torch
import numpy as np
from tqdm import tqdm

# RetinaFace imports
from face_detect_lib.models.retinaface import RetinaFace
from face_detect_lib.models.config import cfg_mnet
from face_detect_lib.utils.nms import py_cpu_nms
from face_detect_lib.utils.box_utils import decode, decode_landm
from face_detect_lib.layers.functions.prior_box import PriorBox

# ---- Paths ----
frames_root = r"D:\Deepfake\data preprocessing\processed\FaceForensics++_C23\frames"
aligned_root = r"D:\Deepfake\data preprocessing\processed\FaceForensics++_C23\aligned"

os.makedirs(aligned_root, exist_ok=True)

# ---- Load RetinaFace ----
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
net = RetinaFace(cfg=cfg_mnet, phase='test')
net = net.to(device)
net.eval()

print(f"Using device: {device}")

def detect_and_align(image_path, save_path):
    img_raw = cv2.imread(image_path)
    if img_raw is None:
        return False

    img = np.float32(img_raw)
    im_height, im_width, _ = img.shape
    scale = torch.Tensor([im_width, im_height, im_width, im_height])

    img -= (104, 117, 123)  # BGR mean subtraction
    img = img.transpose(2, 0, 1)
    img = torch.from_numpy(img).unsqueeze(0).to(device)

    with torch.no_grad():
        loc, conf, landms = net(img)

    priorbox = PriorBox(cfg_mnet, image_size=(im_height, im_width))
    priors = priorbox.forward().to(device)
    boxes = decode(loc.squeeze(0), priors, [0.1, 0.2])
    boxes = boxes * scale
    scores = conf.squeeze(0)[:, 1]

    # NMS
    inds = scores > 0.7
    boxes = boxes[inds]
    scores = scores[inds]
    if scores.numel() == 0:
        return False

    dets = torch.cat((boxes, scores.unsqueeze(1)), 1).cpu().numpy()
    keep = py_cpu_nms(dets, 0.4)
    dets = dets[keep, :]

    # Take the top-1 face (largest area)
    best_face = None
    max_area = 0
    for b in dets:
        x1, y1, x2, y2, score = b
        area = (x2 - x1) * (y2 - y1)
        if area > max_area:
            max_area = area
            best_face = (int(x1), int(y1), int(x2), int(y2))

    if best_face is None:
        return False

    x1, y1, x2, y2 = best_face
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(im_width, x2), min(im_height, y2)

    face_crop = img_raw[y1:y2, x1:x2]
    if face_crop.size == 0:
        return False

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    cv2.imwrite(save_path, face_crop, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    return True


def process_all():
    for cls in os.listdir(frames_root):
        cls_dir = os.path.join(frames_root, cls)
        if not os.path.isdir(cls_dir):
            continue
        for vid in tqdm(os.listdir(cls_dir), desc=f"Processing class {cls}"):
            vid_dir = os.path.join(cls_dir, vid)
            if not os.path.isdir(vid_dir):
                continue
            for frame_file in os.listdir(vid_dir):
                if not frame_file.endswith(".jpg"):
                    continue
                frame_path = os.path.join(vid_dir, frame_file)
                save_dir = os.path.join(aligned_root, cls, vid)
                save_path = os.path.join(save_dir, frame_file.replace("frame", "face"))
                detect_and_align(frame_path, save_path)


if __name__ == "__main__":
    process_all()
    print("Face alignment completed.")
