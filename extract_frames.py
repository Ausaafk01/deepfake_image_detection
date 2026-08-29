import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

filedir = r"D:\Deepfake\FaceForensics++_C23"
outdir = r"D:\Deepfake\data preprocessing\processed\FaceForensics++_C23\frames"


def mkdir(path):
    os.makedirs(path, exist_ok=True)


def extract_video(video_file, video_id):
    """Extract frames from a single video using ffmpeg."""
    videopath = os.path.join(filedir, video_file)
    save_dir = os.path.join(outdir, video_id)
    mkdir(save_dir)

    outpath = os.path.join(save_dir, 'frame%d.png')
    ffmpeg_command = ['ffmpeg', '-i', videopath, outpath, '-loglevel', 'panic']
    subprocess.call(ffmpeg_command)

    msg = f"Frames from {videopath} extracted to {save_dir}"
    print(msg)
    sys.stdout.flush()
    return msg


if __name__ == '__main__':
    files = []
    ids = []

    # loop over manipulation categories (Deepfakes, Face2Face, etc.)
    clses = os.listdir(filedir)
    for cls in clses:
        cls_path = os.path.join(filedir, cls)
        if not os.path.isdir(cls_path):
            continue

        vids = os.listdir(cls_path)
        for vid in vids:
            if not vid.endswith('.mp4'):
                continue

            rel_file = os.path.join(cls, vid)
            rel_id = os.path.join(cls, vid[:-4])  # drop .mp4

            files.append(rel_file)
            ids.append(rel_id)

    print(f"Found {len(ids)} videos.")

    # adjust number of workers depending on CPU cores
    max_workers = os.cpu_count() // 2 if os.cpu_count() > 4 else 2
    print(f"Using {max_workers} parallel workers.")

    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(extract_video, files[i], ids[i]) for i in range(len(ids))]
        for f in as_completed(futures):
            try:
                f.result()
            except Exception as e:
                print(f"Error: {e}")
