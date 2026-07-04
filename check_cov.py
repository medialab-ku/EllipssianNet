import torch
import cv2
import numpy as np
import torchvision.transforms as transforms
from argparse import ArgumentParser
import sys
import os
from tqdm import tqdm

from model.manager import EllipssianNetManager


if __name__ == '__main__':
    parser = ArgumentParser(description="Check cov output range of classic model")
    parser.add_argument('--img_dir', type=str, required=True, help="Directory of voronoi images")
    parser.add_argument('--weight_path', type=str, default="./model/EllipssianNet.pth")
    parser.add_argument('--num_samples', type=int, default=10)
    args = parser.parse_args(sys.argv[1:])

    manager = EllipssianNetManager()
    manager.load_model(weight_path=args.weight_path)

    img_files = sorted([f for f in os.listdir(args.img_dir) if f.endswith('.png')])[:args.num_samples]

    all_cov = []
    for fname in tqdm(img_files, desc="Inferencing"):
        img = cv2.imread(os.path.join(args.img_dir, fname))
        img = cv2.resize(img, dsize=(640, 480))
        _, _, cov_result = manager.inference(img)
        cov_np = cov_result.detach().cpu().numpy()
        all_cov.append(cov_np)

    all_cov = np.stack(all_cov)  # (N, 3, H, W)
    print(f"\nModel output cov shape: {all_cov.shape}")
    print(f"Overall range: {all_cov.min():.4f} ~ {all_cov.max():.4f}")
    print(f"ch0 (a_log): {all_cov[:,0].min():.4f} ~ {all_cov[:,0].max():.4f}")
    print(f"ch1 (b_norm): {all_cov[:,1].min():.4f} ~ {all_cov[:,1].max():.4f}")
    print(f"ch2 (c_log): {all_cov[:,2].min():.4f} ~ {all_cov[:,2].max():.4f}")
