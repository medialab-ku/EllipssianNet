"""Transpose existing cov .npy files from (*, W, H) to (*, H, W) in-place."""
import os
import sys
import numpy as np
from tqdm import tqdm
from argparse import ArgumentParser

if __name__ == '__main__':
    parser = ArgumentParser(description="Transpose cov npy files from (*, W, H) to (*, H, W)")
    parser.add_argument('--dir', type=str, required=True, help="Directory containing .npy files")
    args = parser.parse_args(sys.argv[1:])

    npy_files = sorted([f for f in os.listdir(args.dir) if f.endswith('.npy')])
    print(f"Found {len(npy_files)} files in {args.dir}")

    if len(npy_files) == 0:
        print("No .npy files found.")
        sys.exit(0)

    # Preview first file
    sample = np.load(os.path.join(args.dir, npy_files[0]))
    print(f"Before: {npy_files[0]} shape = {sample.shape}")

    for fname in tqdm(npy_files, desc="Transposing"):
        path = os.path.join(args.dir, fname)
        data = np.load(path)
        if data.ndim == 3:
            # (3, W, H) -> (3, H, W)
            data = data.transpose(0, 2, 1)
        elif data.ndim == 4:
            # (2, 2, W, H) -> (2, 2, H, W)
            data = data.transpose(0, 1, 3, 2)
        np.save(path, data)

    # Verify
    sample = np.load(os.path.join(args.dir, npy_files[0]))
    print(f"After:  {npy_files[0]} shape = {sample.shape}")
    print("Done.")
