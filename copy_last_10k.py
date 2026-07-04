import os
import shutil
from argparse import ArgumentParser
import sys
from tqdm import tqdm


if __name__ == '__main__':
    parser = ArgumentParser(description="Copy last 10K files from a directory")
    parser.add_argument('--src', type=str, required=True, help="Source directory")
    parser.add_argument('--dst', type=str, required=True, help="Destination directory")
    parser.add_argument('--num', type=int, default=10000, help="Number of files to copy from the end")
    args = parser.parse_args(sys.argv[1:])

    files = sorted(os.listdir(args.src))
    last_n = files[-args.num:]

    os.makedirs(args.dst, exist_ok=True)

    print(f"Copying last {len(last_n)} files from {args.src} to {args.dst}")
    print(f"Range: {last_n[0]} ~ {last_n[-1]}")

    for fname in tqdm(last_n, desc="Copying"):
        shutil.copy2(os.path.join(args.src, fname), os.path.join(args.dst, fname))

    print("Done.")
