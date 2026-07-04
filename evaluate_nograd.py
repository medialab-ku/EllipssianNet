import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image
import os
import numpy as np
from argparse import ArgumentParser
import sys
from tqdm import tqdm
from model.EllipssianNetNoGrad import EllipssianNetNoGrad
from model.EllipssianNet import EllipssianNet


class TestImageDataset(Dataset):
    def __init__(self, input_dir, center_dir, cov_dir, gradient_dir, transform=None):
        self.input_dir = input_dir
        self.center_dir = center_dir
        self.cov_dir = cov_dir
        self.gradient_dir = gradient_dir

        self.input_names = sorted(os.listdir(input_dir))
        self.center_names = sorted(os.listdir(center_dir))
        self.cov_names = sorted(os.listdir(cov_dir))
        self.gradient_names = sorted(os.listdir(gradient_dir))
        self.transform = transform

    def __len__(self):
        return len(self.input_names)

    def __getitem__(self, idx):
        input_img_path = os.path.join(self.input_dir, self.input_names[idx])
        center_img_path = os.path.join(self.center_dir, self.center_names[idx])
        cov_np_path = os.path.join(self.cov_dir, self.cov_names[idx])
        gradient_path = os.path.join(self.gradient_dir, self.gradient_names[idx])

        input_image = Image.open(input_img_path).convert('RGB')
        target_center = Image.open(center_img_path).convert('L')
        target_cov = np.load(cov_np_path)
        target_gradient = Image.open(gradient_path).convert('L')

        input_image = self.transform(input_image)
        target_center = self.transform(target_center)
        target_gradient = self.transform(target_gradient)

        target_cov = torch.tensor(target_cov, dtype=torch.float32)
        return input_image, target_center, target_cov, target_gradient


def load_model(model_class, model_path):
    model = model_class()
    model.cuda()
    checkpoint = torch.load(model_path, weights_only=True)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    model.eval()
    return model


def evaluate_nograd(model_path, test_dataset, desc="", batch_size=8):
    model = load_model(EllipssianNetNoGrad, model_path)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    criterion_center = nn.MSELoss()
    criterion_cov = nn.MSELoss()

    total_loss_center = 0.0
    total_loss_cov = 0.0
    total_samples = 0

    with torch.no_grad():
        for inputs, gt_center, gt_cov, _ in tqdm(test_loader, desc=desc, leave=True):
            inputs = inputs.cuda()
            gt_center = gt_center.cuda()
            gt_cov = gt_cov.cuda()

            batch_size_actual = inputs.size(0)

            output_center, output_cov = model(inputs)

            loss_center = criterion_center(output_center, gt_center)
            loss_cov = criterion_cov(output_cov, gt_cov)

            total_loss_center += loss_center.item() * batch_size_actual
            total_loss_cov += loss_cov.item() * batch_size_actual
            total_samples += batch_size_actual

    return total_loss_center / total_samples, total_loss_cov / total_samples


def evaluate_original(model_path, test_dataset, desc="", batch_size=8):
    model = load_model(EllipssianNet, model_path)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    criterion_gradient = nn.MSELoss()
    criterion_center = nn.MSELoss()
    criterion_cov = nn.MSELoss()

    total_loss_gradient = 0.0
    total_loss_center = 0.0
    total_loss_cov = 0.0
    total_samples = 0

    with torch.no_grad():
        for inputs, gt_center, gt_cov, gt_gradient in tqdm(test_loader, desc=desc, leave=True):
            inputs = inputs.cuda()
            gt_center = gt_center.cuda()
            gt_cov = gt_cov.cuda()
            gt_gradient = gt_gradient.cuda()

            batch_size_actual = inputs.size(0)

            output_gradient, output_center, output_cov = model(inputs)

            loss_gradient = criterion_gradient(output_gradient, gt_gradient)
            loss_center = criterion_center(output_center, gt_center)
            loss_cov = criterion_cov(output_cov, gt_cov)

            total_loss_gradient += loss_gradient.item() * batch_size_actual
            total_loss_center += loss_center.item() * batch_size_actual
            total_loss_cov += loss_cov.item() * batch_size_actual
            total_samples += batch_size_actual

    return (total_loss_gradient / total_samples,
            total_loss_center / total_samples,
            total_loss_cov / total_samples)


if __name__ == "__main__":
    parser = ArgumentParser(description="Evaluate EllipssianNetNoGrad vs Original on classic dataset")
    parser.add_argument('--nograd_model', type=str, required=True)
    parser.add_argument('--original_model', type=str, default="model/EllipssianNet.pth")
    parser.add_argument('--classic_dataset', type=str, default="/home/mg/work/dataset/eval_ellipssian")
    parser.add_argument('--log_file', type=str, default="eval_nograd.txt")
    parser.add_argument('--batch_size', type=int, default=8)
    args = parser.parse_args(sys.argv[1:])

    transform = transforms.Compose([transforms.ToTensor()])

    classic_ds = TestImageDataset(
        input_dir=f"{args.classic_dataset}/voronoi",
        center_dir=f"{args.classic_dataset}/center",
        cov_dir=f"{args.classic_dataset}/cov_cholesky_norm",
        gradient_dir=f"{args.classic_dataset}/gradient",
        transform=transform
    )

    print("\n=== Original+Classic ===")
    g_o, c_o, v_o = evaluate_original(args.original_model, classic_ds, desc="Original+Classic", batch_size=args.batch_size)

    print("\n=== NoGrad+Classic ===")
    c_n, v_n = evaluate_nograd(args.nograd_model, classic_ds, desc="NoGrad+Classic", batch_size=args.batch_size)

    print("\n" + "=" * 80)
    print(f"{'Combination':<25} {'Grad Loss':>12} {'Center Loss':>12} {'Cov Loss':>12} {'Total':>12}")
    print("-" * 80)
    print(f"{'Original+Classic':<25} {g_o:>12.6f} {c_o:>12.6f} {v_o:>12.6f} {g_o + c_o + v_o:>12.6f}")
    print(f"{'NoGrad+Classic':<25} {'-':>12} {c_n:>12.6f} {v_n:>12.6f} {c_n + v_n:>12.6f}")
    print("=" * 80)

    with open(args.log_file, 'a') as f:
        f.write("=" * 80 + "\n")
        f.write(f"{'Combination':<25} {'Grad Loss':>12} {'Center Loss':>12} {'Cov Loss':>12} {'Total':>12}\n")
        f.write("-" * 80 + "\n")
        f.write(f"{'Original+Classic':<25} {g_o:>12.6f} {c_o:>12.6f} {v_o:>12.6f} {g_o + c_o + v_o:>12.6f}\n")
        f.write(f"{'NoGrad+Classic':<25} {'-':>12} {c_n:>12.6f} {v_n:>12.6f} {c_n + v_n:>12.6f}\n")
        f.write("=" * 80 + "\n")
    print(f"\nResults saved to {args.log_file}")
