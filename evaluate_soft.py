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
        return input_image, target_gradient, target_center, target_cov


def NormalizeCov2x2(cov_raw):
    B, _, _, H, W = cov_raw.shape
    cov = torch.zeros((B, 2, 2, H, W), dtype=cov_raw.dtype, device=cov_raw.device)
    cov[:, 0, 0, :, :] = cov_raw[:, 0, 0, :, :] / (W ** 2)
    cov[:, 1, 1, :, :] = cov_raw[:, 1, 1, :, :] / (H ** 2)
    cov[:, 0, 1, :, :] = cov_raw[:, 0, 1, :, :] / (W * H)
    cov[:, 1, 0, :, :] = cov_raw[:, 1, 0, :, :] / (W * H)
    return cov


def RecoverCholeskyDecomposition(output_cov):
    B, _, H, W = output_cov.shape
    a = output_cov[:, 0, :, :]
    b = output_cov[:, 1, :, :]
    c = output_cov[:, 2, :, :]

    cov = torch.zeros((B, 2, 2, H, W), dtype=output_cov.dtype, device=output_cov.device)
    cov[:, 0, 0, :, :] = (a ** 2) / (W ** 2)
    cov[:, 0, 1, :, :] = (a * b) / (W * H)
    cov[:, 1, 0, :, :] = (a * b) / (W * H)
    cov[:, 1, 1, :, :] = (b ** 2 + c ** 2) / (H ** 2)
    return cov


def RecoverLogCholesky(output_cov):
    a_log = output_cov[:, 0, :, :]
    b_norm = output_cov[:, 1, :, :]
    c_log = output_cov[:, 2, :, :]

    a = torch.expm1(a_log)
    c = torch.expm1(c_log)
    b = torch.sign(b_norm) * torch.expm1(b_norm.abs())

    recovered_cov = torch.stack([a, b, c], dim=1)
    return recovered_cov


def evaluate_single_model(model_path, test_dataset, desc="", batch_size=8):
    model = EllipssianNet()
    model.cuda()

    checkpoint = torch.load(model_path, weights_only=True)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    model.eval()

    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    criterion_gradient = nn.MSELoss()
    criterion_center = nn.MSELoss()
    criterion_cov = nn.MSELoss()

    total_loss_gradient = 0.0
    total_loss_center = 0.0
    total_loss_cov = 0.0
    total_samples = 0

    with torch.no_grad():
        for inputs, gt_gradient, gt_center, gt_cov in tqdm(test_loader, desc=desc, leave=True):
            inputs = inputs.cuda()
            gt_center = gt_center.cuda()
            gt_cov = NormalizeCov2x2(gt_cov.cuda())
            gt_gradient = gt_gradient.cuda()

            batch_size_actual = inputs.size(0)

            output_gradient, output_center, output_cov = model(inputs)

            log_chol_cov = RecoverLogCholesky(output_cov)
            eval_cov = RecoverCholeskyDecomposition(log_chol_cov)

            loss_center = criterion_center(output_center, gt_center)
            loss_cov = criterion_cov(eval_cov, gt_cov)
            loss_gradient = criterion_gradient(output_gradient, gt_gradient)

            total_loss_gradient += loss_gradient.item() * batch_size_actual
            total_loss_center += loss_center.item() * batch_size_actual
            total_loss_cov += loss_cov.item() * batch_size_actual
            total_samples += batch_size_actual

    avg_loss_gradient = total_loss_gradient / total_samples
    avg_loss_center = total_loss_center / total_samples
    avg_loss_cov = total_loss_cov / total_samples
    avg_loss_total = avg_loss_gradient + avg_loss_center + avg_loss_cov

    return avg_loss_gradient, avg_loss_center, avg_loss_cov, avg_loss_total


if __name__ == "__main__":
    parser = ArgumentParser(description="Evaluate original and soft models on both datasets")
    parser.add_argument('--original_model', type=str, required=True, help="Path to original EllipssianNet weights")
    parser.add_argument('--soft_model', type=str, required=True, help="Path to ElliNetSoft weights")
    parser.add_argument('--classic_dataset', type=str, default="/home/mg/work/dataset/eval_ellipssian")
    parser.add_argument('--soft_dataset', type=str, default="/home/mg/work/dataset/eval_soft")
    parser.add_argument('--log_file', type=str, default="eval_results.txt")
    parser.add_argument('--batch_size', type=int, default=8)
    args = parser.parse_args(sys.argv[1:])

    transform = transforms.Compose([transforms.ToTensor()])

    # Load classic dataset
    classic_ds = TestImageDataset(
        input_dir=f"{args.classic_dataset}/voronoi",
        center_dir=f"{args.classic_dataset}/center",
        cov_dir=f"{args.classic_dataset}/cov_raw",
        gradient_dir=f"{args.classic_dataset}/gradient",
        transform=transform
    )

    # Load soft dataset
    soft_ds = TestImageDataset(
        input_dir=f"{args.soft_dataset}/voronoi",
        center_dir=f"{args.soft_dataset}/center",
        cov_dir=f"{args.soft_dataset}/cov_raw",
        gradient_dir=f"{args.soft_dataset}/gradient",
        transform=transform
    )

    results = []

    # 1. Original model on classic dataset
    print("\n=== Original Model + Classic Dataset ===")
    g, c, v, t = evaluate_single_model(args.original_model, classic_ds, desc="Original+Classic", batch_size=args.batch_size)
    results.append(("Original+Classic", g, c, v, t))

    # 2. Original model on soft dataset
    print("\n=== Original Model + Soft Dataset ===")
    g, c, v, t = evaluate_single_model(args.original_model, soft_ds, desc="Original+Soft", batch_size=args.batch_size)
    results.append(("Original+Soft", g, c, v, t))

    # 3. Soft model on classic dataset
    print("\n=== Soft Model + Classic Dataset ===")
    g, c, v, t = evaluate_single_model(args.soft_model, classic_ds, desc="Soft+Classic", batch_size=args.batch_size)
    results.append(("Soft+Classic", g, c, v, t))

    # 4. Soft model on soft dataset
    print("\n=== Soft Model + Soft Dataset ===")
    g, c, v, t = evaluate_single_model(args.soft_model, soft_ds, desc="Soft+Soft", batch_size=args.batch_size)
    results.append(("Soft+Soft", g, c, v, t))

    # Print summary
    print("\n" + "=" * 80)
    print(f"{'Combination':<25} {'Grad Loss':>12} {'Center Loss':>12} {'Cov Loss':>12} {'Total':>12}")
    print("-" * 80)
    for name, g, c, v, t in results:
        print(f"{name:<25} {g:>12.6f} {c:>12.6f} {v:>12.6f} {t:>12.6f}")
    print("=" * 80)

    # Save to log
    with open(args.log_file, 'a') as f:
        f.write("=" * 80 + "\n")
        f.write(f"{'Combination':<25} {'Grad Loss':>12} {'Center Loss':>12} {'Cov Loss':>12} {'Total':>12}\n")
        f.write("-" * 80 + "\n")
        for name, g, c, v, t in results:
            f.write(f"{name:<25} {g:>12.6f} {c:>12.6f} {v:>12.6f} {t:>12.6f}\n")
        f.write("=" * 80 + "\n")
    print(f"\nResults saved to {args.log_file}")
