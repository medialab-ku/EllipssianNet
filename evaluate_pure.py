import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import transforms
from PIL import Image
import os
import numpy as np
from argparse import ArgumentParser
import sys
from tqdm import tqdm
from model.EllipssianNet import EllipssianNet


##########################
# 2) Define Test Dataset #
##########################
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

        # Load images / numpy data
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
    """ Recover 2x2xHxW covariance matrix from 3xHxW (xx, yy, xy) """
    cov = torch.zeros((B, 2, 2, H, W), dtype=cov_raw.dtype, device=cov_raw.device)
    cov[:, 0, 0, :, :] = cov_raw[:, 0, 0, :, :] / (W ** 2) # xx
    cov[:, 1, 1, :, :] = cov_raw[:, 1, 1, :, :] / (H ** 2)# yy
    cov[:, 0, 1, :, :] = cov_raw[:, 0, 1, :, :] / (W * H) # xy
    cov[:, 1, 0, :, :] = cov_raw[:, 1, 0, :, :] / (W * H)  # yx = xy
    return cov

def RecoverCov2x2FromCov3(output_cov):
    B, _, H, W = output_cov.shape
    """ Recover 2x2xHxW covariance matrix from 3xHxW (xx, yy, xy) """
    cov = torch.zeros((B, 2, 2, H, W), dtype=output_cov.dtype, device=output_cov.device)
    cov[:, 0, 0, :, :] = output_cov[:, 0, :, :]   # xx
    cov[:, 1, 1, :, :] = output_cov[:, 1, :, :]   # yy
    cov[:, 0, 1, :, :] = output_cov[:, 2, :, :]   # xy
    cov[:, 1, 0, :, :] = output_cov[:, 2, :, :]   # yx = xy
    return cov
def RecoverCholeskyDecomposition(output_cov):
    B, _, H, W = output_cov.shape
    a = output_cov[:, 0, :, :]  # (B, H, W)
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

    recovered_cov = torch.stack([a, b, c], dim=1)  # (B, 3, H, W)
    return recovered_cov
################################################
# 3) Single-Model Evaluation Helper Function   #
################################################
def evaluate_single_model(
    model_path: str,
    test_dataset: Dataset,
    batch_size: int = 8
):
    """
    Loads a model of type `model_class`, using `model_path`,
    then evaluates it on `test_dataset`.

    Returns: (avg_loss_grad, avg_loss_center, avg_loss_cov, avg_loss_total)
    """

    # ----------------------
    # A) Instantiate model
    # ----------------------
    model = EllipssianNet()
    model.cuda()

    # Load model weights
    checkpoint = torch.load(model_path, weights_only=True)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)
    model.eval()

    # ----------------------
    # B) DataLoader
    # ----------------------
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    # ----------------------
    # C) Define Losses
    # ----------------------
    criterion_gradient = nn.MSELoss()
    criterion_center = nn.MSELoss()
    criterion_cov = nn.MSELoss()

    # ----------------------
    # D) Iterate & Evaluate
    # ----------------------
    total_loss_gradient = 0.0
    total_loss_center = 0.0
    total_loss_cov = 0.0
    total_samples = 0

    with torch.no_grad():
        for inputs, gt_gradient, gt_center, gt_cov in tqdm(test_loader, desc=f"{filename}", leave=True):
            inputs = inputs.cuda()
            gt_center = gt_center.cuda()
            gt_cov = NormalizeCov2x2(gt_cov.cuda())
            gt_gradient = gt_gradient.cuda()

            batch_size_actual = inputs.size(0)

            # Forward pass (use `training=False` if your forward supports it)
            output_gradient, output_center, output_cov = model(inputs)

            # Recover COVARIANCE map
            B, _, H, W = output_cov.shape

            log_chol_cov = RecoverLogCholesky(output_cov)
            eval_cov = RecoverCholeskyDecomposition(log_chol_cov)


            # Compute losses
            loss_center = criterion_center(output_center, gt_center)
            loss_cov = criterion_cov(eval_cov, gt_cov)
            tqdm.write(f"loss_cov: {loss_cov.item():.8f}")
            loss_gradient = criterion_gradient(output_gradient, gt_gradient)
            total_loss_gradient += loss_gradient.item() * batch_size_actual

            total_loss_center += loss_center.item() * batch_size_actual
            total_loss_cov += loss_cov.item() * batch_size_actual
            total_samples += batch_size_actual

    # ----------------------
    # E) Final Averages
    # ----------------------
    avg_loss_gradient = total_loss_gradient / total_samples
    avg_loss_center = total_loss_center / total_samples
    avg_loss_cov = total_loss_cov / total_samples
    avg_loss_total = avg_loss_center + avg_loss_cov

    return (avg_loss_gradient, avg_loss_center, avg_loss_cov, avg_loss_total)


#####################################
# 4) Example of how to actually run #
#####################################

if __name__ == "__main__":
    parser = ArgumentParser(description="Training script parameters")
    parser.add_argument('--dataset_path', type=str, default="")
    parser.add_argument('--cov_loss', type=str, default="mse")
    parser.add_argument('--epoch', type=int, default=100)
    parser.add_argument('--dataset_num', type=int, default=10_000)
    parser.add_argument('--model_path', type=str, default="")
    parser.add_argument('--log_file', type=str, default="")

    args = parser.parse_args(sys.argv[1:])
    dataset_path = args.dataset_path

    dataset_num = f"{args.dataset_num}"
    if args.dataset_num > 999:
        dataset_num = f"{int(args.dataset_num / 1000)}K"

    filename = f'ElliNetPure_{dataset_num}_{args.epoch}ep'
    model_path = f'{args.model_path}/{filename}.pth'


    ##############
    # A) Paths   #
    ##############
    # Paths to your dataset
    test_input_dir = f"{dataset_path}/voronoi"
    test_center_dir = f"{dataset_path}/center"
    test_cov_dir = f"{dataset_path}/cov_raw"
    test_gradient_dir = f"{dataset_path}/gradient"


    ###############
    # B) Dataset  #
    ###############
    transform = transforms.Compose([
        transforms.ToTensor(),
    ])
    full_test_dataset = TestImageDataset(
        input_dir=test_input_dir,
        center_dir=test_center_dir,
        cov_dir=test_cov_dir,
        gradient_dir=test_gradient_dir,
        transform=transform
    )

    # We only want the last 10k samples (from e.g. a 60k set)
    full_size = len(full_test_dataset)  # e.g., 60_000
    subset_start = full_size - 10000
    subset_indices = range(subset_start, full_size)
    # subset_indices = range(0, 1)
    last_10k_subset = Subset(full_test_dataset, subset_indices)

    ###############################################
    # E) Evaluate Model 1: CNNWOGrad
    ###############################################

    grad_loss, center_loss, cov_loss, total_loss = evaluate_single_model(
        model_path=model_path,
        test_dataset=last_10k_subset,
        batch_size=8
    )
    message = f"{filename}\t{grad_loss:.6f}\t{center_loss:.6f}\t{cov_loss:.6f}\t{total_loss:.6f}"
    with open(args.log_file, 'a') as f:
        f.write(message + '\n')

