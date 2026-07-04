import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms
from torch.utils.data import DataLoader, Dataset, Subset
from PIL import Image
import os
from tqdm import tqdm
from argparse import ArgumentParser
import sys
import numpy as np
from torch.optim.lr_scheduler import LambdaLR
from datetime import datetime

from model.EllipssianNetNoGrad import EllipssianNetNoGrad


class ImageDataset(Dataset):
    def __init__(self, input_dir, center_dir, cov_dir, transform=None):
        self.input_dir = input_dir
        self.center_dir = center_dir
        self.cov_dir = cov_dir
        self.input_names = sorted(os.listdir(input_dir))
        self.center_names = sorted(os.listdir(center_dir))
        self.cov_names = sorted(os.listdir(cov_dir))
        self.transform = transform

    def __len__(self):
        return len(self.input_names)

    def __getitem__(self, idx):
        input_img_path = os.path.join(self.input_dir, self.input_names[idx])
        center_img_path = os.path.join(self.center_dir, self.center_names[idx])
        cov_np_path = os.path.join(self.cov_dir, self.cov_names[idx])

        input_image = Image.open(input_img_path).convert('RGB')
        target_center = Image.open(center_img_path).convert('L')
        target_cov = np.load(cov_np_path)

        if self.transform:
            input_image = self.transform(input_image)
            target_center = self.transform(target_center)
        target_cov = torch.tensor(target_cov, dtype=torch.float32)

        return input_image, target_center, target_cov


if __name__ == '__main__':
    parser = ArgumentParser(description="Training script parameters (NoGrad variant)")
    parser.add_argument('--dataset_path', type=str, default="")
    parser.add_argument('--train_mode', type=str, default="")
    parser.add_argument('--epoch', type=int, default=100)
    parser.add_argument('--dataset_num', type=int, default=10_000)
    parser.add_argument('--batch_size', type=int, default=5)
    parser.add_argument('--chkpoint_load_path', type=str, default="")
    parser.add_argument('--chkpoint_save_path', type=str, default="")
    args = parser.parse_args(sys.argv[1:])
    dataset_path = args.dataset_path
    train_mode = args.train_mode
    chkpoint_load_path = args.chkpoint_load_path
    chkpoint_save_path = args.chkpoint_save_path

    os.makedirs(chkpoint_save_path, exist_ok=True)

    dataset_num = f"{args.dataset_num}"
    if args.dataset_num > 999:
        dataset_num = f"{int(args.dataset_num / 1000)}K"
    filename = f'EllipssianNetNoGrad_{dataset_num}_{args.epoch}ep'

    def save_checkpoint(epoch, model, optimizer, scheduler, path):
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scheduler_state_dict': scheduler.state_dict()
        }
        torch.save(checkpoint, path)
        print(f"Checkpoint saved at epoch {epoch} to {path}")

    def load_checkpoint(path, model, optimizer, scheduler):
        checkpoint = torch.load(path)
        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        start_epoch = checkpoint['epoch'] + 1
        print(f"Checkpoint loaded. Resuming from epoch {start_epoch}")
        return start_epoch

    transform = transforms.Compose([transforms.ToTensor()])

    train_dataset = ImageDataset(
        input_dir=dataset_path + '/voronoi',
        center_dir=dataset_path + '/center',
        cov_dir=dataset_path + '/cov_cholesky_norm',
        transform=transform
    )
    subset_indices = range(int(args.dataset_num))
    train_subset = Subset(train_dataset, subset_indices)
    train_loader = DataLoader(train_subset, batch_size=args.batch_size, shuffle=True)

    model = EllipssianNetNoGrad().cuda()

    criterion_center = nn.MSELoss()
    criterion_cov = nn.MSELoss()

    start_lr = 1e-4
    end_lr = 1e-6

    start_epoch = 0
    num_epochs = args.epoch

    def exponential_decay(epoch, num_epochs, start_lr, end_lr):
        decay_rate = (end_lr / start_lr) ** (1 / num_epochs)
        return decay_rate ** epoch

    optimizer = optim.Adam([
        {'params': model.encoder.parameters(), 'lr': start_lr},
        {'params': model.center_decoder.parameters(), 'lr': start_lr},
        {'params': model.cov_decoder.parameters(), 'lr': start_lr}
    ])

    scheduler = LambdaLR(
        optimizer,
        lr_lambda=lambda epoch: exponential_decay(epoch, num_epochs, start_lr, end_lr)
    )

    if train_mode == "load_chk":
        start_epoch = load_checkpoint(chkpoint_load_path, model, optimizer, scheduler)

    file_name_time = datetime.now().strftime("%y%m%d_%H%M%S")
    for epoch in range(start_epoch, num_epochs):
        model.train()
        running_loss = 0.0
        avg_center_loss = 0.0
        avg_cov_loss = 0.0

        progress_bar = tqdm(train_loader, desc=f"Epoch [{epoch + 1}/{num_epochs}]", unit="batch")

        for inputs, target_center, target_cov in progress_bar:
            inputs = inputs.cuda()
            target_center = target_center.cuda()
            target_cov = target_cov.cuda()

            output_center, output_cov = model(inputs)

            loss_center = criterion_center(output_center, target_center)
            loss_cov = criterion_cov(output_cov, target_cov)

            loss = loss_center + loss_cov

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            avg_center_loss += loss_center.item()
            avg_cov_loss += loss_cov.item()
            progress_bar.set_postfix({
                "Total Loss": f"{loss.item():.6f}",
                "Center Loss": f"{loss_center.item():.6f}",
                "Cov Loss": f"{loss_cov.item():.6f}"
            })
        scheduler.step()
        log_epoch = (
            f"Epoch [{epoch + 1}/{num_epochs}] "
            f"Total Loss: {running_loss / len(train_loader):.6f}, "
            f"Center Loss: {avg_center_loss / len(train_loader):.6f}, "
            f"Cov Loss: {avg_cov_loss / len(train_loader):.6f}, "
            f"Learning Rate: {scheduler.get_last_lr()[0]:.8f}"
        )
        print(f"Epoch [{epoch + 1}/{num_epochs}] Average Loss: {running_loss / len(train_loader):.6f}")
        print(f"Learning Rate: {scheduler.get_last_lr()}")

        timestamp = datetime.now().strftime("%y%m%d, %H%M%S")
        log_line = f"{timestamp} | {log_epoch}\n"

        log_path = os.path.join(chkpoint_save_path, f"{filename}_{file_name_time}.txt")
        with open(log_path, "a") as f:
            f.write(log_line)

        if (epoch + 1) % 5 == 0:
            checkpoint_path = chkpoint_save_path + f'/chkpoint_{epoch + 1:03d}.pth'
            save_checkpoint(epoch, model, optimizer, scheduler, checkpoint_path)

    torch.save(model.state_dict(), chkpoint_save_path + f'/EllipssianNetNoGrad.pth')
    print("Training Complete!")
