import math
import os
from pathlib import Path
import time
from matplotlib import pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import torch.optim as optim
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
import lpips
import torch.nn.functional as F

from dataloader import DIV2KDataset

class ResidualBlock(nn.Module):
    def __init__(self, n_feats=64, res_scale=1/8):
        super().__init__()
        self.conv1 = nn.Conv2d(n_feats, n_feats, kernel_size=3, padding=1)
        self.act = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(n_feats, n_feats, kernel_size=3, padding=1)
        self.res_scale = res_scale

    def forward(self, x):
        residual = self.conv1(x)
        residual = self.act(residual)
        residual = self.conv2(residual)
        return x + self.res_scale * residual

class Upsampler(nn.Module):
    def __init__(self, scale, n_feats=64):
        super().__init__()
        modules = []
        # scale must be a power of 2
        num_upsample = int(math.log2(scale)) # scale = 8 then 2 x 2 x 2

        for _ in range(num_upsample):  # Upsample: 2 x 2 x 2 ...
            modules += [
                nn.Conv2d(n_feats, 4 * n_feats, kernel_size=3, padding=1),
                nn.PixelShuffle(2),
                nn.ReLU(inplace=True)
            ]
        self.upsampler = nn.Sequential(*modules)

    def forward(self, x):
        return self.upsampler(x)

class edsr(nn.Module):
    def __init__(self, scale=8, n_feats=64, n_resblocks=8):
        super().__init__()
        self.head = nn.Conv2d(3, n_feats, kernel_size=3, padding=1)

        body = [ResidualBlock(n_feats=n_feats) for _ in range(n_resblocks)]
        self.body = nn.Sequential(*body)

        self.upsampler = Upsampler(scale, n_feats=n_feats)
        self.tail = nn.Conv2d(n_feats, 3, kernel_size=3, padding=1)

    def forward(self, x):
        x = self.head(x) # conv
        residual = self.body(x) 
        residual = x + residual # residual (skip)
        upsampled = self.upsampler(residual)
        out = self.tail(upsampled)
        return out
    

def train(edsr, train_loader, optimizer, epochs, device):
    edsr.train()

    loss_func = nn.L1Loss()
    total_train_time = 0
    train_losses = []
    val_losses = []

    best_val_loss = None

    for epoch in range(epochs):
        total_loss = 0.0
        epoch_start_time = time.time() # Start timing the epoch

        for batch_idx, (lr, hr) in enumerate(train_loader):
            # Clear previous gradients
            optimizer.zero_grad()
            lr = lr.to(device)
            hr = hr.to(device)

            # Forward pass with mixed precision
            # - **Mixed Precision**: `torch.cuda.amp.autocast()` enables faster training with less memory usage.
            with torch.cuda.amp.autocast():
                gen_hr = edsr(lr)
                loss = loss_func(gen_hr, hr)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() # Use .item() to get the scalar value of the loss

        avg_loss = total_loss / len(train_loader)
        train_losses.append(avg_loss)

        total_val_loss = 0.0
        for batch_idx, (lr, hr) in enumerate(val_loader):
            # no grad as validation
            with torch.no_grad():
                lr = lr.to(device)
                hr = hr.to(device)

                with torch.cuda.amp.autocast():
                    gen_hr = edsr(lr)
                    loss = loss_func(gen_hr, hr)

            total_val_loss += loss.item() # Use .item() to get the scalar value of the loss

        avg_val_loss = total_val_loss / len(val_loader)
        val_losses.append(avg_val_loss)
        edsr.train()

        
        epoch_end_time = time.time() # End timing the epoch
        epoch_time = epoch_end_time - epoch_start_time
        total_train_time += epoch_time # Accumulate total training time

        print(f"Epoch [{epoch + 1}/{epochs}], Train Loss: {avg_loss:.6f}, Val loss: {avg_val_loss:.6f}, Epoch time: {epoch_time:.2f} seconds")

        if best_val_loss is None or (avg_val_loss < best_val_loss):
            try:
                torch.save(edsr.state_dict(), 'prev_edsr_x16.pth')
                print("saved model to prev_edsr_x16.pth")
                best_val_loss = avg_val_loss
            except Exception as e:
                print(f'Error saving model: {str(e)}')


    print("Training finished!")
    print(f"Total training time: {total_train_time:.2f} seconds")
    return train_losses, val_losses

def compute_PSNR(img1, img2):
    return peak_signal_noise_ratio(img1, img2)

def compute_SSIM(img1, img2):
    return structural_similarity(img1, img2, data_range=1.0, channel_axis=2)

def get_validation_accuracy(val_loader, model, inference_batch_size, device, number_images=100):
    compute_lpips = lpips.LPIPS(net='alex').to(device)
    total_PSNR = 0
    total_SSIM = 0
    total_LPIPS = 0
    total = 0
    start = time.time()
    for batch_idx, (lr, hr) in enumerate(val_loader):
        lr = lr[:inference_batch_size].to(device)
        hr = hr[:inference_batch_size].to(device)
        with torch.cuda.amp.autocast():
            generated_hr = model(lr)
        lpip = compute_lpips(generated_hr, hr).item()
        generated_hr = tensor_to_image(generated_hr)
        ground_truth = tensor_to_image(hr)
        psnr = compute_PSNR(generated_hr, ground_truth)
        ssim = compute_SSIM(generated_hr, ground_truth)
        total_PSNR += psnr
        total_SSIM += ssim
        total_LPIPS += lpip
        total += 1
        end = time.time()
        inference_time = end - start
        print(f"Image {batch_idx}:  PSNR:{psnr}  SSIM:{ssim}    LPIPS:{lpip}     Time:{inference_time} seconds")
        if (batch_idx +1) % 10 == 0:
            # print(f"    TOTAL: PSNR:{total_PSNR / total} and SSIM:{total_SSIM / total}")
            print(f"TOTAL VALIDATION at {batch_idx + 1}: PSNR:{total_PSNR}     SSIM:{total_SSIM}   LPIPS:{total_LPIPS}    total:{total}")
            print(f"AVERAGE VALIDATION: PSNR:{total_PSNR / total}   SSIM:{total_SSIM / total}   LPIPS:{total_LPIPS / total}")
        if (batch_idx + 1) == number_images:
            break
    end = time.time()
    inference_time = end - start
    print(f'Total Inference took {inference_time:.2f} seconds')
    print(f"AVERAGE VALIDATION: PSNR:{total_PSNR / total}   SSIM:{total_SSIM / total}   LPIPS:{total_LPIPS / total}")
    return total_PSNR

if __name__ == "__main__":

    # Set device
    print(torch.__version__, torch.version.cuda, torch.cuda.is_available())
    DEVICE = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    # Set configuration
    lr_patch_size = 24
    dataset_scale = 8
    scale = 16
    config = {
        'n_resblocks' : 32,
        'n_feats' : 256,
        'train_batch_size': 8,
        'inference_batch_size': 1,
        'lr': 5e-5,
        'epochs': 200,
        'worker_count': 4,
        'epoch_size' : 700,
    }

    transform = transforms.Compose([
        transforms.ToTensor(),
    ])

    dataset_root = Path.cwd() / "dataset"

    train_dataset = DIV2KDataset(
        root_dir=os.path.join(dataset_root),
        transform=transform,
        mode="train",
        hr_dir=os.path.join(dataset_root, "DIV2K_train_HR"),
        lr_dir=os.path.join(dataset_root, "DIV2K_train_LR_x8"),
        epoch_size=config['epoch_size'],  # this is how much of the dataset we cover 
        crop=True,
        scale=dataset_scale,
        patch_size=lr_patch_size,
        downscale=True
    )
    
    val_dataset = DIV2KDataset(
        root_dir=os.path.join(dataset_root, "val"),
        transform=transform,
        mode="val",
        hr_dir=os.path.join(dataset_root, "DIV2K_valid_HR"),
        lr_dir=os.path.join(dataset_root, "DIV2K_valid_LR_x8"),
        crop = True,
        scale=dataset_scale,
        patch_size=lr_patch_size,
        downscale=True
    )

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        shuffle=True,
        batch_size=config['train_batch_size'],
        pin_memory=True,
        num_workers=config['worker_count'],
    )

    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        shuffle=False,
        batch_size=config['inference_batch_size'],
        pin_memory=True,
        num_workers=config['worker_count'],
    )

    # Print datasetlr_patch_size length
    print(f"Train dataset length: {len(train_dataset)}")

    # Initialise Model and optimizer
    model = edsr(scale=scale,
                    n_feats=config['n_feats'],
                    n_resblocks=config['n_resblocks'],
                    ).to(DEVICE)
    
    resume = None
    if resume: 
        if os.path.isfile(resume):
            print(f"Loading weights from {resume}")
            # Load model weights
            checkpoint = torch.load(resume, map_location=DEVICE)
            edsr.load_state_dict(checkpoint)
            print("Weights loaded successfully!")
        else:
            print(f"Error: No file found at {resume}")

    optimizer = optim.Adam(model.parameters(), lr=config.get('lr'))

    # Train model
    print("Start training DDPMs...")
    train_losses, val_losses = train(model, train_loader, optimizer, config['epochs'], DEVICE)

    plt.figure()
    plt.plot(range(1, config['epochs']+1), train_losses, label='Training Loss')
    plt.plot(range(1, config['epochs']+1), val_losses, label='Validation Loss')
    plt.xlabel('Epoch No.')
    plt.ylabel('Loss')
    plt.legend()
    plt.tight_layout()
    plt.show()

    def tensor_to_image(t):
        t = t.squeeze(0).detach().cpu().permute(1,2,0).numpy()
        t = t.astype(np.float32)
        t = np.clip(t, 0, 1)
        return t
    
    #LPIPS
    compute_lpips = lpips.LPIPS(net='alex').to(DEVICE)

    # Validation
    model.eval()
    with torch.no_grad():
        def display_index(i):
            lr, hr = val_dataset[i]
            lr = lr.unsqueeze(0).to(DEVICE)
            hr = hr.unsqueeze(0).to(DEVICE)
            start = time.time()
            with torch.cuda.amp.autocast():
                generated_hr = model(lr).to(DEVICE)
            end = time.time()
            inference_time = end - start
            print(f'Inference took {inference_time:.2f} seconds')
            lpip = compute_lpips(generated_hr, hr).item()
            generated_hr = tensor_to_image(generated_hr)
            ground_truth = tensor_to_image(hr)
            N, C, H, W = lr.shape
            hr_N, hr_C, hr_H, hr_W = hr.shape
            #tuple(config['img_size'][:-1])
            lr_upsampled = F.interpolate(lr, size=(hr_H, hr_W), mode="bicubic", align_corners=False) # [B, 3, H, W]
            lr_upsampled = tensor_to_image(lr_upsampled)

            plt.subplot(2,3,1 + i*3); plt.title("lr_upsampled"); plt.imshow(lr_upsampled)
            plt.subplot(2,3,2 + i*3); plt.title("generated_hr"); plt.imshow(generated_hr)
            plt.subplot(2,3,3 + i*3); plt.title("ground_truth"); plt.imshow(ground_truth)
            print(f"Image {i} PSNR:{compute_PSNR(generated_hr, ground_truth)}   SSIM:{compute_SSIM(generated_hr, ground_truth)}     LPIPS:{lpip}")

        plt.figure(figsize=(12,8))
        display_index(0)
        display_index(1)
        plt.show()

        get_validation_accuracy(val_loader=val_loader,
                                model=model,
                                inference_batch_size=config['inference_batch_size'],
                                device=DEVICE)
        # get validation accuracy
        '''
        total_PSNR = 0
        total_SSIM = 0
        total_LPIP = 0
        total = 0
        start = time.time()
        for batch_idx, (lr, hr) in enumerate(val_loader):
            lr = lr[:config['inference_batch_size']].to(DEVICE)
            hr = hr[:config['inference_batch_size']].to(DEVICE)
            with torch.cuda.amp.autocast():
                generated_hr = model(lr).to(DEVICE)
            lpip = compute_lpips(generated_hr, hr).item()
            generated_hr = tensor_to_image(generated_hr)
            ground_truth = tensor_to_image(hr)
            psnr = compute_PSNR(generated_hr, ground_truth)
            ssim = compute_SSIM(generated_hr, ground_truth)
            total_PSNR += psnr
            total_SSIM += ssim
            total_LPIP += lpip
            total += 1
            if batch_idx % 10 == 0:
                print(f"Batch: {batch_idx} PSNR:{psnr}      SSIM:{ssim}     LPIPS:{lpip}")
                # print(f"    TOTAL: PSNR:{total_PSNR / total} and SSIM:{total_SSIM / total}")
            #if batch_idx == 10:
                #break
        end = time.time()
        inference_time = end - start
        print(f'Total Inference took {inference_time:.2f} seconds')
        print(f"TOTAL VALIDATION: PSNR:{total_PSNR / total}     SSIM:{total_SSIM / total}   LPIPS:{total_LPIP / total}")
        '''