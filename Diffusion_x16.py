import os
from pathlib import Path
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torchvision.utils import save_image, make_grid
from torchvision.datasets import MNIST
import torchvision.transforms as transforms
from torch.utils.data import DataLoader
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
import matplotlib.pyplot as plt
import numpy as np
import math
import time
import lpips

from dataloader import DIV2KDataset  # For tracking time

class SinusoidalPosEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        device = x.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = x[:, None] * emb[None, :]
        emb = torch.cat((emb.sin(), emb.cos()), dim=-1)
        return emb
    
class ConvBlock(nn.Conv2d):
    """
        Conv2D Block
            Args:
                x: (N, C_in, H, W)
            Returns:
                y: (N, C_out, H, W)
    """
    def __init__(self, in_channels, out_channels, kernel_size, activation_fn=None, drop_rate=0.,
                    stride=1, padding='same', dilation=1, groups=1, bias=True, gn=False, gn_groups=8):

        if padding == 'same':
            padding = kernel_size // 2 * dilation

        super(ConvBlock, self).__init__(in_channels, out_channels, kernel_size,
                                            stride=stride, padding=padding, dilation=dilation,
                                            groups=groups, bias=bias)

        self.activation_fn = nn.SiLU() if activation_fn else None
        self.group_norm = nn.GroupNorm(gn_groups, out_channels) if gn else None

    def forward(self, x, time_embedding=None, residual=False):
        if residual:
            x = x + time_embedding
            y = x
            x = super(ConvBlock, self).forward(x)
            y = y + x # y = residual and x is output
        else:
            y = super(ConvBlock, self).forward(x)
        y = self.group_norm(y) if self.group_norm is not None else y
        y = self.activation_fn(y) if self.activation_fn is not None else y
        return y

class Denoiser(nn.Module):
    def __init__(self, image_resolution, hidden_dims=[256, 256], diffusion_time_embedding_dim = 256, n_times=1000):
        super(Denoiser, self).__init__()
        _, _, img_C = image_resolution
        self.time_embedding = SinusoidalPosEmb(diffusion_time_embedding_dim)
        # double channels as passing lr + hr through
        in_channels = img_C * 2 
        self.in_project = ConvBlock(in_channels, hidden_dims[0], kernel_size=7)
        self.time_project = nn.Sequential(
                                 ConvBlock(diffusion_time_embedding_dim, hidden_dims[0], kernel_size=1, activation_fn=True),
                                 ConvBlock(hidden_dims[0], hidden_dims[0], kernel_size=1))
        self.convs = nn.ModuleList([ConvBlock(in_channels=hidden_dims[0], out_channels=hidden_dims[0], kernel_size=3)])
        for idx in range(1, len(hidden_dims)):
            self.convs.append(ConvBlock(hidden_dims[idx-1], hidden_dims[idx], kernel_size=3, dilation=3**((idx-1)//2),
                                                    activation_fn=True, gn=True, gn_groups=8))
        self.out_project = ConvBlock(hidden_dims[-1], out_channels=img_C, kernel_size=3)

    def forward(self, perturbed_x, diffusion_timestep, cond=None):

        diffusion_embedding = self.time_embedding(diffusion_timestep)
        diffusion_embedding = self.time_project(diffusion_embedding.unsqueeze(-1).unsqueeze(-2))

        if cond is not None:
            # upscale lr to hr dimensions
            cond_up = F.interpolate(cond, size=perturbed_x.shape[-2:], mode="bicubic", align_corners=False) # [B, 3, H, W]
            # concat lr to hr
            y = torch.cat([perturbed_x, cond_up], dim=1) # [B, 6, H, W]
        else:
            y = perturbed_x
        
        y = self.in_project(y)
        for i in range(len(self.convs)):
            y = self.convs[i](y, diffusion_embedding, residual = True)
        y = self.out_project(y)
        return y

class Diffusion(nn.Module):
    def __init__(self, model, image_resolution=[28, 28, 1], n_times=1000, beta_minmax=[1e-4, 2e-2], device='cuda', scale=8):
        super(Diffusion, self).__init__()
        self.n_times = n_times
        self.img_H, self.img_W, self.img_C = image_resolution
        self.model = model
        # Define linear cosine schedule (betas)
        betas = self.cosine_schedule(n_times).to(device)
        self.sqrt_betas = torch.sqrt(betas)
        # Define alphas for forward diffusion process
        self.alphas = 1 - betas
        self.sqrt_alphas = torch.sqrt(self.alphas)
        alpha_bars = torch.cumprod(self.alphas, dim=0)
        self.sqrt_one_minus_alpha_bars = torch.sqrt(1-alpha_bars)
        self.sqrt_alpha_bars = torch.sqrt(alpha_bars)
        self.device = device
        self.scale = scale

    def cosine_schedule(self, num_timesteps, s=0.008):
        def f(t):
            return torch.cos((t / num_timesteps + s) / (1 + s) * 0.5 * torch.pi) ** 2

        x = torch.linspace(0, num_timesteps, num_timesteps + 1)
        alphas_cumprod = f(x) / f(torch.tensor([0]))
        betas = 1 - alphas_cumprod[1:] / alphas_cumprod[:-1]
        betas = torch.clip(betas, 0.0001, 0.02)
        return betas

    def extract(self, a, t, x_shape):
        # Extract the specific values for the batch of time-steps `t`
        b, *_ = t.shape
        out = a.gather(-1, t)
        return out.reshape(b, *((1,) * (len(x_shape) - 1)))

    def scale_to_minus_one_to_one(self, x):
        # Scale input `x` from [0, 1] to [-1, 1]
        return x * 2 - 1

    def reverse_scale_to_zero_to_one(self, x):
        # Scale input `x` from [-1, 1] back to [0, 1]
        return (x + 1) * 0.5

    def make_noisy(self, x_zeros, t):
        # Perturb `x_0` into `x_t` (forward diffusion process)
        epsilon = torch.randn_like(x_zeros).to(self.device)
        sqrt_alpha_bar = self.extract(self.sqrt_alpha_bars, t, x_zeros.shape)
        sqrt_one_minus_alpha_bar = self.extract(self.sqrt_one_minus_alpha_bars, t, x_zeros.shape)
        # Let's make noisy sample!: i.e., Forward process with fixed variance schedule
        #      i.e., sqrt(alpha_bar_t) * x_zero + sqrt(1-alpha_bar_t) * epsilon
        noisy_sample = x_zeros * sqrt_alpha_bar + epsilon * sqrt_one_minus_alpha_bar
        return noisy_sample.detach(), epsilon


    def forward(self, x_zeros, cond=None):
        x_zeros = self.scale_to_minus_one_to_one(x_zeros)
        B, _, _, _ = x_zeros.shape
        # 1. Randomly select a diffusion time-step `t`
        t = torch.randint(low=0, high=self.n_times, size=(B,)).long().to(self.device)
        # 2. Forward diffusion: perturb `x_zeros` using the fixed variance schedule
        perturbed_images, epsilon = self.make_noisy(x_zeros, t)
        # 3. Predict the noise (`epsilon`) given the perturbed image at time-step `t`
        pred_epsilon = self.model(perturbed_images, t, cond=cond)
        return perturbed_images, epsilon, pred_epsilon


    def denoise_at_t(self, x_t, timestep, t, cond=None):
        B, _, _, _ = x_t.shape
        # Generate random noise `z` for sampling, except for the final step (`t=0`)
        if t > 1:
            z = torch.randn_like(x_t).to(self.device)
        else:
            z = torch.zeros_like(x_t).to(self.device)
        # at inference, we use predicted noise(epsilon) to restore perturbed data sample.
        # Use the model to predict noise (`epsilon_pred`) given `x_t` at `timestep`
        epsilon_pred = self.model(x_t, timestep, cond=cond)
        alpha = self.extract(self.alphas, timestep, x_t.shape)
        sqrt_alpha = self.extract(self.sqrt_alphas, timestep, x_t.shape)
        sqrt_one_minus_alpha_bar = self.extract(self.sqrt_one_minus_alpha_bars, timestep, x_t.shape)
        sqrt_beta = self.extract(self.sqrt_betas, timestep, x_t.shape)
        # denoise at time t, denoise `x_t` to estimate `x_{t-1}`
        x_t_minus_1 = 1 / sqrt_alpha * (x_t - (1-alpha)/sqrt_one_minus_alpha_bar*epsilon_pred) + sqrt_beta*z
        return x_t_minus_1.clamp(-1., 1)

    def sample(self, cond):
        # Start from random noise vector `x_T`, x_0 (for simplicity, x_T declared as x_t instead of x_T)
        N, C, H, W = cond.shape
        scale = self.scale
        # x_t = torch.randn((N, self.img_C, self.img_H, self.img_W)).to(self.device)

        # Start from noisy upscaled lr
        # img_W and img_W stop reliance on scale as already calulated in config
        cond_up = F.interpolate(cond, size=(self.img_H, self.img_W), mode="bicubic", align_corners=False) # [B, 3, H, W]
        x_t = self.scale_to_minus_one_to_one(cond_up)
        x_t = x_t + torch.randn_like(x_t).to(self.device)

        # Autoregressively denoise from `x_T` to `x_0`
        #     i.e., generate image from noise, x_T
        for t in range(self.n_times-1, -1, -1):
            # timestep = torch.tensor([t]).repeat_interleave(N, dim=0).long().to(self.device)
            timestep = torch.full((N,), t, device=self.device, dtype=torch.long)
            x_t = self.denoise_at_t(x_t, timestep, t, cond=cond)
        # Convert the final result `x_0` back to [0, 1] range
        x_0 = self.reverse_scale_to_zero_to_one(x_t)
        return x_0
    
# Displays the image at `idx` from batch `x`
def show_image(x, idx):
    fig = plt.figure()
    image_data = x[idx].transpose(0, 1).transpose(1, 2).detach().cpu().numpy()
    image_data = np.clip(image_data, 0, 1)
    plt.imshow(image_data)

# Generate and display images at different timesteps
def visualise_forward_process_by_t(diffusion, x, num_timesteps_to_show):
    x = diffusion.scale_to_minus_one_to_one(x)
    timesteps = num_timesteps_to_show
    for t in range(timesteps):
      # timestep = torch.tensor([t]).repeat_interleave(N, dim=0).long().to(DEVICE)
      timestep = torch.tensor([t]).repeat_interleave(x.shape[0], dim=0).long().to(DEVICE)
      x = diffusion.make_noisy(x, timestep)[0]
      if (t % 10 == 0):
        show_image(x, t % 10)

    plt.show()

def train(diffusion, train_loader, optimizer, epochs, device):
    # Set model to train mode
    diffusion.train()

    # Initialise gradient scaler for mixed precision training
    scaler = torch.cuda.amp.GradScaler()
    # Define loss function (Mean Squared Error Loss)
    loss_func = nn.MSELoss()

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
                # Call the diffusion model to get noisy input
                perturbed_images, epsilon, pred_epsilon = diffusion(hr, cond=lr)

                # Calculate the denoising loss
                loss = loss_func(pred_epsilon, epsilon)

            # Use the scaler to scale the loss and backpropagate
            scaler.scale(loss).backward()

            # Update the model parameters using the optimizer
            scaler.step(optimizer)

            # Update the scaler for the next iteration
            # The GradScaler is updated after the optimizer step
            scaler.update()

            # Accumulate the loss
            total_loss += loss.item() # Use .item() to get the scalar value of the loss

        # Print the average loss for this epoch
        avg_loss = total_loss / len(train_loader)
        train_losses.append(avg_loss)

        total_val_loss = 0.0
        for batch_idx, (lr, hr) in enumerate(val_loader):
            # no grad as validation
            with torch.no_grad():
                lr = lr.to(device)
                hr = hr.to(device)

                with torch.cuda.amp.autocast():
                    # Call the diffusion model to get noisy input
                    perturbed_images, epsilon, pred_epsilon = diffusion(hr, cond=lr)
                    loss = loss_func(pred_epsilon, epsilon)

            total_val_loss += loss.item() # Use .item() to get the scalar value of the loss

        avg_val_loss = total_val_loss / len(val_loader)
        val_losses.append(avg_val_loss)
        diffusion.train()

        epoch_end_time = time.time() # End timing the epoch
        epoch_time = epoch_end_time - epoch_start_time
        total_train_time += epoch_time # Accumulate total training time

        print(f"Epoch [{epoch + 1}/{epochs}], Train Loss: {avg_loss:.6f}, Val loss: {avg_val_loss:.6f}, Epoch time: {epoch_time:.2f} seconds")

        if best_val_loss is None or (avg_val_loss < best_val_loss):
            torch.save(diffusion.state_dict(), 'prev_model_x16.pth')
            print("saved model to prev_model_x16.pth")
            best_val_loss = avg_val_loss


    print("Training finished!")
    print(f"Total training time: {total_train_time:.2f} seconds")
    return train_losses, val_losses

def tensor_to_image(t):
    t = t.squeeze(0).detach().cpu().permute(1,2,0).numpy()
    t = np.clip(t, 0, 1)
    return t

def compute_PSNR(img1, img2):
    return peak_signal_noise_ratio(img1, img2)

def compute_SSIM(img1, img2):
    return structural_similarity(img1, img2, data_range=1.0, channel_axis=2)

def get_validation_accuracy(val_loader, diffusion, inference_batch_size, device, number_images=100):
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
            generated_hr = diffusion.sample(cond=lr)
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
        'img_size': (lr_patch_size*dataset_scale, lr_patch_size*dataset_scale, 3), # size of images
        'timestep_embedding_dim': 256, # dimensionality of embeddings
        'n_layers': 8,
        'hidden_dim': 256,
        'n_timesteps': 500, # total steps for adding / removing noise
        'beta_minmax': [1e-4, 2e-2], # defines range of noise scales
        'train_batch_size': 8,
        'inference_batch_size': 1,
        'lr': 5e-5,
        'epochs': 200,
        'seed': 42, # set seed for reproducibility
        'worker_count': 4,
        'epoch_size' : 500,
    }

    # Initiliase dimensions and fixed seed
    hidden_dims = [config['hidden_dim'] for _ in range(config['n_layers'])]
    torch.manual_seed(config['seed'])
    np.random.seed(config['seed'])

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
        downscale=True,
    )
    
    val_dataset = DIV2KDataset(
        root_dir=os.path.join(dataset_root),
        transform=transform,
        mode="val",
        hr_dir=os.path.join(dataset_root, "DIV2K_valid_HR"),
        lr_dir=os.path.join(dataset_root, "DIV2K_valid_LR_x8"),
        crop = True,
        scale=dataset_scale,
        patch_size=lr_patch_size,
        downscale=True,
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

    # Print a few samples from it
    for i in range(3):
        img_a, img_b  = train_dataset[i]
        # print(f"Sample {i}: img_a shape = {img_a.shape}, img_b shape = {img_b.shape}")

    for i in range(3):
        img_a, img_b  =val_dataset[i]
        # print(f"Sample {i}: img_a shape = {img_a.shape}, img_b shape = {img_b.shape}")

    # Initialise Model and optimizer
    model = Denoiser(image_resolution=config.get('img_size'),
                 hidden_dims=hidden_dims,
                 diffusion_time_embedding_dim=config.get('timestep_embedding_dim'),
                 n_times=config.get('n_timesteps')).to(DEVICE)

    diffusion = Diffusion(model, image_resolution=config.get('img_size'),
                      n_times=config.get('n_timesteps'),
                      beta_minmax=config.get('beta_minmax'),
                      device=DEVICE, scale=scale)
    
    # Checkpointing
    # resume = Path.cwd() / 'prev_model_x16.pth'
    resume = None
    if resume: 
        if os.path.isfile(resume):
            print(f"Loading weights from {resume}")
            # Load model weights
            checkpoint = torch.load(resume, map_location=DEVICE)
            diffusion.load_state_dict(checkpoint)
            print("Weights loaded successfully!")
        else:
            print(f"Error: No file found at {resume}")

    optimizer = optim.Adam(model.parameters(), lr=config.get('lr'))

    # Train model
    print("Start training DDPMs...")
    train_losses, val_losses = train(diffusion, train_loader, optimizer, config['epochs'], DEVICE)

    # plot training curve
    plt.figure()
    plt.plot(range(1, config['epochs']+1), train_losses, label='Training Loss')
    plt.plot(range(1, config['epochs']+1), val_losses, label='Validation Loss')
    plt.xlabel('Epoch No.')
    plt.ylabel('Loss')
    plt.legend()
    plt.tight_layout()
    plt.show()

    compute_lpips = lpips.LPIPS(net='alex').to(DEVICE)
    model.eval()
    with torch.no_grad():
        def display_index(i):
            lr, hr = val_dataset[i]
            lr = lr.unsqueeze(0).to(DEVICE)
            hr = hr.unsqueeze(0).to(DEVICE)
            start = time.time()
            with torch.cuda.amp.autocast():
                generated_hr = diffusion.sample(cond=lr)
            end = time.time()
            inference_time = end - start
            print(f'Inference took {inference_time:.2f} seconds')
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
            print(f"Image {i} PSNR:{compute_PSNR(generated_hr, ground_truth)} and SSIM:{compute_SSIM(generated_hr, ground_truth)}")

        plt.figure(figsize=(12,8))
        display_index(0)
        display_index(1)
        plt.show()


        # get validation accuracy
        get_validation_accuracy(val_loader=val_loader, 
                                diffusion=diffusion, 
                                inference_batch_size=config['inference_batch_size'], 
                                device=DEVICE)


            



