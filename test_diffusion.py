import os
from pathlib import Path
import torch
import torchvision.transforms as transforms

from Diffusion import Diffusion, Denoiser, get_validation_accuracy
from dataloader import DIV2KDataset  # For tracking time

MODEL_PATH = "prev_model.pth" 
DATASET_ROOT = Path.cwd() / "dataset"

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Testing model: {MODEL_PATH}")

    # Set configuration
    lr_patch_size = 24
    scale = 8
    config = {
        'img_size': (lr_patch_size*scale, lr_patch_size*scale, 3), # size of images
        'timestep_embedding_dim': 256, # dimensionality of embeddings
        'n_layers': 8,
        'hidden_dim': 256,
        'n_timesteps': 500, # total steps for adding / removing noise
        'beta_minmax': [1e-4, 2e-2], # defines range of noise scales
        'train_batch_size': 8,
        'inference_batch_size': 1,
        'lr': 5e-5,
        'epochs': 10,
        'seed': 42, # set seed for reproducibility
        'worker_count': 4,
        'epoch_size' : 700,
    }
    hidden_dims = [config['hidden_dim'] for _ in range(config['n_layers'])]

    transform = transforms.Compose([
        transforms.ToTensor(),
    ])

    val_dataset = DIV2KDataset(
        root_dir=os.path.join(DATASET_ROOT),
        transform=transform,
        mode="val",
        hr_dir=os.path.join(DATASET_ROOT, "DIV2K_valid_HR"),
        lr_dir=os.path.join(DATASET_ROOT, "DIV2K_valid_LR_x8"),
        crop = True,
        scale=scale,
        patch_size=lr_patch_size
    )

    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        shuffle=False,
        batch_size=config['inference_batch_size'],
        pin_memory=True,
        num_workers=config['worker_count'],
    )

    # Load model
    model = Denoiser(image_resolution=config.get('img_size'),
                hidden_dims=hidden_dims,
                diffusion_time_embedding_dim=config.get('timestep_embedding_dim'),
                n_times=config.get('n_timesteps')).to(device)
    diffusion = Diffusion(model, image_resolution=config.get('img_size'),
                    n_times=config.get('n_timesteps'),
                    beta_minmax=config.get('beta_minmax'),
                    device=device, scale=scale)
    
    
    if not os.path.exists(MODEL_PATH):
        print(f"ERROR: Could not find model at {MODEL_PATH}")
        return

    # Load weights
    state_dict = torch.load(MODEL_PATH, map_location=device)
    diffusion.load_state_dict(state_dict)
    diffusion.to(device)
    diffusion.eval()

    print("Running evaluation...")
    with torch.no_grad():
        get_validation_accuracy(val_loader=val_loader,
                                diffusion=diffusion,
                                inference_batch_size=config['inference_batch_size'],
                                device=device)

if __name__ == "__main__":
    main()
