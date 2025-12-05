import os
from pathlib import Path
import torch
import torchvision.transforms as transforms

from dataloader import DIV2KDataset
from edsr import edsr, get_validation_accuracy  # For tracking time

MODEL_PATH = "prev_edsr.pth" 
DATASET_ROOT = Path.cwd() / "dataset"

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Testing model: {MODEL_PATH}")

    # Set configuration
    lr_patch_size = 24
    dataset_scale=8
    scale = 8
    config = {
        'n_resblocks' : 32,
        'n_feats' : 256,
        'train_batch_size': 8,
        'inference_batch_size': 1,
        'epochs': 4,
        'worker_count': 4,
        'epoch_size' : 700,
    }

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
        scale=dataset_scale,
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
    model = edsr(scale=scale,
                n_feats=config['n_feats'],
                n_resblocks=config['n_resblocks'],
                ).to(device)
    
    
    
    if not os.path.exists(MODEL_PATH):
        print(f"ERROR: Could not find model at {MODEL_PATH}")
        return

    # Load weights
    state_dict = torch.load(MODEL_PATH, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    print("Running evaluation...")
    with torch.no_grad():
        get_validation_accuracy(val_loader=val_loader,
                                model=model,
                                inference_batch_size=config['inference_batch_size'],
                                device=device)

if __name__ == "__main__":
    main()