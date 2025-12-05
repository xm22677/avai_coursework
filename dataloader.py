import os
import random
import re
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms.functional as TF

class DIV2KDataset(Dataset):
    """
    A PyTorch `Dataset` class for the Super Resolution task.

    This dataset loads pre-defined pairs of low resolution and high resolution images

    Attributes
    ----------
    root_dir : str
        Path to the directory containing recipe image folders.
    transform : callable, optional
        A torchvision-compatible transform applied to each image.
    mode : str
        One of {'train', 'val', 'test'} indicating dataset behavior.
    lr_dir : string
        Directory for low resolution images
    hr_dir : string
        Directory for high resolution images
    fixed_pairs : list
        List of matching (img_a_path, img_b_path) tuples 
    epoch_size : int
        Number of samples per epoch in training mode.
    """

    def __init__(self, root_dir, transform=None, mode='train', 
                 lr_dir=None, hr_dir=None, epoch_size=None, crop=False, scale=None, patch_size=None, noise_sigma=None, downscale=False):
        """
        Initialize the ProgressionDataset.

        Parameters
        ----------
        root_dir : str
            Root directory containing recipe folders or image pairs.
        transform : callable, optional
            Optional torchvision transform for image preprocessing.
        mode : str, default='train'
            Operation mode: 'train', 'val', or 'test'.
        lr_dir : string
            Directory for low resolution images
        hr_dir : string
            Directory for high resolution images
        epoch_size : int, optional
            Number of samples per epoch (required for 'train' mode).
        """
        self.root_dir = root_dir
        self.transform = transform
        self.crop = crop
        self.transform = transform
        self.mode = mode
        self.scale = scale
        self.patch_size = patch_size
        self.noise_sigma = noise_sigma
        self.downscale = downscale
        
        print(f"Initializing dataset in '{self.mode}' mode.")


        if lr_dir is None or hr_dir is None:
            raise ValueError("Must include 'lr_dir' and 'hr_dir'")
        
        if self.mode == 'train':
            if epoch_size is None:
                raise ValueError("In 'train' mode, 'epoch_size' must be provided.")
            self.epoch_size = epoch_size

        # LOAD LR IMAGES
        lr_path = os.path.join(self.root_dir, lr_dir)
        self.lr_image_files = sorted([f for f in os.listdir(lr_path) if f.lower().endswith('.png')])

        print(f"Found {len(self.lr_image_files)} lr images for training.")

        # LOAD HR IMAGES
        hr_path = os.path.join(self.root_dir, hr_dir)
        self.hr_image_files = sorted([f for f in os.listdir(hr_path) if f.lower().endswith('.png')])

        print(f"Found {len(self.hr_image_files)} hr images for training.")

        # CREATE FIXED PAIRS
        self.fixed_pairs = []
        for lr, hr in zip(self.lr_image_files, self.hr_image_files):
            assert lr[:-6] + '.png' == hr, f"Mismatch between lr and hr images: {lr, lr[:-6] + '.png'} vs {hr}"
            index = hr[:-4]
            lr_path = os.path.join(self.root_dir, lr_dir, f"{index}x8.png")
            hr_path = os.path.join(self.root_dir, hr_dir, f"{index}.png")

            try:
                img = Image.open(lr_path)
                img2 = Image.open(hr_path)
                img.verify()
                img2.verify()
            except:
                print(f"Warning: Images at {index} are corrputed. Skipping.")
                continue


            if os.path.exists(lr_path) and os.path.exists(hr_path):
                self.fixed_pairs.append((lr_path, hr_path))
            else:
                print(lr_path, hr_path)
                print(f"Warning: Could not find pair for index {index}. Skipping.")

        print(f"Loaded {len(self.fixed_pairs)} fixed pairs for {self.mode}.")



    def __len__(self):
        """
        Return the number of samples in the dataset.

        Returns
        -------
        int
            `epoch_size` in training mode, or number of fixed pairs otherwise.
        """
        return self.epoch_size if self.mode == 'train' else len(self.fixed_pairs)

    def __getitem__(self, idx=None):
        """
        Retrieve a dataset sample at the given index.

        Parameters
        ----------
        idx : int, optional
            Sample index, defaults to None

        Returns
        -------
        tuple
            (img_a, img_b)
            where `img_a` and `img_b` are transformed tensors of lr and hr image pairs
        """
        if idx is None:
            raise ValueError("'idx' must be provided.")
        img_a_path, img_b_path= self.fixed_pairs[idx]


        img_a = Image.open(img_a_path).convert("RGB")
        img_b = Image.open(img_b_path).convert("RGB")
        patch_size = self.patch_size
        scale = self.scale
        
        if self.mode == 'train': # Data augmentation
            # random horizontal flip
            if torch.rand(1).item() > 0.5:
                img_a = TF.hflip(img_a)
                img_b = TF.hflip(img_b)

            # random rotation between -20 and 20
            angle = random.uniform(-20, 20)
            img_a = TF.rotate(img_a, angle)
            img_b = TF.rotate(img_b, angle)

        if self.crop:
            W, H = img_a.size
            img_a_ps = patch_size
            img_b_ps = patch_size * scale

            x = random.randint(0, H - img_a_ps)
            y = random.randint(0, W - img_a_ps)

            img_a = TF.crop(img_a, top=x, left=y, height=img_a_ps, width=img_a_ps)

            bx, by = x * scale, y * scale
            img_b = TF.crop(img_b, top=bx, left=by, height=img_b_ps, width=img_b_ps)


        if self.transform:
            img_a, img_b = self.transform(img_a), self.transform(img_b)

        if self.noise_sigma:
            sigma = float(self.noise_sigma)
            noise = torch.randn_like(img_a) * sigma
            img_a = torch.clamp(img_a + noise, 0.0, 1.0)

        if self.downscale:
            img_a = img_a.unsqueeze(0)
            img_a = torch.nn.functional.interpolate(img_a, scale_factor=1/2, mode='bicubic', align_corners=False)
            img_a = img_a.squeeze(0)
            
        return img_a, img_b
