from __future__ import print_function
from pathlib import Path
import time
import matplotlib.pyplot as plt
import os

import numpy as np
from models import *

import torch
import torch.optim

from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from utils.denoising_utils import *
import torchvision.transforms as transforms
import torch.nn.functional as F
import lpips

if __name__=='__main__':

    project_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(project_root))
    from dataloader import DIV2KDataset 

    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark =True

    use_gpu = True

    if use_gpu:
        dtype = torch.cuda.FloatTensor
    else:
        dtype = torch.float32

    imsize =-1
    PLOT = True

    dataset_root = Path.cwd() / ".." / "dataset"
    print(dataset_root)
    val_dataset = DIV2KDataset(
            root_dir=os.path.join(dataset_root, "val"),
            transform=transforms.ToTensor(),
            mode="val",
            hr_dir=os.path.join(dataset_root, "DIV2K_valid_HR"),
            lr_dir=os.path.join(dataset_root, "DIV2K_valid_LR_x8"),
            # noise_sigma=0.5,
        )



    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        shuffle=False,
        batch_size=1,
        pin_memory=True,
        num_workers=4,
    )

    INPUT = 'noise' # 'meshgrid'
    pad = 'reflection'
    OPT_OVER = 'net' # 'net,input'

    #training parameters
    reg_noise_std = 1./30.
    LR = 0.01

    OPTIMIZER='adam' # 'LBFGS'
    show_every = 1000
    exp_weight=0.99

    num_iter = 1500
    input_depth = 3
    figsize = 4
    random_noise = True


    # get validation accuracy
    compute_lpips = lpips.LPIPS(net='alex').type(dtype)
    def compute_PSNR(img1, img2):
        return peak_signal_noise_ratio(img1, img2)

    def compute_SSIM(img1, img2):
        return structural_similarity(img1, img2, data_range=1.0, channel_axis=0)

    total_PSNR = 0
    total_SSIM = 0
    total_LPIPS = 0
    total = 0
    start = time.time()
    for batch_idx, (lr_img_torch, hr_img_torch) in enumerate(val_loader):
        # if batch_idx < 73:
            # continue

    # # Set up the parameters for training
    # 
    # Main parameters
    # 
    # 1. **num_iter** controls the number of iterations for training
    # 
    # 2. **LR** controls the learning rate
    # 
    # 3. Two types of **optimizer** exists here. (1) **adam** (2) **LBFGS**
    # 
    # In function **get_net**, there exists five types of Neural Network (1) **ResNet** (2) **skip** (3) **texture_nets** (4) **UNet** (5) **identity**
    # Variable **mse** controls the type of loss here.

        if use_gpu:
            lr_img_torch = lr_img_torch.cuda()
            hr_img_torch = hr_img_torch.cuda()

        lr_img_np = lr_img_torch.detach().cpu().numpy()[0]
        hr_img_np = hr_img_torch.detach().cpu().numpy()[0]

        #Network structure
        net = get_net(input_depth, 'skip', pad,
                    skip_n33d=32,
                    skip_n33u=32,
                    skip_n11=4,
                    num_scales=5,
                    upsample_mode='bicubic').type(dtype)

        # whether to generate random noise or noisy image
        _, _, H, W = hr_img_torch.shape
        net_input = get_noise(input_depth, INPUT, (H, W)).type(dtype).detach()
        # net_input = np_to_torch(img_noisy_np).type(dtype)

        # Compute number of parameters
        s  = sum([np.prod(list(p.size())) for p in net.parameters()]);
        print ('Number of params: %d' % s)

        # Loss
        mse = torch.nn.MSELoss().type(dtype)

        net_input_saved = net_input.detach().clone()
        noise = net_input.detach().clone()
        #smoothing image
        #out_hr_avg = net_input_saved

        #without smoothing
        out_hr_avg = None

        last_net = None
        psrn_noisy_last = 0

        i = 0
        def closure():

            global i, out_hr_avg, psrn_noisy_last, last_net, net_input

            if reg_noise_std > 0:
                net_input = net_input_saved + (noise.normal_() * reg_noise_std)

            out_hr = net(net_input)

            # Smoothing
            if out_hr_avg is None:
                out_hr_avg = out_hr.detach()
            else:
                out_hr_avg = out_hr_avg * exp_weight + out_hr.detach() * (1 - exp_weight)

            # get loss from downsample to lr
            # out_lr = downsampler(out_hr)
            _, _, H, W = out_hr.shape
            scale = 1/8
            out_lr = F.interpolate(out_hr, size=(int(H*scale), int(W*scale)), mode="bicubic", align_corners=False) 
            # out_lr_avg = downsampler(out_hr_avg)

            #total_loss = mse(out, img_noisy_torch)
            total_loss = mse(out_lr, lr_img_torch)
            total_loss.backward()

            out_lr_np = torch_to_np(out_lr)
            out_hr_np = torch_to_np(out_hr)
            out_hr_avg_np = torch_to_np(out_hr_avg)

            #evaluation with psrn
            psrn_noisy = peak_signal_noise_ratio(lr_img_np, out_lr_np)
            psrn_gt    = peak_signal_noise_ratio(hr_img_np, out_hr_np)
            psrn_gt_sm = peak_signal_noise_ratio(hr_img_np, out_hr_avg_np)

            if  PLOT and (i+ 1) % 1500 == 0:
                print ('Iteration: ', (i+1), ' Loss: ', total_loss.item(), ' PSRN_gt: ', psrn_gt, ' PSNR_gt_sm: ', psrn_gt_sm)
            #print ('Iteration %05d    Loss %f   PSRN_gt: %f PSNR_gt_sm: %f' % (i, total_loss.item(), psrn_gt, psrn_gt_sm), '\r', end='')
            '''
            if  PLOT and i % show_every == 0:
                #out_np = torch_to_np(out)
                plot_image_grid([np.clip(lr_img_np, 0, 1),
                                np.clip(out_lr_np, 0, 1),
                                ], factor=figsize, nrow=2)
                plot_image_grid([np.clip(hr_img_np, 0, 1),
                                np.clip(out_hr_np, 0, 1),
                                ], factor=figsize, nrow=2)
            '''

            # Backtracking
            if i % show_every:
                if psrn_noisy - psrn_noisy_last < -5:
                    print('Falling back to previous checkpoint.')

                    for new_param, net_param in zip(last_net, net.parameters()):
                        net_param.data.copy_(new_param.cuda())

                    return total_loss*0
                else:
                    last_net = [x.detach().cpu() for x in net.parameters()]
                    psrn_noisy_last = psrn_noisy

            i += 1

            return total_loss

        p = get_params(OPT_OVER, net, net_input)
        optimize(OPTIMIZER, p, closure, LR, num_iter)


        # # Show the result
        # out_np = torch_to_np(net(net_input))
        # q = plot_image_grid([np.clip(out_np, 0, 1), lr_img_np], factor=13);

        with torch.no_grad():
            out_hr = net(net_input)
            out_hr_np = torch_to_np(out_hr)
            _, _, H, W = out_hr.shape
            scale = 1/8
            out_lr = F.interpolate(out_hr, size=(int(H*scale), int(W*scale)), mode="bicubic", align_corners=False) 
            out_lr_np = torch_to_np(out_lr)
        
        lpip = compute_lpips(out_hr, hr_img_torch).item()
        psnr = compute_PSNR(hr_img_np, out_hr_np)
        ssim = compute_SSIM(hr_img_np, out_hr_np)
        total_PSNR += psnr
        total_SSIM += ssim
        total_LPIPS += lpip
        total += 1
        end = time.time()
        diptime = end - start
        print(f"    Batch: {batch_idx} PSNR:{psnr}      SSIM:{ssim}     LPIPS:{lpip}  time: {diptime:.2f} seconds")
        # if (batch_idx+ 1) % 5 == 0:
        print(f"TOTAL VALIDATION at {batch_idx}: PSNR:{total_PSNR}     SSIM:{total_SSIM}   LPIPS:{total_LPIPS}    total:{total}")
        print(f"AVG VALIDATION at {batch_idx}: PSNR:{total_PSNR / total}     SSIM:{total_SSIM / total}   LPIPS:{total_LPIPS / total}")