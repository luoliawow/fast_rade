import torch
from scene import Scene
import os
from tqdm import tqdm
from os import makedirs
from gaussian_renderer import render
import torchvision
from utils.general_utils import safe_state
from argparse import ArgumentParser
from arguments import ModelParams, PipelineParams, get_combined_args
from gaussian_renderer import GaussianModel

from pathlib import Path
import os
from PIL import Image
import torch
import torchvision.transforms.functional as tf
from utils.loss_utils import ssim
from lpipsPyTorch import lpips
import json
from tqdm import tqdm
from utils.image_utils import psnr
from argparse import ArgumentParser

device = torch.device("cuda:0")
torch.cuda.set_device(device)

parser = ArgumentParser(description="Testing script parameters")
model = ModelParams(parser, sentinel=True)
pipeline = PipelineParams(parser)
parser.add_argument("--iteration", default=-1, type=int)
parser.add_argument("--skip_train", action="store_true")
parser.add_argument("--skip_test", action="store_true")
parser.add_argument("--quiet", action="store_true")
args = get_combined_args(parser)
args.eval = True

dataset, iteration, pipeline = model.extract(args), args.iteration, pipeline.extract(args)
gts, renders, masks = [], [], []
ssims, psnrs, lpipss = [], [], []

def crop_by_mask(image, mask, roi_expand=10):
    rows, cols = torch.any(mask, dim=0), torch.any(mask, dim=1)

    if not torch.any(rows) or not torch.any(cols): return image

    rmin, rmax = torch.where(rows)[0][[0, -1]]
    cmin, cmax = torch.where(cols)[0][[0, -1]]

    rmin, rmax = max(0, rmin - roi_expand), min(image.shape[1], rmax + roi_expand)
    cmin, cmax = max(0, cmin - roi_expand), min(image.shape[2], cmax + roi_expand)

    return image[:, rmin:rmax, cmin:cmax]


with torch.no_grad():
    gaussians = GaussianModel(dataset.sh_degree)
    scene = Scene(dataset, gaussians, load_iteration=iteration, shuffle=False)

    bg_color = [1,1,1] if dataset.white_background else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    model_path = dataset.model_path
    views = scene.getTestCameras()
    for idx, view in enumerate(tqdm(views, desc="Rendering progress")):
        rendering = render(view, gaussians, pipeline, background, kernel_size=dataset.kernel_size)["render"]
        gt = view.original_image[0:3, :, :]
        gts.append(gt)
        renders.append(rendering)
        masks.append(view.gt_mask)

    for idx in tqdm(range(len(renders)), desc="Metric evaluation progress"):
        ssims.append(ssim(renders[idx], gts[idx]))
        psnrs.append(psnr(renders[idx], gts[idx]))
        lpipss.append(lpips(renders[idx], gts[idx], net_type='vgg'))

    print("  PSNR : {:>12.7f}".format(torch.stack(psnrs).mean(), ".5"))
    print("  SSIM : {:>12.7f}".format(torch.stack(ssims).mean(), ".5"))
    print("  LPIPS: {:>12.7f}".format(torch.stack(lpipss).mean(), ".5"))
    print("")