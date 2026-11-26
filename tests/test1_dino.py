import torch
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("MacOSX")
import matplotlib.pyplot as plt
from transformers import AutoImageProcessor, AutoModel

device = "mps" if torch.backends.mps.is_available() else "cpu" #mps for mac, else change
name = "facebook/dinov3-vits16-pretrain-lvd1689m"  # small; try vitb16 later

processor = AutoImageProcessor.from_pretrained(name) #loads preprocessing pipeline with processor class image, for later usage
model = AutoModel.from_pretrained(name).to(device).eval() #Holds weights of the model, eval switches off training-only behavior

video = ["/Users/pepe/PycharmProjects/vggt-omega/images/video1/frame_000.jpg", "/Users/pepe/PycharmProjects/vggt-omega/images/video1/frame_001.jpg", "/Users/pepe/PycharmProjects/vggt-omega/images/video1/frame_002.jpg","/Users/pepe/PycharmProjects/vggt-omega/images/video1/frame_002.jpg", "/Users/pepe/PycharmProjects/vggt-omega/images/video1/frame_003.jpg", "/Users/pepe/PycharmProjects/vggt-omega/images/video1/frame_004.jpg", "/Users/pepe/PycharmProjects/vggt-omega/images/video1/frame_005.jpg", "/Users/pepe/PycharmProjects/vggt-omega/images/video1/frame_006.jpg", "/Users/pepe/PycharmProjects/vggt-omega/images/video1/frame_007.jpg"] #load rgb image and convert to rgb
inputs = processor(images=video, size={"height": 4000, "width": 6000}, return_tensors="pt").to(device) #resizes, rescales, normalizes to expected image for our model

with torch.no_grad(): #.no_grad results in no backprop recording
    out = model(**inputs)

h = out.last_hidden_state[0]            # [1 CLS + 4 registers + patches, dim], only selects image
n_prefix = 1 + model.config.num_register_tokens
patches = h[n_prefix:].float().cpu()    # [num_patches, dim]

H, W = inputs["pixel_values"].shape[-2:]
gh, gw = H // model.config.patch_size, W // model.config.patch_size
print("device:", device, "| patch grid:", gh, "x", gw, "| feature dim:", patches.shape[1])

# PCA of patch features -> RGB (to be able to visualize features)
x = patches - patches.mean(0)
_, _, V = torch.pca_lowrank(x, q=3)
rgb = (x @ V[:, :3]).numpy()
rgb = (rgb - rgb.min(0)) / (rgb.max(0) - rgb.min(0) + 1e-8)
rgb = rgb.reshape(gh, gw, 3)

fig, ax = plt.subplots(1, 2, figsize=(10, 5))
ax[0].imshow(img); ax[0].set_title("input"); ax[0].axis("off")
ax[1].imshow(rgb); ax[1].set_title("DINOv3 patch features (PCA)"); ax[1].axis("off")

plt.savefig("dino_pca.png", dpi=150, bbox_inches="tight")  # save before show
plt.show()