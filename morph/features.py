import torch, torch.nn.functional as F
from PIL import Image
from transformers import AutoImageProcessor, AutoModel

# FOR MAC USE mps, FOR CLUSTER USE cuda

def load(model_name, device):
    model = AutoModel.from_pretrained(model_name).to(device).eval()
    processor = AutoImageProcessor.from_pretrained(model_name)
    return model, processor

def preproc(input_paths, processor, h, w, patch, device):
    # snap target size to a multiple of the patch size
    h, w = round(h / patch) * patch, round(w / patch) * patch
    imgs = [Image.open(p).convert("RGB") for p in input_paths]
    return processor(
        images=imgs,
        size={"height": h, "width": w},
        do_center_crop=False,          # keep full field of view
        return_tensors="pt",
    )["pixel_values"].to(device)       # (B, 3, h, w)

@torch.no_grad()
def get_feats(model, img, normalize=True):
    """img: (B,3,H,W), any H, W. Returns (B, C, H//p, W//p)."""
    cfg = model.config
    p = cfg.patch_size
    n_reg = getattr(cfg, "num_register_tokens", 0)

    # crop to a multiple of the patch size (no-op if preproc already snapped)
    H, W = img.shape[-2] // p * p, img.shape[-1] // p * p
    img = img[..., :H, :W]
    h, w = H // p, W // p

    tokens = model(pixel_values=img).last_hidden_state   # (B, 1+n_reg+N, C)
    patches = tokens[:, 1 + n_reg:]                       # drop CLS + registers
    assert patches.shape[1] == h * w, (patches.shape, h, w)

    f = patches.transpose(1, 2).reshape(img.shape[0], -1, h, w)
    return F.normalize(f, dim=1) if normalize else f