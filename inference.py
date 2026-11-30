"""CPU inference for the exact saved three-member notebook recipe."""
import gc
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage
import torch

ROOT = Path(__file__).resolve().parent
SETTINGS = json.loads((ROOT / 'settings.json').read_text())
DEFECTS = SETTINGS['defects']
COLORS = np.array([[230, 57, 70], [42, 157, 143], [69, 123, 255], [244, 162, 97]], dtype=np.float32)


def preprocess(image):
    image = ImageOps.exif_transpose(image)
    width, height = image.size
    if width * SETTINGS['height'] != height * SETTINGS['width']:
        raise ValueError('Use a surface strip 128 pixels high × 800 pixels wide (H × W), or a proportional size such as 256 high × 1600 wide.')
    gray = image.convert('L')
    if gray.size != (SETTINGS['width'], SETTINGS['height']):
        gray = gray.resize((SETTINGS['width'], SETTINGS['height']), Image.Resampling.BILINEAR)
    values = np.asarray(gray, dtype=np.float32) / 255.0
    # ImageNet and MiT-stem normalisation live inside the trained architectures.
    return gray, torch.from_numpy(values.copy())[None, None]


def filter_components(mask, minimum_area):
    if minimum_area <= 1:
        return np.asarray(mask, dtype=np.uint8)
    labels, count = ndimage.label(mask, structure=ndimage.generate_binary_structure(2, 1))
    if count == 0:
        return np.asarray(mask, dtype=np.uint8)
    sizes = np.bincount(labels.ravel())
    keep = sizes >= minimum_area
    keep[0] = False
    return keep[labels].astype(np.uint8)


def postprocess(probabilities, presence):
    if probabilities.shape != (4, 128, 800) or not np.isfinite(probabilities).all():
        raise ValueError('Invalid probability canvas returned by the ensemble.')
    masks = []
    for c in range(4):
        gate = SETTINGS['gates'][c]
        if gate > 0 and presence is None:
            raise ValueError('The selected recipe needs classification-head predictions.')
        if gate > 0 and presence[c] < gate:
            mask = np.zeros((128, 800), dtype=np.uint8)
        else:
            mask = filter_components(probabilities[c] >= SETTINGS['thresholds'][c], SETTINGS['areas'][c])
        masks.append(mask)
    return np.stack(masks)


def checkpoint_paths(api_key=None):
    """Download pinned, trusted artifacts on the cloud host. Never upload images to W&B."""
    import wandb
    cache = Path(os.environ.get('MODEL_CACHE_DIR', str(ROOT / '.model_cache')))
    cache.mkdir(parents=True, exist_ok=True)
    api = wandb.Api(api_key=api_key, timeout=90)
    paths = {}
    filenames = ['model_inference.pth', 'resnet_inference.pth', 'best_model.pth',
                 'fullres_resnet34_v2_best.pth', 'checkpoint.pth']
    for name, reference in SETTINGS['artifacts'].items():
        artifact = api.artifact(SETTINGS['artifact_root'] + reference)
        folder = Path(artifact.download(root=str(cache / name / reference.split(':')[-1])))
        selected = None
        for filename in filenames + [f'{name}_best.pth']:
            matches = list(folder.rglob(filename))
            if len(matches) > 1:
                raise ValueError(f'Ambiguous checkpoint filename in {name}.')
            if matches:
                selected = matches[0]
                break
        if selected is None:
            matches = list(folder.rglob('*.pth'))
            if len(matches) != 1:
                raise ValueError(f'Expected one deployment checkpoint in {name}.')
            selected = matches[0]
        paths[name] = str(selected)
    return paths


def load_member(name, path):
    from model import build_model
    # These are the owner's pinned project artifacts, never visitor-supplied checkpoints.
    # mmap and assign avoid making a second in-memory copy of the checkpoint tensors.
    checkpoint = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
    config = dict(SETTINGS['profiles'][name])
    config.update(checkpoint.get('config', {}))
    if config['profile'] != SETTINGS['profiles'][name]['profile']:
        raise ValueError(f'{name}: checkpoint architecture does not match the deployment recipe.')
    if list(config.get('defects', DEFECTS)) != DEFECTS:
        raise ValueError(f'{name}: checkpoint class order differs.')
    if int(config.get('height', 128)) != 128 or int(config.get('width', 800)) != 800:
        raise ValueError(f'{name}: checkpoint image dimensions differ.')
    model = build_model(config['profile'])
    model.load_state_dict(checkpoint['model_state_dict'], strict=True, assign=True)
    model.eval()
    del checkpoint
    gc.collect()
    return model, config


@torch.inference_mode()
def member_probabilities(model, config, images):
    def forward(x):
        output = model(x)
        seg, cls = output if isinstance(output, tuple) else (output, None)
        if tuple(seg.shape) != (1, 4, 128, 800):
            raise ValueError('Checkpoint output shape differs from the trained canvas.')
        return torch.sigmoid(seg.float()), None if cls is None else torch.sigmoid(cls.float())
    probs, presence = forward(images)
    count = 1
    if SETTINGS['use_tta']:
        flips = [(-1,)]
        if config.get('tta_vflip', False):
            flips += [(-2,), (-2, -1)]
        for dims in flips:
            view, cls = forward(images.flip(dims))
            probs += view.flip(dims)
            if presence is not None:
                presence += cls
            count += 1
    return probs / count, None if presence is None else presence / count


@torch.inference_mode()
def predict(image, paths, progress=None):
    gray, tensor = preprocess(image)
    mixed = np.zeros((4, 128, 800), dtype=np.float32)
    presence_sum, presence_weight = np.zeros(4, dtype=np.float32), 0.0
    for index, (name, weight) in enumerate(SETTINGS['weights'].items()):
        if progress:
            progress(index / 3, f'Running {name} with saved test-time augmentation…')
        model = None
        try:
            model, config = load_member(name, paths[name])
            probabilities, presence = member_probabilities(model, config, tensor)
            mixed += probabilities[0].numpy() * float(weight)
            if presence is not None:
                presence_sum += presence[0].numpy() * float(weight)
                presence_weight += float(weight)
            del probabilities, presence
        finally:
            del model
            gc.collect()
    presence = presence_sum / presence_weight if presence_weight else None
    masks = postprocess(mixed, presence)
    canvas = np.asarray(gray.convert('RGB'), dtype=np.float32).copy()
    rows = []
    for c, name in enumerate(DEFECTS):
        hit = masks[c].astype(bool)
        canvas[hit] = canvas[hit] * 0.5 + COLORS[c] * 0.5
        rows.append({'Defect': name, 'Detected': bool(hit.any()), 'Mask pixels': int(hit.sum()),
                     'Coverage (%)': round(float(hit.mean()) * 100, 3)})
    if progress:
        progress(1.0, 'Prediction complete')
    return gray, Image.fromarray(canvas.astype(np.uint8)), masks, rows
