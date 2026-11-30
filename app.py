"""Browser-based single-image surface-defect demonstration."""
import io
import logging
import os
import threading
import time
import zipfile

import numpy as np
from PIL import Image
import streamlit as st
import torch

from inference import DEFECTS, SETTINGS, checkpoint_paths, predict, preprocess

st.set_page_config(page_title='Surface Defect Segmentation', page_icon='🔍', layout='wide')
# Avoid CPU oversubscription on small cloud instances.
torch.set_num_threads(min(2, os.cpu_count() or 1))


@st.cache_resource
def inference_lock():
    return threading.Lock()


@st.cache_resource(show_spinner='Downloading the three saved model checkpoints…')
def saved_paths():
    key = os.environ.get('WANDB_API_KEY')
    if not key:
        try:
            key = st.secrets.get('WANDB_API_KEY')
        except FileNotFoundError:
            key = None
    if not key:
        raise RuntimeError('Deployment setup required: add WANDB_API_KEY in the app secrets, then rerun.')
    return checkpoint_paths(key)


def png_bytes(image):
    output = io.BytesIO()
    image.save(output, format='PNG')
    return output.getvalue()


def mask_archive(masks):
    output = io.BytesIO()
    with zipfile.ZipFile(output, 'w', zipfile.ZIP_DEFLATED) as archive:
        for c, name in enumerate(DEFECTS):
            archive.writestr(f'{name}.png', png_bytes(Image.fromarray(masks[c] * 255)))
    return output.getvalue()


st.title('Industrial Surface Defect Segmentation')
st.write('Upload a surface strip to view predicted regions for four defect types.')
st.caption('DLGenAI project · Devesh Acharya · 22f3001402')
st.markdown('🔴 **defect_a**　🟢 **defect_b**　🔵 **defect_c**　🟠 **defect_d**')
st.info('Use an image 128 pixels high × 800 pixels wide (H × W), or the same aspect ratio. Predictions run on CPU; the first request also downloads model weights.')
with st.expander('Model and prediction settings'):
    st.write('Saved ensemble: Scratch U-Net 15%, full-resolution MiT-B2 U-Net 50%, full-resolution ResNet34 U-Net 35%.')
    st.write('Uses the notebook’s preprocessing, model-specific TTA, presence gates and connected-component filtering. No training or calibration runs here.')
    st.json({k: SETTINGS[k] for k in ['recipe', 'weights', 'thresholds', 'areas', 'gates', 'use_tta', 'artifacts']})

upload = st.file_uploader('Upload a surface strip', type=['png', 'jpg', 'jpeg', 'bmp', 'tif', 'tiff'])
use_synthetic = st.checkbox('Use a synthetic strip to test that the app runs')
image = None
if upload is not None:
    try:
        image = Image.open(upload)
        image.load()
    except Exception:
        st.error('This file could not be read as an image.')
elif use_synthetic:
    y, x = np.mgrid[:128, :800]
    values = np.clip(135 + 7 * np.sin(x / 18) + 3 * np.cos(y / 8), 0, 255).astype(np.uint8)
    image = Image.fromarray(values)
    st.caption('Procedurally generated test strip; not competition data. Its prediction is not an accuracy assessment.')

if image is not None:
    try:
        gray, _ = preprocess(image)
    except ValueError as error:
        st.error(str(error))
        st.stop()
    st.image(gray, caption='Input at model resolution: 128 high × 800 wide (H × W)', use_container_width=True)
    if st.button('Predict defects', type='primary'):
        lock = inference_lock()
        if not lock.acquire(blocking=False):
            st.warning('Another prediction is running. Please try again shortly.')
        else:
            progress = st.progress(0, text='Preparing saved checkpoints…')
            started = time.perf_counter()
            try:
                paths = saved_paths()
                _, overlay, masks, rows = predict(image, paths, lambda amount, text: progress.progress(amount, text=text))
                st.image(overlay, caption='Predicted defect overlay', use_container_width=True)
                st.dataframe(rows, hide_index=True, use_container_width=True)
                st.caption(f'Completed in {time.perf_counter() - started:.1f} seconds, including any first-request downloads.')
                st.download_button('Download overlay', png_bytes(overlay), 'defect_overlay.png', 'image/png', on_click='ignore')
                st.download_button('Download four binary masks', mask_archive(masks), 'defect_masks.zip', 'application/zip', on_click='ignore')
            except Exception:
                logging.exception('Surface-defect prediction failed')
                st.error('Prediction could not complete. The app owner should check Streamlit logs for checkpoint access, dependencies or memory limits.')
            finally:
                lock.release()
                progress.empty()

st.caption('Research demonstration trained on the course industrial-surface-defect dataset. Colours show model predictions, not verified labels. Uploaded images are not sent to W&B or deliberately saved by this app.')
