"""
Prediction logic for the Diabetic Retinopathy screening app.

Flow:  PIL image -> resize/crop to 224x224 -> normalise -> CNN -> 5 probabilities
"""
import os
import threading

# The model was saved with the older Keras 2 format. Newer TensorFlow ships
# Keras 3, which cannot read it, so we load it with the `tf_keras` package.
os.environ.setdefault('TF_USE_LEGACY_KERAS', '1')

import numpy as np
from PIL import Image, ImageOps

BASE = os.path.dirname(os.path.abspath(__file__))
TRAINED_MODEL_PATH = os.path.join(BASE, 'keras_model_aptos2019.h5')
MODEL_PATH = (
    TRAINED_MODEL_PATH
    if os.path.isfile(TRAINED_MODEL_PATH)
    else os.path.join(BASE, 'keras_model.h5')
)
SAMPLES_DIR = os.path.join(BASE, 'test')
IMAGE_SIZE = (224, 224)
LOW_CONFIDENCE = 60.0   # below this (%), the app tells the user the model is unsure

# Index in the model's output -> information shown to the user.
STAGES = [
    {
        'label': 'No DR',
        'name': 'No diabetic retinopathy',
        'summary': 'No signs of diabetic retinopathy were found in this image.',
        'advice': 'Keep blood sugar, blood pressure and cholesterol under control and '
                  'continue routine yearly eye check-ups.',
    },
    {
        'label': 'Mild',
        'name': 'Mild non-proliferative',
        'summary': 'Early changes: tiny swellings in the retina\'s blood vessels (microaneurysms).',
        'advice': 'Usually no treatment yet. Tighter diabetes control and a repeat eye '
                  'exam within 6 to 12 months are commonly advised.',
    },
    {
        'label': 'Moderate',
        'name': 'Moderate non-proliferative',
        'summary': 'More blood vessels are affected, with possible leaks and small bleeds.',
        'advice': 'An eye specialist (ophthalmologist) review is usually advised, with '
                  'follow-up every few months.',
    },
    {
        'label': 'Severe',
        'name': 'Severe non-proliferative',
        'summary': 'Many blocked vessels, so parts of the retina are short of blood supply. '
                   'High risk of progressing.',
        'advice': 'Prompt referral to an eye specialist is usually advised.',
    },
    {
        'label': 'Proliferative',
        'name': 'Proliferative diabetic retinopathy',
        'summary': 'Advanced stage: fragile new blood vessels grow and can bleed, which may '
                   'cause serious vision loss.',
        'advice': 'Urgent specialist care is needed. Treatment is most effective when done early.',
    },
]
LABELS = [s['label'] for s in STAGES]

_model = None
_lock = threading.Lock()


def get_model():
    """Load the CNN once and reuse it for every request."""
    global _model
    if _model is None:
        with _lock:
            if _model is None:
                import tf_keras as keras
                _model = keras.models.load_model(MODEL_PATH, compile=False)
    return _model


def prepare_image(pil_image):
    """Convert any PIL image to an RGB, 224x224 (centre-cropped) image."""
    image = ImageOps.exif_transpose(pil_image).convert('RGB')
    return ImageOps.fit(image, IMAGE_SIZE, Image.LANCZOS)


def looks_like_fundus(image224):
    """
    Cheap sanity check (not a medical test): a retina photo is a bright, reddish
    disc on a dark background, so the corners are dark and the centre is
    brighter and more red than blue. Returns False for most ordinary photos.
    """
    a = np.asarray(image224).astype(np.float32)
    h, w = a.shape[:2]
    k = h // 8
    corners = np.concatenate([
        a[:k, :k].reshape(-1, 3), a[:k, -k:].reshape(-1, 3),
        a[-k:, :k].reshape(-1, 3), a[-k:, -k:].reshape(-1, 3),
    ])
    centre = a[h // 4: 3 * h // 4, w // 4: 3 * w // 4].reshape(-1, 3)
    corner_brightness = corners.mean()
    centre_brightness = centre.mean()
    red_over_blue = centre[:, 0].mean() > centre[:, 2].mean()
    return bool(corner_brightness < 45 and centre_brightness > corner_brightness + 15
                and red_over_blue)


def predict(pil_image):
    """Run the model on a PIL image and return a plain dict (JSON friendly)."""
    image = prepare_image(pil_image)
    arr = np.asarray(image).astype(np.float32)
    batch = np.expand_dims(arr / 127.0 - 1.0, axis=0)          # shape (1, 224, 224, 3)

    probs = get_model().predict(batch, verbose=0)[0]
    probs = [float(p) * 100 for p in probs]
    top = int(np.argmax(probs))

    ranked = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)
    stage = STAGES[top]
    return {
        'label_index': top,
        'label': stage['label'],
        'name': stage['name'],
        'summary': stage['summary'],
        'advice': stage['advice'],
        'confidence': round(probs[top], 1),
        'probabilities': [round(p, 1) for p in probs],
        'labels': LABELS,
        'second_label': LABELS[ranked[1]],
        'second_confidence': round(probs[ranked[1]], 1),
        'low_confidence': probs[top] < LOW_CONFIDENCE,
        'looks_like_fundus': looks_like_fundus(image),
    }
