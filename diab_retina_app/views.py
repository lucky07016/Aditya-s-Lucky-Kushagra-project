import os
import re
import traceback

from django.core.files.base import ContentFile
from django.http import JsonResponse
from django.shortcuts import render
from django.views.decorators.http import require_POST
from PIL import Image, UnidentifiedImageError

from . import process
from .models import Prediction

MAX_UPLOAD_MB = 10
ALLOWED_TYPES = {'JPEG', 'PNG', 'BMP', 'WEBP', 'TIFF', 'GIF'}


def _list_samples():
    """Sample images in diab_retina_app/test. The first digit in the file name is the true stage."""
    samples = []
    for name in sorted(os.listdir(process.SAMPLES_DIR)):
        m = re.match(r'^([0-4])\b', name)
        if m and name.lower().endswith(('.jpg', '.jpeg', '.png')):
            true_index = int(m.group(1))
            samples.append({
                'name': name,
                'url': f'/static/samples/{name}',
                'true_index': true_index,
                'true_label': process.LABELS[true_index],
            })
    samples.sort(key=lambda s: (s['true_index'], s['name']))
    return samples


def index(request):
    return render(request, 'index.html', {
        'samples': _list_samples(),
        'stages': process.STAGES,
        'max_upload_mb': MAX_UPLOAD_MB,
    })


def about(request):
    return render(request, 'about.html', {'stages': process.STAGES})


def history(request):
    predictions = Prediction.objects.all()[:60]
    return render(request, 'history.html', {
        'predictions': predictions,
        'labels': process.LABELS,
    })


def _error(message, status=400):
    return JsonResponse({'error': message}, status=status)


@require_POST
def predict(request):
    """
    Accepts either
      - an uploaded file in the form field 'image', or
      - 'sample' = file name of one of the bundled sample images.
    Returns the prediction as JSON.
    """
    upload = request.FILES.get('image')
    sample_name = request.POST.get('sample', '')

    try:
        if upload:
            if upload.size > MAX_UPLOAD_MB * 1024 * 1024:
                return _error(f'The file is larger than {MAX_UPLOAD_MB} MB. Choose a smaller image.')
            try:
                pil = Image.open(upload)
                if pil.format not in ALLOWED_TYPES:
                    return _error('Unsupported image type. Use a JPG, PNG, BMP, WEBP or TIFF file.')
                pil.load()
            except (UnidentifiedImageError, OSError):
                return _error('This file could not be read as an image. Choose a JPG or PNG retina photo.')
            source, true_index = 'upload', None
        elif sample_name:
            samples = {s['name']: s for s in _list_samples()}      # whitelist: no path tricks
            if sample_name not in samples:
                return _error('Unknown sample image.')
            pil = Image.open(os.path.join(process.SAMPLES_DIR, sample_name))
            source, true_index = 'sample', samples[sample_name]['true_index']
        else:
            return _error('No image received. Choose or drop a retina photo first.')

        result = process.predict(pil)
    except Exception as exc:                       # show the real reason in the terminal
        traceback.print_exc()
        return _error(f'The model could not process this image ({exc}).', status=500)

    record = Prediction(
        source=source,
        sample_name=sample_name if source == 'sample' else '',
        label_index=result['label_index'],
        label=result['label'],
        confidence=result['confidence'],
        probabilities=result['probabilities'],
        looks_like_fundus=result['looks_like_fundus'],
    )
    if source == 'upload':
        upload.seek(0)
        record.image.save(os.path.basename(upload.name), ContentFile(upload.read()), save=False)
    record.save()

    result['id'] = record.id
    if true_index is not None:
        result['true_label'] = process.LABELS[true_index]
        result['matches_sample_label'] = true_index == result['label_index']
    return JsonResponse(result)
