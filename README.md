# Diabetic Retinopathy Screening (Django + TensorFlow)

This project is a Django web app that evaluates a retina (fundus) image and predicts diabetic retinopathy severity on a five-stage scale:

- No DR
- Mild
- Moderate
- Severe
- Proliferative

It shows the predicted class, confidence score, and a plain-language explanation for the result. It also stores previous predictions in a local SQLite database so users can review their screening history.

> Educational project only. It is not a medical device, and diagnosis should always be confirmed by a qualified eye doctor.

## What it does

- Accepts an uploaded retina image or selects a bundled sample image
- Preprocesses the image and runs a TensorFlow/Keras CNN model
- Returns the predicted stage, probability for each stage, and confidence percentage
- Warns if the image does not look like a real retina photo or if the model is uncertain
- Saves each prediction in a database and displays it on the history page
- Includes a printable one-page report for each analysis

## Requirements

Use Python 3.13 for the cleanest setup. Python 3.14 is not currently compatible with the TensorFlow wheels used by this project.

## Run it

```bash
py -3.13 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python manage.py migrate
python manage.py runserver
```

Open http://127.0.0.1:8000/

The first prediction may take a few seconds while TensorFlow loads the model.

## Project layout

```text
manage.py
requirements.txt
README.md
diabetic_retinopathy/
    settings.py
    urls.py
    wsgi.py
    asgi.py

diab_retina_app/
    __init__.py
    apps.py
    keras_model.h5
    models.py
    process.py
    tests.py
    views.py
    test/
        sample retina images with names like 0 (17).jpeg

templates/
    base.html
    index.html
    history.html
    about.html

static/
    css/
    js/

media/
    uploaded images saved by the app

docs/
    PROJECT_GUIDE.md
```

## Run the tests

```bash
python manage.py test
```

## Train the model on APTOS 2019

Place `aptos2019-blindness-detection.zip` in `data/aptos2019/`, then run:

```bash
python train_model.py
```

The script extracts only the labeled training images, creates a reproducible
stratified train/validation split, and fine-tunes a new classification head
on the existing image feature extractor. It saves the result as
`diab_retina_app/keras_model_aptos2019.h5` and writes validation metrics to
`diab_retina_app/keras_model_aptos2019.metrics.json`. It does not use APTOS's
unlabeled test images or overwrite the original model. After training finishes,
restart the app to load the new model. Use `--epochs`, `--batch-size`, or
`--output` to customize the run.

Training on CPU can take a while. Validation results are only a held-out
project check; this educational model is not clinically validated and must not
be used to diagnose or make treatment decisions.

## Troubleshooting

- **Dependency conflict during install** : use Python 3.13 and the pinned dependency versions in `requirements.txt`.
- **Model fails to load (`could not be deserialized`)** : install the same compatible TensorFlow/`tf_keras` versions from `requirements.txt`.
- **`No module named ...`** : make sure the virtual environment is active and the dependencies installed successfully.
- **Port already in use** : run `python manage.py runserver 8080`.
- **`python` is using 3.14** : create the virtual environment with `py -3.13 -m venv .venv` and activate it before running the app.

## Notes

This app is intentionally designed for learning and demonstration. It is useful for understanding how a retina image classifier works end-to-end, but it is not a substitute for medical testing or professional examination.
