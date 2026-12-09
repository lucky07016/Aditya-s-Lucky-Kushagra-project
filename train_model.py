"""Fine-tune the project's retinal classifier on the APTOS 2019 training set."""
import argparse
import csv
import json
import os
import random
import re
import shutil
import zipfile
from collections import Counter

os.environ.setdefault('TF_USE_LEGACY_KERAS', '1')

import numpy as np
import tensorflow as tf
import tf_keras as keras


ROOT = os.path.dirname(os.path.abspath(__file__))
ARCHIVE = os.path.join(ROOT, 'data', 'aptos2019', 'aptos2019-blindness-detection.zip')
EXTRACT_DIR = os.path.join(ROOT, 'data', 'aptos2019', 'train_images')
INITIAL_MODEL = os.path.join(ROOT, 'diab_retina_app', 'keras_model.h5')
OUTPUT_MODEL = os.path.join(ROOT, 'diab_retina_app', 'keras_model_aptos2019.h5')
IMAGE_SIZE = 224
CLASS_COUNT = 5


def load_records(archive_path):
    with zipfile.ZipFile(archive_path) as archive:
        with archive.open('train.csv') as csv_file:
            rows = list(csv.DictReader(line.decode('utf-8') for line in csv_file))

        records = []
        for row in rows:
            image_id = row['id_code']
            label = int(row['diagnosis'])
            if not re.fullmatch(r'[A-Za-z0-9_-]+', image_id) or label not in range(CLASS_COUNT):
                raise ValueError(f'Invalid training record: {row!r}')
            member = f'train_images/{image_id}.png'
            try:
                info = archive.getinfo(member)
            except KeyError as exc:
                raise ValueError(f'Missing training image in archive: {member}') from exc

            target = os.path.join(EXTRACT_DIR, f'{image_id}.png')
            os.makedirs(EXTRACT_DIR, exist_ok=True)
            if not os.path.isfile(target) or os.path.getsize(target) != info.file_size:
                with archive.open(info) as source, open(target, 'wb') as destination:
                    shutil.copyfileobj(source, destination)
            records.append((target, label))

    counts = Counter(label for _, label in records)
    if set(counts) != set(range(CLASS_COUNT)):
        raise ValueError(f'Expected all five labels in train.csv; found {dict(counts)}')
    return records, counts


def stratified_split(records, validation_fraction, seed):
    rng = random.Random(seed)
    by_label = {label: [] for label in range(CLASS_COUNT)}
    for path, label in records:
        by_label[label].append((path, label))

    training, validation = [], []
    for label, items in by_label.items():
        rng.shuffle(items)
        validation_count = max(1, round(len(items) * validation_fraction))
        if validation_count >= len(items):
            raise ValueError(f'Not enough class {label} examples for the requested split')
        validation.extend(items[:validation_count])
        training.extend(items[validation_count:])
    rng.shuffle(training)
    rng.shuffle(validation)
    return training, validation


def make_dataset(records, class_weights, batch_size, shuffle, seed):
    paths = [path for path, _ in records]
    labels = [label for _, label in records]
    weights = [class_weights[label] for label in labels]
    dataset = tf.data.Dataset.from_tensor_slices((paths, labels, weights))
    if shuffle:
        dataset = dataset.shuffle(len(records), seed=seed, reshuffle_each_iteration=True)

    def decode(path, label, sample_weight):
        image = tf.io.decode_png(tf.io.read_file(path), channels=3)
        shape = tf.shape(image)
        scale = tf.maximum(
            IMAGE_SIZE / tf.cast(shape[0], tf.float32),
            IMAGE_SIZE / tf.cast(shape[1], tf.float32),
        )
        resized_shape = tf.cast(tf.math.ceil(tf.cast(shape[:2], tf.float32) * scale), tf.int32)
        image = tf.image.resize(image, resized_shape, method='lanczos3')
        offset = (resized_shape - IMAGE_SIZE) // 2
        image = tf.image.crop_to_bounding_box(
            image, offset[0], offset[1], IMAGE_SIZE, IMAGE_SIZE
        )
        image = tf.cast(image, tf.float32) / 127.0 - 1.0
        return image, label, sample_weight

    return (
        dataset
        .map(decode, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )


def build_model():
    original = keras.models.load_model(INITIAL_MODEL, compile=False)
    if original.input_shape[1:] != (IMAGE_SIZE, IMAGE_SIZE, 3):
        raise ValueError(f'Unexpected model input shape: {original.input_shape}')
    feature_extractor = original.layers[0]
    feature_extractor.trainable = False

    inputs = keras.Input(shape=(IMAGE_SIZE, IMAGE_SIZE, 3))
    features = feature_extractor(inputs, training=False)
    features = keras.layers.Dense(128, activation='relu')(features)
    features = keras.layers.Dropout(0.35)(features)
    outputs = keras.layers.Dense(CLASS_COUNT, activation='softmax')(features)
    model = keras.Model(inputs, outputs)
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss=keras.losses.SparseCategoricalCrossentropy(),
        metrics=[keras.metrics.SparseCategoricalAccuracy(name='accuracy')],
    )
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', default=ARCHIVE, help='Path to the APTOS ZIP archive')
    parser.add_argument('--output', default=OUTPUT_MODEL, help='Path for the trained Keras model')
    parser.add_argument('--epochs', type=int, default=12)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--validation-fraction', type=float, default=0.2)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1:
        parser.error('--epochs and --batch-size must be positive')
    if not 0 < args.validation_fraction < 1:
        parser.error('--validation-fraction must be between 0 and 1')
    if not os.path.isfile(args.archive):
        parser.error(f'Dataset archive not found: {args.archive}')
    if not os.path.isfile(INITIAL_MODEL):
        parser.error(f'Initial model not found: {INITIAL_MODEL}')

    tf.keras.utils.set_random_seed(args.seed)
    records, counts = load_records(args.archive)
    training, validation = stratified_split(records, args.validation_fraction, args.seed)
    class_weights = {
        label: len(training) / (CLASS_COUNT * sum(y == label for _, y in training))
        for label in range(CLASS_COUNT)
    }
    print(f'Total images: {len(records)}; class counts: {dict(sorted(counts.items()))}')
    print(f'Training: {len(training)}; validation: {len(validation)}')
    print(f'TensorFlow devices: {tf.config.list_physical_devices()}')

    train_ds = make_dataset(training, class_weights, args.batch_size, True, args.seed)
    validation_ds = make_dataset(validation, class_weights, args.batch_size, False, args.seed)
    model = build_model()
    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor='val_loss', patience=3, restore_best_weights=True, verbose=1
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor='val_loss', factor=0.5, patience=1, min_lr=1e-6, verbose=1
        ),
    ]
    history = model.fit(
        train_ds,
        validation_data=validation_ds,
        epochs=args.epochs,
        callbacks=callbacks,
        verbose=2,
    )

    validation_images = validation_ds.map(lambda image, label, weight: (image, label))
    probabilities = model.predict(validation_images, verbose=0)
    actual = np.asarray([label for _, label in validation])
    predicted = probabilities.argmax(axis=1)
    confusion = tf.math.confusion_matrix(actual, predicted, num_classes=CLASS_COUNT).numpy()
    recalls = [
        float(confusion[label, label] / confusion[label].sum())
        if confusion[label].sum() else 0.0
        for label in range(CLASS_COUNT)
    ]
    accuracy = float((actual == predicted).mean())

    output_path = os.path.abspath(args.output)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    temporary_path = output_path + '.tmp.h5'
    try:
        model.save(temporary_path, include_optimizer=False)
        saved_model = keras.models.load_model(temporary_path, compile=False)
        if saved_model.input_shape[1:] != (IMAGE_SIZE, IMAGE_SIZE, 3):
            raise ValueError('Saved model failed input shape verification')
        if saved_model.output_shape[-1] != CLASS_COUNT:
            raise ValueError('Saved model failed five-class output verification')
        os.replace(temporary_path, output_path)
    finally:
        if os.path.exists(temporary_path):
            os.remove(temporary_path)

    report = {
        'dataset': 'APTOS 2019',
        'seed': args.seed,
        'training_images': len(training),
        'validation_images': len(validation),
        'class_counts': {str(key): value for key, value in sorted(counts.items())},
        'validation_accuracy': accuracy,
        'validation_recall_by_class': recalls,
        'confusion_matrix': confusion.tolist(),
        'epochs_completed': len(history.history['loss']),
        'model_path': output_path,
    }
    metrics_path = os.path.splitext(output_path)[0] + '.metrics.json'
    with open(metrics_path, 'w', encoding='utf-8') as metrics_file:
        json.dump(report, metrics_file, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
