import sys
from pathlib import Path

import tensorflow as tf
import numpy as np
from utils import play, revert_features_to_audio

# create_tf_record writes into ./records, not ./data_processing
record_dir = Path(__file__).resolve().parent / 'records'
test_tfrecords_filenames = sorted(record_dir.glob('test_*.tfrecords'))

if not test_tfrecords_filenames:
    sys.exit(f"No test_*.tfrecords found in {record_dir}. Run create_dataset.py first.")

print("Reading:", test_tfrecords_filenames[0])


def tf_record_parser(record):
    keys_to_features = {
        "noise_stft_phase": tf.io.FixedLenFeature((), tf.string, default_value=""),
        'noise_stft_mag_features': tf.io.FixedLenFeature([], tf.string),
        "clean_stft_magnitude": tf.io.FixedLenFeature((), tf.string)
    }

    features = tf.io.parse_single_example(record, keys_to_features)

    noise_stft_mag_features = tf.io.decode_raw(features['noise_stft_mag_features'], tf.float32)
    clean_stft_magnitude = tf.io.decode_raw(features['clean_stft_magnitude'], tf.float32)
    noise_stft_phase = tf.io.decode_raw(features['noise_stft_phase'], tf.float32)

    n_features = 129
    # reshape input and annotation images
    noise_stft_mag_features = tf.reshape(noise_stft_mag_features, (n_features, 8, 1), name="noise_stft_mag_features")
    clean_stft_magnitude = tf.reshape(clean_stft_magnitude, (n_features, 1, 1), name="clean_stft_magnitude")
    noise_stft_phase = tf.reshape(noise_stft_phase, (n_features,), name="noise_stft_phase")

    return noise_stft_mag_features, clean_stft_magnitude, noise_stft_phase


train_dataset = tf.data.TFRecordDataset([str(test_tfrecords_filenames[0])])
train_dataset = train_dataset.map(tf_record_parser)
train_dataset = train_dataset.repeat(1)
train_dataset = train_dataset.batch(1000)
train_dataset = train_dataset.prefetch(buffer_size=tf.data.experimental.AUTOTUNE)

window_length = 256
overlap = 64
sr = 16000

for pred, target, phase in train_dataset:

    print("Min:", np.min(pred), "Max:", np.max(pred))
    print("Min:", np.min(target), "Max:", np.max(target))
    print("Min:", np.min(phase), "Max:", np.max(phase))

    phase = np.transpose(phase.numpy(), (1, 0))
    print("Pred:", pred.shape)
    print("Phase:", phase.shape)
    print("target:", target.shape)
    # the records store already-normalized magnitudes, so no de-normalization here
    audio = revert_features_to_audio(target.numpy(), phase, window_length=window_length, overlap=overlap)
    break

print("Audio length:", len(audio))

try:
    play(audio, sample_rate=sr)
except Exception as error:  # sounddevice needs PortAudio, which headless machines lack
    print(f"Could not play the audio ({error}). The decode itself succeeded.")

# Min: -0.5883574 Max: 10.728247
# Min: -4.8901606 Max: 7.3664904
# Min: -3.1415927 Max: 3.1415927
# Phase: (129, 201)
# target: (201, 129, 1, 1)
# Audio length: 12800
