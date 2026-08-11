import contextlib
import hashlib
import librosa
import numpy as np
import math
from data_processing.feature_extractor import FeatureExtractor
from utils import prepare_input_features
import multiprocessing
import os
from utils import add_noise_to_clean_audio, get_tf_feature, normalize_stft_magnitude, apply_stft_normalization, read_audio

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0' # ⚠️ Important: This line must come before any import tensorflow as tf line.
import tensorflow as tf

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning, module="paramiko")
BASE_SEED = 42
np.random.seed(BASE_SEED)
tf.random.set_seed(BASE_SEED)


class Dataset:
    def __init__(self, clean_filenames, noise_filenames, **config):
        self.clean_filenames = clean_filenames
        self.noise_filenames = noise_filenames
        self.sample_rate = config['fs']
        self.overlap = config['overlap']
        self.window_length = config['windowLength']
        self.audio_max_duration = config['audio_max_duration']
        # Mixing SNR is drawn uniformly from this range for every example. A single
        # fixed value (the old behaviour was always 0 dB) leaves the model untrained
        # for every other noise level it is later evaluated at.
        self.snr_range = config.get('snr_range', (-5.0, 15.0))
        # Silence removal is applied to the training clips but never to a real
        # recording at inference time, so the model never learns what a pause looks
        # like. Set this to False in the config to keep the pauses in the training data.
        self.remove_silence = config.get('remove_silent_frames', True)

    def _sample_noise_filename(self):
        return np.random.choice(self.noise_filenames)

    def _remove_silent_frames(self, audio):
        trimed_audio = []
        indices = librosa.effects.split(audio, hop_length=self.overlap, top_db=20)

        for index in indices:
            trimed_audio.extend(audio[index[0]: index[1]])
        return np.array(trimed_audio)

    # not clear about this function
    def _phase_aware_scaling(self, clean_spectral_magnitude, clean_phase, noise_phase):
        assert clean_phase.shape == noise_phase.shape, "Shapes must match."
        return clean_spectral_magnitude * np.cos(clean_phase - noise_phase)

    def get_noisy_audio(self, *, filename):
        return read_audio(filename, self.sample_rate)

    def _audio_random_crop(self, audio, duration):
        target_length = int(duration * self.sample_rate)
        if len(audio) == 0:
            # Common Voice does contain clips that are silent end to end, and
            # _remove_silent_frames turns those into an empty array.
            raise ValueError("Cannot crop an empty audio clip.")
        if len(audio) < target_length:
            ### Repeat the audio until it's long enough ###
            repeats = math.ceil(target_length / len(audio))
            audio = np.tile(audio, repeats)[:target_length]
        else:
            audio_duration_ms = len(audio)  # Use direct length instead of converting back and forth
            duration_ms = target_length
            idx = np.random.randint(0, audio_duration_ms - duration_ms + 1)  # Add +1 to include the end point
            audio = audio[idx: idx + duration_ms]
        return audio

    def _seed_worker_rng(self, clean_filename):
        """Give every file its own RNG stream.

        multiprocessing.Pool forks the workers after np.random.seed(BASE_SEED) has run
        at import time, so all workers inherit the identical stream and the n-th file
        each worker handles picks the same noise clip, the same crop offset and the same
        SNR. Deriving the seed from the filename keeps runs reproducible while making the
        draws actually independent per example.
        """
        digest = hashlib.sha256(str(clean_filename).encode('utf-8')).digest()
        np.random.seed((BASE_SEED + int.from_bytes(digest[:4], 'big')) % (2 ** 32))

    @staticmethod
    def _reject_if_silent(audio, filename):
        """A clip with no energy at all cannot be mixed or normalized.

        librosa.effects.split does not filter these out: on an all-zero clip the dB
        reference is zero too, so every frame counts as non-silent and the clip survives
        _remove_silent_frames as a block of zeros. It would then be written to the
        records as hundreds of all-zero examples. Common Voice does contain such clips.
        """
        if len(audio) == 0 or not np.any(audio):
            raise ValueError(f"{filename} contains no signal.")

    def parallel_audio_processing(self, clean_filename): # DOES THE ACRUAL PROCESSING
        self._seed_worker_rng(clean_filename)

        clean_audio, _ = read_audio(clean_filename, self.sample_rate)
        self._reject_if_silent(clean_audio, clean_filename)

        # remove silent frame from clean audio
        if self.remove_silence:
            clean_audio = self._remove_silent_frames(clean_audio)
            self._reject_if_silent(clean_audio, clean_filename)

        noise_filename = self._sample_noise_filename()

        # read the noise filename
        noise_audio, sr = read_audio(noise_filename, self.sample_rate)
        self._reject_if_silent(noise_audio, noise_filename)

        # remove silent frame from noise audio
        if self.remove_silence:
            noise_audio = self._remove_silent_frames(noise_audio)
            self._reject_if_silent(noise_audio, noise_filename)

        # sample random fixed-sized snippets of audio
        clean_audio = self._audio_random_crop(clean_audio, duration=self.audio_max_duration)

        # add noise to input image, at an SNR drawn per example
        snr_db = np.random.uniform(self.snr_range[0], self.snr_range[1])
        noisy_input = add_noise_to_clean_audio(clean_audio, noise_audio, SNRdb=snr_db)

        # extract stft features from noisy audio
        noisy_input_fe = FeatureExtractor(noisy_input, windowLength=self.window_length, overlap=self.overlap,
                                          sample_rate=self.sample_rate)
        noisy_spectrogram = noisy_input_fe.get_stft_spectrogram()

        # Or get the phase angle (in radians)
        # noisy_stft_magnitude, noisy_stft_phase = librosa.magphase(noisy_stft_features)
        noisy_stft_phase = np.angle(noisy_spectrogram)

        # get the magnitude of the spectral
        noisy_stft_magnitude = np.abs(noisy_spectrogram)

        # extract stft features from clean audio 
        clean_audio_fe = FeatureExtractor(clean_audio, windowLength=self.window_length, overlap=self.overlap,
                                          sample_rate=self.sample_rate)
        clean_spectrogram = clean_audio_fe.get_stft_spectrogram()
        # clean_spectrogram = cleanAudioFE.get_mel_spectrogram()

        # get the clean phase
        clean_stft_phase = np.angle(clean_spectrogram)

        # get the clean spectral magnitude
        clean_stft_magnitude = np.abs(clean_spectrogram)
        # clean_magnitude = 2 * clean_magnitude / np.sum(scipy.signal.hamming(self.window_length, sym=False))

        clean_stft_magnitude = self._phase_aware_scaling(clean_stft_magnitude, clean_stft_phase, noisy_stft_phase)

        # Per-time-frame standardization. This used to be StandardScaler().fit_transform
        # on a (numFeatures, numFrames) array, which is exactly what the shared helper
        # reproduces; going through utils keeps the inference notebook from drifting away
        # from it, which is what happened before.
        noisy_stft_magnitude, mean, std = normalize_stft_magnitude(noisy_stft_magnitude)
        clean_stft_magnitude = apply_stft_normalization(clean_stft_magnitude, mean, std)

        return noisy_stft_magnitude, clean_stft_magnitude, noisy_stft_phase

    def _safe_audio_processing(self, clean_filename):
        """parallel_audio_processing, but a bad clip skips the file instead of killing the run.

        A single unusable clip (silent end to end, unreadable, or paired with an empty
        noise clip) would otherwise propagate out of Pool.map and abort the whole shard.
        """
        try:
            return self.parallel_audio_processing(clean_filename)
        except Exception as error:  # noqa: BLE001 - one bad file must not stop the dataset build
            print(f"dataset.py-> skipping {clean_filename}: {error}")
            return None

    def create_tf_record(self, *, prefix, subset_size, parallel=True):
        # Create records directory if it doesn't exist #################
        os.makedirs('./records', exist_ok=True)

        # The pool is only created when it is actually used, and the context manager
        # closes and joins the workers instead of leaking them.
        pool_context = multiprocessing.Pool(multiprocessing.cpu_count()) if parallel \
            else contextlib.nullcontext(None)

        with pool_context as p:
            counter = 0

            for i in range(0, len(self.clean_filenames), subset_size):
                # Generate TFRecord filename for this batch
                tfrecord_filename = './records/' + prefix + '_' + str(counter) + '.tfrecords'

                if os.path.isfile(tfrecord_filename): # Skip if file already exists (allows resuming interrupted processing)
                    print(f"Skipping {tfrecord_filename}")
                    counter += 1
                    continue # CONTINUEEE

                clean_filenames_sublist = self.clean_filenames[i:i + subset_size] # Get subset of filenames for this batch
                print(f"dataset.py-> create_tf_record -> Processing files from: {i} to {i + subset_size}")

                if parallel: # EPIC PROCESSING HAPPENS HERE
                    print("dataset.py-> create_tf_record -> Parallel processing is enabled")
                    out = p.map(self._safe_audio_processing, clean_filenames_sublist)
                else:
                    print("dataset.py-> create_tf_record -> Parallel processing is disabled")
                    out = [self._safe_audio_processing(filename) for filename in clean_filenames_sublist]
                # out LIST HAS 3 ELEMENTS IN A TUPLE

                # drop the clips that could not be processed
                out = [o for o in out if o is not None]
                if not out:
                    print(f"dataset.py-> create_tf_record -> No usable clips in this batch, no {tfrecord_filename} written")
                    counter += 1
                    continue

                with tf.io.TFRecordWriter(tfrecord_filename) as writer:
                    self._write_examples(writer, out)

                counter += 1 # 42 tfrecords file each with 33000 examples = We have 42 * 33000 = 13,86,000 examples for training

    def _write_examples(self, writer, out):
        for o in out:
            noisy_stft_magnitude = o[0] # noisy audio, not noise actually
            clean_stft_magnitude = o[1] # clean audio
            noisy_stft_phase = o[2] # noisy audio phase

            # PREPARE THE INPUT FEATURES FOR CNN INPUT
            noisy_stft_mag_features = prepare_input_features(noisy_stft_magnitude, numSegments=8, numFeatures=129) # (129,66) 8 time segments, 129 freq bins

            noisy_stft_mag_features = np.transpose(noisy_stft_mag_features, (2, 0, 1)) # (66,129,8) frequency bins, time context, total windows -> total windows, frequency bins, time context
            clean_stft_magnitude = np.transpose(clean_stft_magnitude, (1, 0)) # (66,129) frequency bins, total windows -> total windows, frequency bins
            noisy_stft_phase = np.transpose(noisy_stft_phase, (1, 0)) # (66,129)

            # cnn model expects noisy_stft_mag_features to be in this format: (total windows, frequency bins, time context, 1)
            noisy_stft_mag_features = np.expand_dims(noisy_stft_mag_features, axis=3) # (66,129,8,1) total windows, frequency bins, time context, channel
            clean_stft_magnitude = np.expand_dims(clean_stft_magnitude, axis=2) # (66,129,1) total windows, frequency bins, channel

            for x_, y_, p_ in zip(noisy_stft_mag_features, clean_stft_magnitude, noisy_stft_phase):
                y_ = np.expand_dims(y_, 2) # (66,129,1) -> (66,129,1,1)
                example = get_tf_feature(x_, y_, p_) # (66,129,8,1) (66,129,1,1) (66,129) getting written to the tfrecord file as bytestrings
                writer.write(example.SerializeToString()) # 66 (129,8,1), 66 (129,1,1), 66 (129,) = per examples
            # 500 subset_size has in total 500 * 66 = 33000 examples
