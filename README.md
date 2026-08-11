# CR-CED Audio Denoiser

A fully convolutional speech denoiser built in TensorFlow/Keras. The model takes noisy speech, works on its STFT magnitude, and predicts the clean magnitude one frequency frame at a time. The noisy phase is reused to rebuild the waveform.

The architecture follows the CR-CED idea (Cascaded Redundant Convolutional Encoder-Decoder): a stack of 1D-style convolutions along the frequency axis, with skip connections that carry early features to later layers so the network keeps the original spectral shape while removing noise.

**Clean speech:** Mozilla Common Voice (English)
**Noise:** UrbanSound8K (all 10 urban noise classes)

---

## Highlights

- End to end pipeline: raw audio to TFRecords to trained model to denoised audio
- Works at 16 kHz, 256-sample Hamming window, 75 percent overlap (hop of 64)
- Input to the network: 129 frequency bins x 8 consecutive time frames
- Output of the network: 129 frequency bins for the current frame
- Randomized SNR mixing during dataset creation, and controllable SNR at test time
- Noise splits are made at UrbanSound8K fold level, so no slice from one recording lands on both sides
- Training script is Kaggle-ready, including TPU setup and checkpoint upload
- Built in evaluation: SNR, SDR, SI-SDR, optional PESQ and STOI, plus waveform and spectrogram comparison plots
- Pretrained checkpoints included in `models/`

---

## Repository structure

```
crced-audio-denoiser/
├── create_dataset.py            # builds train/val/test TFRecords from raw audio
├── cnn-denoiser.ipynb           # model definition + training (Kaggle GPU/TPU)
├── model_test_final.ipynb       # inference on a real file + metrics + plots
├── test_tf_record.py            # sanity check: decode a TFRecord and play the audio
├── utils.py                     # audio IO, noise mixing, feature prep, metrics, plots
├── data_processing/
│   ├── dataset.py               # mixing, silence removal, STFT, TFRecord writing
│   ├── feature_extractor.py     # STFT / inverse STFT wrapper around librosa
│   ├── mozilla_common_voice.py  # clean speech file lists
│   └── urban_sound_8K.py        # noise file lists (folds 1-8 train, fold 9 val, fold 10 test)
└── models/                      # saved Keras checkpoints (.h5)
```

---

## How it works

**1. Mix and slice**
Clean speech is loaded at 16 kHz, silent frames are trimmed, and a random 0.8 second crop is taken. A random UrbanSound8K clip is trimmed the same way and added on top at an SNR drawn uniformly from `snr_range` (default -5 to 15 dB), so the model sees a spread of noise levels rather than only 0 dB. Clips with no signal at all are skipped rather than written out as zeros.

**2. Turn audio into features**
Both the clean and noisy crops go through an STFT with a 256-sample window and a hop of 64. That gives 129 frequency bins per frame. Only the magnitude is used for learning. The clean magnitude is phase-aware scaled, meaning it is multiplied by `cos(clean_phase - noisy_phase)`, so the target stays consistent with the noisy phase that will be used at reconstruction time.

The magnitude is then standardized **per time frame**: one mean and one standard deviation per frame, taken across the 129 frequency bins. `utils.normalize_stft_magnitude` is the single definition of this, used by both the dataset builder and the inference notebook, and the clean target is transformed with the noisy clip's statistics. Inference must undo it with the same per-frame statistics, which is what `revert_features_to_audio(..., cleanMean=mean, cleanStd=std)` does.

**3. Build 8-frame context windows**
Each training example is 8 consecutive noisy frames (shape `129 x 8 x 1`) and the single matching clean frame (shape `129 x 1 x 1`). The noisy phase (shape `129`) is stored too, since inference needs it.

**4. Store as TFRecords**
Everything is serialized into `records/*.tfrecords` so training does not touch raw audio at all.

**5. Predict and reconstruct**
The network predicts a clean magnitude frame. Magnitudes are stacked back into a spectrogram, combined with the saved noisy phase, and passed through an inverse STFT to get audio.

---

## Model architecture

| Item | Value |
|---|---|
| Input shape | `129 x 8 x 1` (frequency bins x time context x channel) |
| Output shape | `129 x 1 x 1` |
| Core block | Conv2D 18 filters `[9,1]` -> Conv2D 30 filters `[5,1]` -> Conv2D 8 filters `[9,1]` |
| Repeats | 6 cascaded blocks, all with ReLU and BatchNorm |
| Skip connections | 2 additive skips from the first two 30-filter layers to the last two |
| Regularization | L2 on conv kernels (set to 0 in the released runs) and SpatialDropout2D of 0.2 before the output |
| Output layer | Conv2D 1 filter, kernel `[129,1]` |
| Loss | Mean squared error |
| Metric | Root mean squared error |
| Optimizer | Adam |

All convolutions use `use_bias=False` because BatchNorm follows them.

---

## Setup

**Requirements**

```bash
pip install -r requirements.txt
```

Optional extras, not needed to build the dataset or train:

```bash
pip install sounddevice     # only for utils.play(), needs PortAudio
pip install pesq pystoi     # only for the perceptual metrics
```

The pipeline runs on NumPy 2 and is verified against TensorFlow 2.21, librosa 0.11, scikit-learn 1.9.

**Expected data layout**

Place the datasets under a `dataset_here/` folder in the repository root:

```
dataset_here/
├── cv-corpus-22.0-delta-2025-06-20/
│   └── en/
│       ├── clips/               # the mp3 files
│       ├── train.csv            # must contain a "path" column
│       ├── validation.csv
│       └── test.csv
└── UrbanSound8K/
    ├── metadata/UrbanSound8K.csv
    ├── audio/fold1 ... fold10
    └── test_noises/             # a few clips you want to test with
```

Note: the Common Voice loader reads comma separated `.csv` files, not the original `.tsv` files. Convert them first, or change the `read_csv` call in `data_processing/mozilla_common_voice.py` to use `sep='\t'`.

Download links:
- Mozilla Common Voice: https://commonvoice.mozilla.org/en/datasets
- UrbanSound8K: https://urbansounddataset.weebly.com/urbansound8k.html

---

## Usage

**Step 1: build the dataset**

```bash
python create_dataset.py
```

This writes `records/train_*.tfrecords`, `records/val_*.tfrecords`, and `records/test_*.tfrecords`. It uses multiprocessing and skips any file that already exists, so an interrupted run can simply be restarted.

Useful knobs inside `create_dataset.py`:

| Setting | Default | Meaning |
|---|---|---|
| `windowLength` | 256 | STFT window size |
| `overlap` | 64 | hop length, 25 percent of the window |
| `fs` | 16000 | sample rate everything is resampled to |
| `audio_max_duration` | 0.8 | crop length in seconds |
| `snr_range` | `(-5.0, 15.0)` | mixing SNR in dB, drawn uniformly per example |
| `remove_silent_frames` | `True` | trim pauses out of the training clips |
| `subset_size` | 500 | clean files per TFRecord shard |
| `num_test_files` | 20 | how many test clips to turn into single-file shards |

Each 0.8 second crop produces one example per STFT frame (201 at the default settings), so a shard of 500 files holds roughly 100,000 examples.

Two of these are worth understanding before a retrain:

- `snr_range` used to be fixed at 0 dB, which left the model untrained for every other noise level it was later evaluated at. The checkpoints in `models/` predate this change and were trained at 0 dB only.
- `remove_silent_frames` trims pauses from the training clips but nothing trims them at inference, so the model has never seen a silent frame while real recordings are full of them. That is a plausible source of artifacts during pauses. Set it to `False` and retrain to test that.

**Step 2: check the records (optional)**

```bash
python test_tf_record.py
```

Decodes one batch from the first `records/test_*.tfrecords` shard, prints the value ranges, rebuilds audio from the stored target and phase, and plays it. If it sounds like clean speech, the pipeline is fine. Playback is optional: without `sounddevice` installed it reports that and still verifies the decode.

**Step 3: train**

Open `cnn-denoiser.ipynb`. It detects whether it is running on Kaggle and points to the right records folder. Training settings used for the released checkpoints:

| Setting | Value |
|---|---|
| Batch size | 2048 |
| Shuffle buffer | 16384 |
| Steps per epoch | 677 |
| Epochs | 100 |
| Learning rate | 0.0014 (Adam, TPU run) |
| Checkpointing | every N epochs through a custom `N_Epoch_Checkpoint` callback |

Set `PREV_MODEL = True` and point `model_path` at a checkpoint to resume training.

**Step 4: denoise and evaluate**

Open `model_test_final.ipynb`. It loads a checkpoint, picks a clean clip and a noise clip, mixes them at a chosen SNR, runs the model, and plays all three versions side by side.

```python
noisyAudio = add_noise_to_clean_audio(cleanAudio, noiseAudio, SNRdb=-5)

# same normalization the training data was built with; mean and std are per time frame
noise_stft_features, mean, std = normalize_stft_magnitude(noise_stft_features)

predictors = prepare_input_features(noise_stft_features, numSegments=8, numFeatures=129)
denoised   = revert_features_to_audio(model.predict(predictors), noisyPhase,
                                      window_length=windowLength, overlap=overlap,
                                      cleanMean=mean, cleanStd=std)
```

Note the signature: `revert_features_to_audio(features, phase, window_length, overlap, cleanMean=None, cleanStd=None)`. Passing the statistics positionally puts them in `window_length` and `overlap` instead, which reconstructs with the wrong hop and skips de-normalization.

---

## Pretrained checkpoints

`models/` holds Keras `.h5` checkpoints named by epoch and validation loss:

| File | Validation loss |
|---|---|
| `model_epoch_04_val_0.1738.h5` | 0.1738 |
| `model_epoch_08_val_0.1543.h5` | 0.1543 |
| `model_epoch_12_val_0.1634.h5` | 0.1634 |
| `model_epoch_16_val_0.1513.h5` | 0.1513 |
| `model_epoch_20_val_0.1450.h5` | 0.1450 (best in this repo) |

Load them with `model.load_weights(path)` after calling `build_model(l2_strength=0.0)`.

---

## Evaluation tools

`utils.py` provides:

- `calculate_snr` and `calculate_sdr`, computed directly in NumPy
- `calculate_si_sdr`, the scale-invariant version. Prefer it for model output: the denoised signal comes back with an arbitrary gain after de-normalization, which plain SDR punishes even when the shape is right
- `calculate_pesq` and `calculate_stoi`, which need the optional `pesq` and `pystoi` packages
- `calculate_all_metrics`, which runs everything and prints a summary
- `align_signals`, used by all of the above, because `istft` can return a slightly different length than the input
- `plot_audio_comparison` for clean, noisy, and denoised waveforms
- `plot_stft_comparison` for the three spectrograms
- `plot_detailed_stft_analysis` for difference spectrograms plus an SNR-by-frequency curve
