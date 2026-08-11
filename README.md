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
- Controllable SNR mixing, so you can test at 0 dB, -5 dB, and so on
- Training script is Kaggle-ready, including TPU setup and checkpoint upload
- Built in evaluation: SNR, SDR, optional PESQ and STOI, plus waveform and spectrogram comparison plots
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
│   └── urban_sound_8K.py        # noise file lists (folds 1-9 train, fold 10 test)
└── models/                      # saved Keras checkpoints (.h5)
```

---

## How it works

**1. Mix and slice**
Clean speech is loaded at 16 kHz, silent frames are trimmed, and a random 0.8 second crop is taken. A random UrbanSound8K clip is trimmed the same way and added on top at a chosen SNR.

**2. Turn audio into features**
Both the clean and noisy crops go through an STFT with a 256-sample window and a hop of 64. That gives 129 frequency bins per frame. Only the magnitude is used for learning. The clean magnitude is phase-aware scaled, meaning it is multiplied by `cos(clean_phase - noisy_phase)`, so the target stays consistent with the noisy phase that will be used at reconstruction time.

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
pip install tensorflow librosa numpy pandas scikit-learn scipy matplotlib ipython sounddevice
# optional, only needed for perceptual metrics
pip install pesq pystoi
```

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
| `subset_size` | 500 | clean files per TFRecord shard |

Each 0.8 second crop produces about 66 training examples, so a shard of 500 files holds roughly 33,000 examples.

**Step 2: check the records (optional)**

```bash
python test_tf_record.py
```

Decodes one batch, prints the value ranges, rebuilds audio from the stored target and phase, and plays it. If it sounds like clean speech, the pipeline is fine.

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
predictors = prepare_input_features(noise_stft_features, numSegments=8, numFeatures=129)
denoised   = revert_features_to_audio(model.predict(predictors), noisyPhase, mean, std)
```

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
- `calculate_pesq` and `calculate_stoi`, which need the optional `pesq` and `pystoi` packages
- `calculate_all_metrics`, which runs everything and prints a summary
- `plot_audio_comparison` for clean, noisy, and denoised waveforms
- `plot_stft_comparison` for the three spectrograms
- `plot_detailed_stft_analysis` for difference spectrograms plus an SNR-by-frequency curve
