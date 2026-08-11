import numpy as np
import pickle
import librosa
import tensorflow as tf
import matplotlib.pyplot as plt
from scipy.signal.windows import hamming
from data_processing.feature_extractor import FeatureExtractor


def inverse_stft_transform(stft_features, window_length, overlap):
    # The analysis window in FeatureExtractor is a periodic Hamming window, so the
    # synthesis window has to match it. librosa.istft defaults to 'hann', which would
    # silently reconstruct with the wrong window.
    return librosa.istft(stft_features, win_length=window_length, hop_length=overlap,
                         window=hamming(window_length, sym=False), center=True)


def revert_features_to_audio(features, phase, window_length, overlap, cleanMean=None, cleanStd=None):
    features = np.squeeze(features)  # (numFrames, numFeatures)

    # scale the outputs back to the original range
    if cleanMean is not None and cleanStd is not None:
        # `0.0` is a legitimate mean, so this must be an explicit None check.
        cleanMean = np.asarray(cleanMean)
        cleanStd = np.asarray(cleanStd)
        # normalize_stft_magnitude returns one statistic per time frame, so add a
        # trailing axis to broadcast across the frequency bins of (numFrames, numFeatures).
        if cleanMean.ndim == 1:
            cleanMean = cleanMean[:, np.newaxis]
        if cleanStd.ndim == 1:
            cleanStd = cleanStd[:, np.newaxis]
        features = cleanStd * features + cleanMean

    phase = np.transpose(phase, (1, 0))
    features = features * np.exp(1j * phase)  # that fixes the abs() ope previously done

    features = np.transpose(features, (1, 0))
    return inverse_stft_transform(features, window_length=window_length, overlap=overlap)


def normalize_stft_magnitude(stft_magnitude):
    """Standardize a (numFeatures, numFrames) magnitude spectrogram frame by frame.

    This is the single definition of the normalization used by the whole project. It
    reproduces what `sklearn.preprocessing.StandardScaler` does to an array of shape
    (numFeatures, numFrames): columns are treated as features, so one mean and one std
    are computed per time frame, across the frequency bins.

    Returns (normalized_magnitude, mean, std), where mean and std have shape
    (numFrames,) and can be fed straight back into `revert_features_to_audio` or reused
    on a second spectrogram via `apply_stft_normalization`.
    """
    mean = np.mean(stft_magnitude, axis=0)
    std = np.std(stft_magnitude, axis=0)  # population std, matching StandardScaler
    # StandardScaler maps a zero scale to 1.0 rather than dividing by zero.
    std = np.where(std < 10 * np.finfo(np.asarray(std).dtype).eps, 1.0, std)
    return (stft_magnitude - mean) / std, mean, std


def apply_stft_normalization(stft_magnitude, mean, std):
    """Apply statistics returned by `normalize_stft_magnitude` to another spectrogram."""
    return (stft_magnitude - mean) / std


def play(audio, sample_rate):
    # ipd.display(ipd.Audio(data=audio, rate=sample_rate))  # load a local WAV file
    # Imported lazily: sounddevice needs PortAudio, which is not present on headless
    # machines (Kaggle, CI). Dataset creation must not depend on it.
    import sounddevice as sd
    sd.play(audio, sample_rate, blocking=True)


def add_noise_to_clean_audio(clean_audio, noise_signal, SNRdb=0): # 0 means signal and noise power are equal
    """Mix noise into clean speech at the requested SNR.

    This is the only mixing implementation in the project; data_processing/dataset.py
    calls it too, so the training and inference paths cannot drift apart.
    """
    # Guard clauses: an empty clip would make the duplication loop below run forever
    # (doubling an empty array leaves it empty) or divide by a zero power.
    if len(clean_audio) == 0:
        raise ValueError("clean_audio is empty, nothing to mix noise into.")
    if len(noise_signal) == 0:
        raise ValueError("noise_signal is empty, cannot build a noise segment.")

    if len(clean_audio) >= len(noise_signal):
        # print("The noisy signal is smaller than the clean audio input. Duplicating the noise.")
        while len(clean_audio) >= len(noise_signal):
            noise_signal = np.append(noise_signal, noise_signal)

    ## Extract a noise segment from a random location in the noise file
    ind = np.random.randint(0, noise_signal.size - clean_audio.size)

    noiseSegment = noise_signal[ind: ind + clean_audio.size]

    speech_power = np.sum(clean_audio ** 2)
    noise_power = np.sum(noiseSegment ** 2)
    if noise_power == 0:
        raise ValueError("The sampled noise segment is all zeros, cannot scale it to a target SNR.")
    # noisyAudio = clean_audio + np.sqrt(speech_power / noise_power) * noiseSegment
    calculated_noise_power = speech_power/(10**(SNRdb/10)) # CONTROL THE SNR FROM HERE
    noisyAudio = clean_audio + np.sqrt(calculated_noise_power / noise_power) * noiseSegment
    return noisyAudio


def read_audio(filepath, sample_rate, normalize=True):
    audio, sr = librosa.load(filepath, sr=sample_rate)
    if normalize:
        max_val = np.max(np.abs(audio))
        if max_val > 0:  # Add this check
            div_fac = 1 / max_val / 3.0
            audio = audio * div_fac
    return audio, sr


def prepare_input_features(stft_features, numSegments, numFeatures): # 129*66, 8, 129
    noisySTFT = np.concatenate([stft_features[:, 0:numSegments - 1], stft_features], axis=1) #  129*66 -> 129*73
    stftSegments = np.zeros((numFeatures, numSegments, noisySTFT.shape[1] - numSegments + 1)) # 129*8*66 size er 3D np array banalam

    for index in range(noisySTFT.shape[1] - numSegments + 1): # 73 - 8 + 1 = 66 times iterate
        stftSegments[:, :, index] = noisySTFT[:, index:index + numSegments] # 2D(129*73) array er 129*8 segment stack kore 3D array er 129*8*66 banacchi
    return stftSegments


def _bytes_feature(value):
    """Returns a bytes_list from a string / byte."""
    if isinstance(value, type(tf.constant(0))):
        value = value.numpy()  # BytesList won't unpack a string from an EagerTensor.
    return tf.train.Feature(bytes_list=tf.train.BytesList(value=[value]))


def _float_feature(value):
    """Returns a float_list from a float / double."""
    return tf.train.Feature(float_list=tf.train.FloatList(value=[value]))


def _int64_feature(value):
    """Returns an int64_list from a bool / enum / int / uint."""
    return tf.train.Feature(int64_list=tf.train.Int64List(value=[value]))


def get_tf_feature(noise_stft_mag_features, clean_stft_magnitude, noise_stft_phase):
    # .tobytes(), not .tostring(): the latter was removed in NumPy 2.0.
    noise_stft_mag_features = noise_stft_mag_features.astype(np.float32).tobytes() # (66,129,8,1) -> bytestring
    clean_stft_magnitude = clean_stft_magnitude.astype(np.float32).tobytes() # (66,129,1,1) -> bytestring
    noise_stft_phase = noise_stft_phase.astype(np.float32).tobytes() # (66,129) -> bytestring

    example = tf.train.Example(features=tf.train.Features(feature={
        'noise_stft_phase': _bytes_feature(noise_stft_phase),
        'noise_stft_mag_features': _bytes_feature(noise_stft_mag_features),
        'clean_stft_magnitude': _bytes_feature(clean_stft_magnitude)}))
    return example # tf.train.Example object, which is a protocol buffer containing the serialized features.
    # 'noise_stft_phase': A tf.train.Feature with a bytes_list containing the serialized noise_stft_phase array (shape (66, 129)).
    # 'noise_stft_mag_features': A tf.train.Feature with a bytes_list containing the serialized noise_stft_mag_features array (shape (66, 129, 8, 1)).
    # 'clean_stft_magnitude': A tf.train.Feature with a bytes_list containing the serialized clean_stft_magnitude array (shape (66, 129, 1, 1)).
    # Purpose: The returned tf.train.Example is ready to be written to a TFRecord file, which is an efficient binary format for storing large datasets for TensorFlow model training.

######################################################### METRICS #########################################################

def align_signals(clean_signal, estimated_signal):
    """Trim two signals to a common length.

    istft does not always return exactly as many samples as went in, so the denoised
    output can be a few samples longer or shorter than the reference. Without this the
    metrics either raise a broadcast error or compare misaligned tails.
    """
    n = min(len(clean_signal), len(estimated_signal))
    return np.asarray(clean_signal)[:n], np.asarray(estimated_signal)[:n]


def calculate_snr(clean_signal, noisy_signal):
    """Calculate Signal-to-Noise Ratio (SNR) in dB"""
    clean_signal, noisy_signal = align_signals(clean_signal, noisy_signal)
    noise = noisy_signal - clean_signal
    signal_power = np.sum(clean_signal ** 2)
    noise_power = np.sum(noise ** 2)
    snr = 10 * np.log10(signal_power / (noise_power + 1e-10))
    return snr

def calculate_pesq(clean_signal, noisy_signal, sample_rate):
    """Calculate PESQ score"""
    try:
        from pesq import pesq
        clean_signal, noisy_signal = align_signals(clean_signal, noisy_signal)
        # PESQ expects signals between -1 and 1
        clean_peak = np.max(np.abs(clean_signal))
        noisy_peak = np.max(np.abs(noisy_signal))
        if clean_peak == 0 or noisy_peak == 0:
            print("PESQ needs two non-silent signals.")
            return None
        clean_norm = clean_signal / clean_peak
        noisy_norm = noisy_signal / noisy_peak
        score = pesq(sample_rate, clean_norm, noisy_norm, 'nb')
        return score
    except ImportError:
        print("PESQ calculation requires the 'pesq' package. Please install it.")
        return None

def calculate_stoi(clean_signal, noisy_signal, sample_rate):
    """Calculate STOI score"""
    try:
        from pystoi import stoi
        clean_signal, noisy_signal = align_signals(clean_signal, noisy_signal)
        score = stoi(clean_signal, noisy_signal, sample_rate, extended=False)
        return score
    except ImportError:
        print("STOI calculation requires the 'pystoi' package. Please install it.")
        return None

def calculate_sdr(clean_signal, noisy_signal): # eta ei case e same, since amra kono distiortion add kortesi na
    """Calculate Signal-to-Distortion Ratio (SDR) in dB.

    Scale sensitive: a denoised signal that is perfectly shaped but louder or quieter
    than the reference scores badly. Prefer calculate_si_sdr for model output.
    """
    clean_signal, noisy_signal = align_signals(clean_signal, noisy_signal)
    numerator = np.sum(clean_signal ** 2)
    denominator = np.sum((clean_signal - noisy_signal) ** 2)
    sdr = 10 * np.log10(numerator / (denominator + 1e-10))
    return sdr

def calculate_si_sdr(clean_signal, estimated_signal):
    """Calculate Scale-Invariant Signal-to-Distortion Ratio (SI-SDR) in dB.

    The denoised output comes back with an arbitrary gain after de-normalization, so
    the projection onto the reference is taken first and only the residual is counted
    as distortion. That makes the score independent of overall level.
    """
    clean_signal, estimated_signal = align_signals(clean_signal, estimated_signal)
    # remove any DC offset before projecting
    clean_signal = clean_signal - np.mean(clean_signal)
    estimated_signal = estimated_signal - np.mean(estimated_signal)

    reference_energy = np.sum(clean_signal ** 2)
    if reference_energy == 0:
        return float('nan')

    scale = np.sum(estimated_signal * clean_signal) / reference_energy
    projection = scale * clean_signal
    residual = estimated_signal - projection

    signal_energy = np.sum(projection ** 2)
    residual_energy = np.sum(residual ** 2)
    # The floor is relative, not a fixed 1e-10. Scaling the estimate multiplies both
    # energies by the same factor, so a relative floor keeps the ratio invariant; a
    # constant one would make a near-perfect estimate score differently at different
    # volumes, which is the exact thing this metric exists to avoid.
    floor = np.finfo(np.float64).eps * signal_energy
    if signal_energy == 0:
        return float('-inf')
    return 10 * np.log10(signal_energy / (residual_energy + floor))

def calculate_all_metrics(clean_signal, noisy_signal, sample_rate):
    """Calculate all audio quality metrics"""
    metrics = {}

    # Calculate SNR
    metrics['SNR'] = calculate_snr(clean_signal, noisy_signal)

    # Calculate PESQ
    metrics['PESQ'] = calculate_pesq(clean_signal, noisy_signal, sample_rate)

    # Calculate STOI
    metrics['STOI'] = calculate_stoi(clean_signal, noisy_signal, sample_rate)

    # Calculate SDR and its scale-invariant counterpart
    metrics['SDR'] = calculate_sdr(clean_signal, noisy_signal)
    metrics['SI-SDR'] = calculate_si_sdr(clean_signal, noisy_signal)

    # Print results
    print("\nAudio Quality Metrics:")
    print(f"SNR: {metrics['SNR']:.2f} dB")
    if metrics['PESQ'] is not None:
        print(f"PESQ: {metrics['PESQ']:.2f}")
    if metrics['STOI'] is not None:
        print(f"STOI: {metrics['STOI']:.2f}")
    print(f"SDR: {metrics['SDR']:.2f} dB")
    print(f"SI-SDR: {metrics['SI-SDR']:.2f} dB")
    return metrics



######################################################### PLOTTING #########################################################

def plot_audio_comparison(clean_audio, noisy_audio, denoised_audio):
    f, (ax1, ax2, ax3) = plt.subplots(3, 1, sharey=True, figsize=(12, 8))

    ax1.plot(clean_audio, color='green', linewidth=1.5)
    ax1.set_title("Clean Audio", fontsize=12)
    ax1.grid(True, alpha=0.3)

    ax2.plot(noisy_audio, color='red', linewidth=1.5)
    ax2.set_title("Noisy Audio", fontsize=12)
    ax2.grid(True, alpha=0.3)

    ax3.plot(denoised_audio, color='blue', linewidth=1.5)
    ax3.set_title("Denoised Audio", fontsize=12)
    ax3.grid(True, alpha=0.3)

    plt.tight_layout()
    return f


def plot_stft_comparison(clean_audio, noisy_audio, denoised_audio, sample_rate, window_length, overlap): # Plot STFT spectrograms of clean, noisy, and denoised audio
    """
    Plot STFT spectrograms for clean, noisy, and denoised audio side by side
    """
    # Create feature extractors for each audio
    clean_fe = FeatureExtractor(clean_audio, windowLength=window_length, overlap=overlap, sample_rate=sample_rate)
    noisy_fe = FeatureExtractor(noisy_audio, windowLength=window_length, overlap=overlap, sample_rate=sample_rate)
    denoised_fe = FeatureExtractor(denoised_audio, windowLength=window_length, overlap=overlap, sample_rate=sample_rate)
    
    # Get STFT spectrograms
    clean_stft = clean_fe.get_stft_spectrogram()
    noisy_stft = noisy_fe.get_stft_spectrogram()
    denoised_stft = denoised_fe.get_stft_spectrogram()
    
    # Convert to magnitude (dB scale for better visualization)
    clean_magnitude_db = librosa.amplitude_to_db(np.abs(clean_stft), ref=np.max)
    noisy_magnitude_db = librosa.amplitude_to_db(np.abs(noisy_stft), ref=np.max)
    denoised_magnitude_db = librosa.amplitude_to_db(np.abs(denoised_stft), ref=np.max)
    
    # Create the plot
    fig, axes = plt.subplots(3, 1, figsize=(15, 12))
    
    # Plot Clean Audio STFT
    img1 = librosa.display.specshow(clean_magnitude_db, 
                                   y_axis='hz', x_axis='time', 
                                   sr=sample_rate, hop_length=overlap,
                                   ax=axes[0], cmap='viridis')
    axes[0].set_title('Clean Audio STFT Spectrogram', fontsize=14, fontweight='bold')
    axes[0].set_ylabel('Frequency (Hz)', fontsize=12)
    fig.colorbar(img1, ax=axes[0], format='%+2.0f dB')
    
    # Plot Noisy Audio STFT
    img2 = librosa.display.specshow(noisy_magnitude_db, 
                                   y_axis='hz', x_axis='time', 
                                   sr=sample_rate, hop_length=overlap,
                                   ax=axes[1], cmap='viridis')
    axes[1].set_title('Noisy Audio STFT Spectrogram', fontsize=14, fontweight='bold')
    axes[1].set_ylabel('Frequency (Hz)', fontsize=12)
    fig.colorbar(img2, ax=axes[1], format='%+2.0f dB')
    
    # Plot Denoised Audio STFT
    img3 = librosa.display.specshow(denoised_magnitude_db, 
                                   y_axis='hz', x_axis='time', 
                                   sr=sample_rate, hop_length=overlap,
                                   ax=axes[2], cmap='viridis')
    axes[2].set_title('Denoised Audio STFT Spectrogram', fontsize=14, fontweight='bold')
    axes[2].set_ylabel('Frequency (Hz)', fontsize=12)
    axes[2].set_xlabel('Time (s)', fontsize=12)
    fig.colorbar(img3, ax=axes[2], format='%+2.0f dB')
    
    plt.tight_layout()
    plt.show()
    
    # Print some statistics
    print(f"Clean Audio STFT shape: {clean_stft.shape}")
    print(f"Noisy Audio STFT shape: {noisy_stft.shape}")
    print(f"Denoised Audio STFT shape: {denoised_stft.shape}")
    print(f"Sample Rate: {sample_rate} Hz")
    print(f"Window Length: {window_length} samples")
    print(f"Hop Length (Overlap): {overlap} samples")


def plot_detailed_stft_analysis(clean_audio, noisy_audio, denoised_audio, sample_rate, window_length, overlap): # Additional STFT visualization with difference plots
    """
    Plot detailed STFT analysis including difference spectrograms
    """
    # The difference spectrograms below subtract these arrays element by element, so the
    # three signals must produce the same number of STFT frames.
    n = min(len(clean_audio), len(noisy_audio), len(denoised_audio))
    clean_audio, noisy_audio, denoised_audio = clean_audio[:n], noisy_audio[:n], denoised_audio[:n]

    # Create feature extractors
    clean_fe = FeatureExtractor(clean_audio, windowLength=window_length, overlap=overlap, sample_rate=sample_rate)
    noisy_fe = FeatureExtractor(noisy_audio, windowLength=window_length, overlap=overlap, sample_rate=sample_rate)
    denoised_fe = FeatureExtractor(denoised_audio, windowLength=window_length, overlap=overlap, sample_rate=sample_rate)
    
    # Get STFT spectrograms
    clean_stft = clean_fe.get_stft_spectrogram()
    noisy_stft = noisy_fe.get_stft_spectrogram()
    denoised_stft = denoised_fe.get_stft_spectrogram()
    
    # Convert to magnitude
    clean_mag = np.abs(clean_stft)
    noisy_mag = np.abs(noisy_stft)
    denoised_mag = np.abs(denoised_stft)
    
    # Convert to dB scale
    clean_db = librosa.amplitude_to_db(clean_mag, ref=np.max)
    noisy_db = librosa.amplitude_to_db(noisy_mag, ref=np.max)
    denoised_db = librosa.amplitude_to_db(denoised_mag, ref=np.max)
    
    # Calculate differences
    noise_removed = noisy_db - denoised_db  # Shows what noise was removed
    reconstruction_error = clean_db - denoised_db  # Shows reconstruction quality
    
    # Create subplot layout
    fig, axes = plt.subplots(2, 3, figsize=(20, 12))
    
    # Top row: Original spectrograms
    img1 = librosa.display.specshow(clean_db, y_axis='hz', x_axis='time', 
                                   sr=sample_rate, hop_length=overlap,
                                   ax=axes[0,0], cmap='viridis')
    axes[0,0].set_title('Clean Audio STFT', fontsize=12, fontweight='bold')
    axes[0,0].set_ylabel('Frequency (Hz)')
    fig.colorbar(img1, ax=axes[0,0], format='%+2.0f dB')
    
    img2 = librosa.display.specshow(noisy_db, y_axis='hz', x_axis='time', 
                                   sr=sample_rate, hop_length=overlap,
                                   ax=axes[0,1], cmap='viridis')
    axes[0,1].set_title('Noisy Audio STFT', fontsize=12, fontweight='bold')
    fig.colorbar(img2, ax=axes[0,1], format='%+2.0f dB')
    
    img3 = librosa.display.specshow(denoised_db, y_axis='hz', x_axis='time', 
                                   sr=sample_rate, hop_length=overlap,
                                   ax=axes[0,2], cmap='viridis')
    axes[0,2].set_title('Denoised Audio STFT', fontsize=12, fontweight='bold')
    fig.colorbar(img3, ax=axes[0,2], format='%+2.0f dB')
    
    # Bottom row: Difference plots
    img4 = librosa.display.specshow(noise_removed, y_axis='hz', x_axis='time', 
                                   sr=sample_rate, hop_length=overlap,
                                   ax=axes[1,0], cmap='RdBu_r')
    axes[1,0].set_title('Noise Removed\n(Noisy - Denoised)', fontsize=12, fontweight='bold')
    axes[1,0].set_ylabel('Frequency (Hz)')
    axes[1,0].set_xlabel('Time (s)')
    fig.colorbar(img4, ax=axes[1,0], format='%+2.0f dB')
    
    img5 = librosa.display.specshow(reconstruction_error, y_axis='hz', x_axis='time', 
                                   sr=sample_rate, hop_length=overlap,
                                   ax=axes[1,1], cmap='RdBu_r')
    axes[1,1].set_title('Reconstruction Error\n(Clean - Denoised)', fontsize=12, fontweight='bold')
    axes[1,1].set_xlabel('Time (s)')
    fig.colorbar(img5, ax=axes[1,1], format='%+2.0f dB')
    
    # SNR improvement plot
    noisy_power = noisy_mag ** 2
    denoised_power = denoised_mag ** 2
    clean_power = clean_mag ** 2
    
    # Calculate SNR improvement over frequency bins
    freq_bins = np.arange(clean_mag.shape[0])
    freq_values = (freq_bins/129)*(8000)
    noisy_snr = 10 * np.log10(np.mean(clean_power, axis=1) / (np.mean(noisy_power, axis=1) - np.mean(clean_power, axis=1) + 1e-10))
    denoised_snr = 10 * np.log10(np.mean(clean_power, axis=1) / (np.mean(denoised_power, axis=1) - np.mean(clean_power, axis=1) + 1e-10))
    
    axes[1,2].plot(freq_values, noisy_snr, 'r', label='Noisy SNR', linewidth=2)
    axes[1,2].plot(freq_values, denoised_snr, 'b', label='Denoised SNR', linewidth=2)
    axes[1,2].set_title('SNR Improvement by Frequency', fontsize=12, fontweight='bold')
    axes[1,2].set_xlabel('Frequency (Hz)')
    axes[1,2].set_ylabel('SNR (dB)')
    axes[1,2].legend(loc='upper right')
    axes[1,2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    # Calculate and print metrics
    overall_noisy_snr = 10 * np.log10(np.sum(clean_power) / (np.sum(noisy_power) - np.sum(clean_power) + 1e-10))
    overall_denoised_snr = 10 * np.log10(np.sum(clean_power) / (np.sum(denoised_power) - np.sum(clean_power) + 1e-10))
    snr_improvement = overall_denoised_snr - overall_noisy_snr
    
    print(f"\nSNR Analysis:")
    print(f"Noisy Audio SNR: {overall_noisy_snr:.2f} dB")
    print(f"Denoised Audio SNR: {overall_denoised_snr:.2f} dB")
    print(f"SNR Improvement: {snr_improvement:.2f} dB")

