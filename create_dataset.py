from data_processing.mozilla_common_voice import MozillaCommonVoiceDataset
from data_processing.urban_sound_8K import UrbanSound8K
from data_processing.dataset import Dataset
import warnings
from pathlib import Path
import multiprocessing

def main():
    warnings.filterwarnings(action='ignore')
    

    current_dir = Path(__file__).resolve().parent
    mozilla_basepath = current_dir / 'dataset_here' / 'cv-corpus-22.0-delta-2025-06-20' / 'en'
    urbansound_basepath = current_dir / 'dataset_here' / 'UrbanSound8K' 

    mcv = MozillaCommonVoiceDataset(mozilla_basepath, val_dataset_size=1000) # val size is not needed anymore
    us8K = UrbanSound8K(urbansound_basepath, val_dataset_size=200)

    windowLength = 256 # size of the window used for Short-Time Fourier Transform (STFT)
    config = {'windowLength': windowLength,
            'overlap': round(0.25 * windowLength), # number of overlapping samples between consecutive windows
            'fs': 16000, #########################################################################################################################
            'audio_max_duration': 0.8} # maximum duration of the audio is 0.8 seconds

    ## Creates train, validation, and test sets 
    clean_train_filenames, clean_val_filenames = mcv.get_train_val_filenames()
    clean_test_filenames = mcv.get_test_filenames()
    noise_train_filenames, noise_val_filenames = us8K.get_train_val_filenames()
    noise_test_filenames = us8K.get_test_filenames()

    train_dataset = Dataset(clean_train_filenames, noise_train_filenames, **config)
    val_dataset = Dataset(clean_val_filenames, noise_val_filenames, **config)
    test_dataset = Dataset(clean_test_filenames, noise_test_filenames, **config)

    train_dataset.create_tf_record(prefix='train', subset_size=500) # changed from 4000 to 500. 
    val_dataset.create_tf_record(prefix='val', subset_size=500) # changed from 2000 to 500. These values do not refer to training batch size during model training.
    test_dataset.create_tf_record(prefix='test', subset_size=1, parallel=False) # so that we can pass a single audio file and use our model on it.

if __name__ == '__main__':
    multiprocessing.freeze_support()  # fixed an error. i dont know how it is working or fixing the error
    main()