import pandas as pd
import numpy as np
import os

np.random.seed(42)

class MozillaCommonVoiceDataset:

    def __init__(self, basepath):
        # The train/validation/test split comes from Common Voice's own csv files, so
        # there is no validation size to configure here.
        self.basepath = basepath

    def _get_common_voice_filenames(self, dataframe_name):
        mozilla_metadata = pd.read_csv(os.path.join(self.basepath, dataframe_name)) # , sep='\t' # for .tsv files, not csv
        clean_files = mozilla_metadata['path'].values
        np.random.shuffle(clean_files)
        print("MozillaCommonVoiceDataset.py-> _get_common_voice_filenames -> Total number of training examples:", len(clean_files))
        return clean_files

    def get_train_val_filenames(self):
        clean_files = self._get_common_voice_filenames(dataframe_name='train.csv')
        # clean_files = [os.path.join(self.basepath, 'clips', 'train', filename) for filename in clean_files]
        clean_files = [os.path.join(self.basepath, 'clips', filename) for filename in clean_files]

        clean_val_files = self._get_common_voice_filenames(dataframe_name='validation.csv') ###
        # clean_val_files = [os.path.join(self.basepath, 'clips', 'validation', filename) for filename in clean_val_files] ###
        clean_val_files = [os.path.join(self.basepath, 'clips', filename) for filename in clean_val_files] ###

        print("MozillaCommonVoiceDataset.py-> get_train_val_filenames -> # of Training clean files:", len(clean_files))
        print("MozillaCommonVoiceDataset.py-> get_train_val_filenames -> # of  Validation clean files:", len(clean_val_files))
        return clean_files, clean_val_files


    def get_test_filenames(self):
        clean_files = self._get_common_voice_filenames(dataframe_name='test.csv')

        # resolve full path
        # clean_files = [os.path.join(self.basepath, 'clips', 'test', filename) for filename in clean_files]
        clean_files = [os.path.join(self.basepath, 'clips', filename) for filename in clean_files]

        print("MozillaCommonVoiceDataset.py-> get_test_filenames -> # of Testing clean files:", len(clean_files))
        return clean_files