import pandas as pd
import numpy as np
import os

np.random.seed(42)


class UrbanSound8K:
    def __init__(self, basepath, *, val_fold=9, test_fold=10, class_ids=None):
        """UrbanSound8K noise file lists.

        The splits are made at fold level, as the dataset authors ask. Slices in
        UrbanSound8K are cut from the same source recordings, so drawing a random
        subset of files for validation puts near-duplicate slices on both sides of the
        split and makes the validation loss look better than it is.
        """
        self.basepath = basepath
        self.val_fold = val_fold
        self.test_fold = test_fold
        self.class_ids = class_ids

    def _get_urban_sound_8K_filenames(self):
        return pd.read_csv(os.path.join(self.basepath, 'metadata', 'UrbanSound8K.csv'))

    def _get_filenames_by_class_id(self, metadata):

        if self.class_ids is None:
            self.class_ids = np.unique(metadata['classID'].values)
            print("UrbanSound8K.py-> _get_filenames_by_class_id -> Number of classes:", self.class_ids)

        all_files = []
        file_counter = 0
        for c in self.class_ids:
            per_class_files = metadata[metadata['classID'] == c][['slice_file_name', 'fold']].values
            per_class_files = [os.path.join(self.basepath, 'audio', 'fold' + str(file[1]), file[0]) for file in
                               per_class_files]
            print("UrbanSound8K.py-> _get_filenames_by_class_id -> Class c:", str(c), 'has:', len(per_class_files), 'files')
            file_counter += len(per_class_files)
            all_files.extend(per_class_files)

        assert len(all_files) == file_counter
        return all_files

    def get_train_val_filenames(self):
        urbansound_metadata = self._get_urban_sound_8K_filenames()

        # every fold except the held-out validation and test folds is used for training
        train_metadata = urbansound_metadata[
            ~urbansound_metadata.fold.isin([self.val_fold, self.test_fold])]
        val_metadata = urbansound_metadata[urbansound_metadata.fold == self.val_fold]

        urbansound_train_filenames = self._get_filenames_by_class_id(train_metadata)
        urbansound_val_filenames = self._get_filenames_by_class_id(val_metadata)
        np.random.shuffle(urbansound_train_filenames)
        np.random.shuffle(urbansound_val_filenames)

        print(f"UrbanSound8K.py-> get_train_val_filenames -> Noise training (all folds but "
              f"{self.val_fold} and {self.test_fold}):", len(urbansound_train_filenames))
        print(f"UrbanSound8K.py-> get_train_val_filenames -> Noise validation (fold {self.val_fold}):",
              len(urbansound_val_filenames))

        return urbansound_train_filenames, urbansound_val_filenames

    def get_test_filenames(self):
        urbansound_metadata = self._get_urban_sound_8K_filenames()

        # the test fold (10 by default) is used for testing only
        test_metadata = urbansound_metadata[urbansound_metadata.fold == self.test_fold]

        urbansound_test_filenames = self._get_filenames_by_class_id(test_metadata)
        np.random.shuffle(urbansound_test_filenames)

        print(f"UrbanSound8K.py-> get_test_filenames -> # of Noise testing files (fold {self.test_fold}):",
              len(urbansound_test_filenames))
        return urbansound_test_filenames
