import unittest

import numpy as np
import pandas as pd

from physioview.dashboard._core.io import _downsample_data


class TestDownsampling(unittest.TestCase):

    def test_segment_labels_follow_retained_samples(self):
        data = pd.DataFrame({
            'Sample': np.arange(9),
            'ECG': np.zeros(9),
            'Segment': [1, 1, 1, 2, 2, 2, 3, 3, 3]
        }, index = np.arange(10, 19))

        ds, *_ = _downsample_data(data, 500, 'ECG', [], [], ds_target = 250)

        self.assertIn('Segment', ds)
        np.testing.assert_array_equal(ds['Segment'], [1, 1, 2, 3, 3])
