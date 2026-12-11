"""DATA_SAMPLE_RATE (ACCRE fork): which Mojito L1 folder each type is read from.

The mojito_light_v1_0_1 release keeps the 2.5 s product in ``<TYPE>/L1_0p4Hz``
and the 0.25 s product in ``<TYPE>/L1`` -- except the combined stream (directly
in ``COMBINED/``) and the noise brick (``INSTRUMENT/L1/extprec``).
"""

import os
import tempfile
import unittest

from lisatools.globalfit.preprocessing import (
    data_sample_rate,
    find_combined_file,
    find_file,
    l1_folder,
)

D = os.path.join("root", "data")


class DataSampleRateTest(unittest.TestCase):
    '''

    ``data_sample_rate`` / ``l1_folder``: the cadence setting and its folder map.

    Arguments
    ------------------------------
    None

    Returns
    ------------------------------
    None

    '''

    def test_default_and_validation(self):
        '''

        Unset or empty means 0p4Hz; the two names pass; anything else raises.

        Arguments
        ------------------------------
        None

        Returns
        ------------------------------
        None

        '''
        self.assertEqual(data_sample_rate({}), "0p4Hz")
        self.assertEqual(data_sample_rate({"DATA_SAMPLE_RATE": ""}), "0p4Hz")
        self.assertEqual(data_sample_rate({"DATA_SAMPLE_RATE": "4Hz"}), "4Hz")
        for bad in ("4hz", "0.4Hz", "L1", "bogus"):
            with self.subTest(value=bad), self.assertRaises(ValueError):
                data_sample_rate({"DATA_SAMPLE_RATE": bad})
        with self.assertRaises(ValueError):
            l1_folder(D, "GB", "2Hz")

    def test_0p4hz_is_l1_0p4hz_for_every_type(self):
        '''

        0p4Hz: ``<TYPE>/L1_0p4Hz`` for every type folder.

        Arguments
        ------------------------------
        None

        Returns
        ------------------------------
        None

        '''
        for t in ("COMBINED", "INSTRUMENT", "GALFOR", "GB", "VGB", "MBHB", "EMRI", "SOBHB"):
            with self.subTest(type=t):
                self.assertEqual(l1_folder(D, t, "0p4Hz"), os.path.join(D, t, "L1_0p4Hz"))

    def test_4hz_folders(self):
        '''

        4Hz: ``<TYPE>/L1``, except COMBINED (the type folder) and INSTRUMENT
        (``L1/extprec``).

        Arguments
        ------------------------------
        None

        Returns
        ------------------------------
        None

        '''
        self.assertEqual(l1_folder(D, "COMBINED", "4Hz"), os.path.join(D, "COMBINED"))
        self.assertEqual(l1_folder(D, "INSTRUMENT", "4Hz"),
                         os.path.join(D, "INSTRUMENT", "L1", "extprec"))
        for t in ("GALFOR", "GB", "VGB", "MBHB", "EMRI", "SOBHB"):
            with self.subTest(type=t):
                self.assertEqual(l1_folder(D, t, "4Hz"), os.path.join(D, t, "L1"))

    def test_rate_none_reads_the_environment(self):
        '''

        ``rate=None`` follows env ``DATA_SAMPLE_RATE`` (default 0p4Hz).

        Arguments
        ------------------------------
        None

        Returns
        ------------------------------
        None

        '''
        old = os.environ.pop("DATA_SAMPLE_RATE", None)
        try:
            self.assertEqual(l1_folder(D, "GB"), os.path.join(D, "GB", "L1_0p4Hz"))
            os.environ["DATA_SAMPLE_RATE"] = "4Hz"
            self.assertEqual(l1_folder(D, "GB"), os.path.join(D, "GB", "L1"))
        finally:
            os.environ.pop("DATA_SAMPLE_RATE", None)
            if old is not None:
                os.environ["DATA_SAMPLE_RATE"] = old

    def test_finders_on_the_release_layout(self):
        '''

        On a tree shaped like the release, both cadences resolve their own file:
        the 4Hz COMBINED folder also holds the ``L1_0p4Hz`` subfolder, which
        ``find_combined_file`` must ignore (it is not an ``.h5``).

        Arguments
        ------------------------------
        None

        Returns
        ------------------------------
        None

        '''
        with tempfile.TemporaryDirectory() as tmp:
            d = os.path.join(tmp, "data")
            files = {
                ("COMBINED", "0p4Hz"): "mojito_light_731d_2.5s_L1_0_0_X.h5",
                ("COMBINED", "4Hz"): "mojito_light_731d_0.25s_L1_0_0_X.h5",
                ("INSTRUMENT", "0p4Hz"): "NOISE_731d_2.5s_L1_source0_0_X.h5",
                ("INSTRUMENT", "4Hz"): "NOISE_731d_0.25s_L1_source0_0_X.h5",
                ("MBHB", "0p4Hz"): "MBHB_731d_2.5s_L1_source18_0_X.h5",
                ("MBHB", "4Hz"): "MBHB_731d_0.25s_L1_source18_0_X.h5",
            }
            for (t, rate), name in files.items():
                folder = l1_folder(d, t, rate)
                os.makedirs(folder, exist_ok=True)
                open(os.path.join(folder, name), "wb").close()
            for rate in ("0p4Hz", "4Hz"):
                with self.subTest(rate=rate):
                    self.assertEqual(os.path.basename(find_combined_file(
                        l1_folder(d, "COMBINED", rate))), files[("COMBINED", rate)])
                    self.assertEqual(os.path.basename(find_file(
                        l1_folder(d, "INSTRUMENT", rate), "NOISE", 0)), files[("INSTRUMENT", rate)])
                    self.assertEqual(os.path.basename(find_file(
                        l1_folder(d, "MBHB", rate), "MBHB", 18)), files[("MBHB", rate)])


if __name__ == "__main__":
    unittest.main()
