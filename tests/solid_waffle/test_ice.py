"""Tests for ice functions."""

import copy
import importlib
import os
from unittest import mock

import asdf
import numpy as np
import pytest
import solid_waffle
import yaml
from astropy.io import fits
from astropy.time import Time
from psfsim.filter_detector_properties import FilterDetector
from solid_waffle.ice import (
    MnemonicTable,
    _dlcommand,
    build_trend_file_main,
    export_asdf,
    get_relative_response,
    get_relative_response_led,
    icefit_main,
)
from solid_waffle.ice.build_trend_file import destep_image2
from solid_waffle.ice.icefit import _rot, modsqrt


def _subdownload(*args, **kwargs):
    """Substitute for a download command, for unit test only."""

    cmd = args[0]  # first argument only: should be a list

    # first get the target file
    cfile = cmd[-1]
    j = 1
    while cfile[:2] == "--":
        j += 1
        cfile = cmd[-j]

    # now possible mock files to make

    # temperature
    if cfile[-16:] == "/temperature.csv":
        with open(cfile, "w") as f:
            f.write("ObsTime,EUValue\n")
            j = 0
            tfpa = 89.5 + 30.0 * np.exp(-np.linspace(0, 30, 86400))
            for hr in range(24):
                for mi in range(60):
                    for se in range(60):
                        f.write(f"2026-08-28T{hr:02d}:{mi:02d}:{se:02d}.000,{tfpa[j]:9.5f}\n")
                        j += 1

    # voltage
    if cfile[-12:] == "/voltage.csv":
        with open(cfile, "w") as f:
            f.write("ObsTime,EUValue\n")
            j = 0
            v = np.full(86400, 0.1, dtype=np.float32)
            for i in range(120):
                v[600 * i : 150 + 600 * i] = 0.3 + (i % 3) * 0.01
            for hr in range(24):
                for mi in range(60):
                    for se in range(60):
                        f.write(f"2026-08-28T{hr:02d}:{mi:02d}:{se:02d}.000,{v[j]:9.5f}\n")
                        j += 1

    # data files
    if cfile[-5:] == ".asdf":
        _d = cfile.split("/")[-1]
        prog = int(_d[1:6])
        plan = int(_d[6:8])
        passnum = int(_d[8:11])
        obs = int(_d[14:17])
        print(prog, plan, passnum, obs)

        data = np.full((5, 4096, 4096), 2800, dtype=np.uint16)
        for i in range(5):
            data[i, 4:-4, 4:-4] = 2800 + (5000 + 100 * (passnum % 3 + obs)) * i - 100 * i**2

        h = 2 * passnum
        m = 5 if obs == 1 else 10 * (obs - 1)
        if m >= 60:
            m -= 60
            h += 1
        asdf.AsdfFile(
            {
                "roman": {
                    "meta": {
                        "exposure": {
                            "start_time": Time(
                                f"2026-08-28T{h:02d}:{m:02d}:00.001", format="isot", scale="utc"
                            ),
                            "end_time": Time(
                                f"2026-08-28T{h:02d}:{m:02d}:59.999", format="isot", scale="utc"
                            ),
                            "read_pattern": [[1], [4], [7], [10], [13]],
                            "ma_table_name": "DROP_2_OF_3",
                            "nresultants": 6,
                        },
                        "ephemeris": {"time": 61280 + h / 24.0 + m / 1440.0},
                    },
                    "data": data,
                }
            }
        ).write_to(cfile)


def test_noimport():
    """Test missing imports."""

    try:
        solid_waffle.ice._force_missing[0] = True
        importlib.reload(solid_waffle.ice)

        # now this should execute the alternative code
        with pytest.raises(ImportError):
            solid_waffle.ice.icefit_main()
        with pytest.raises(ImportError):
            solid_waffle.ice.build_trend_file_main()
        with pytest.raises(ImportError):
            solid_waffle.ice._dlcommand()
        with pytest.raises(ImportError):
            solid_waffle.ice.MnemonicTable()

    finally:
        # make sure we put this back
        solid_waffle.ice._force_missing[0] = False
        importlib.reload(solid_waffle.ice)


def test_numba():
    """Ensure coverage of njit-compiled functions."""

    assert np.allclose(_rot.py_func(1.0 / 6.0), np.array([[0.5, np.sqrt(3) / 2.0], [-np.sqrt(3) / 2.0, 0.5]]))
    assert 1.99999 < modsqrt.py_func(4.0) < 2.00001
    assert 0.42888 < modsqrt.py_func(0.0) < 0.42889


def test_destep_image2():
    """Test of destep_image2."""

    im = np.ones((2, 7))
    im[1, :5] = 1.01 ** np.linspace(0, 4, 5)
    destep_image2(im, np.linspace(0, 5, 7), 5)
    print(im)
    assert np.allclose(im, 1.01 ** np.array([[0, 0, 0, 0, 0, 2.5, 2.5], [0, 1, 2, 3, 4, 2.5, 2.5]]))


def test_trend1(tmp_path):
    """Test for the trend file tools with the patch to make our files instead of downloading."""

    tmp_path = str(tmp_path)
    oldcom = _dlcommand[0]  # replace the download command
    _dlcommand[0] = _subdownload

    # get sample temperature
    _dlcommand[0]([f"{tmp_path}/temperature.csv"])
    tfpa = MnemonicTable(f"{tmp_path}/temperature.csv")
    asdf.AsdfFile(
        {
            "roman": {
                "meta": {
                    "exposure": {
                        "start_time": Time("2026-08-28T01:56:45.112", format="isot", scale="utc"),
                        "end_time": Time("2026-08-28T02:01:41.802", format="isot", scale="utc"),
                    }
                }
            }
        }
    ).write_to(f"{tmp_path}/test1.asdf")
    asdf.AsdfFile(
        {
            "roman": {
                "meta": {
                    "exposure": {
                        "start_time": Time("2026-08-28T03:14:10.112", format="isot", scale="utc"),
                        "end_time": Time("2026-08-28T03:16:14.802", format="isot", scale="utc"),
                    }
                }
            }
        }
    ).write_to(f"{tmp_path}/test2.asdf")
    assert 91.9 < tfpa.signal_from_exp(f"{tmp_path}/test1.asdf") < 92.1
    assert 89.9 < tfpa.signal_from_exp(f"{tmp_path}/test2.asdf") < 90.1

    # get sample voltage
    _dlcommand[0]([f"{tmp_path}/voltage.csv"])
    v = MnemonicTable(f"{tmp_path}/voltage.csv")
    asdf.AsdfFile(
        {
            "roman": {
                "meta": {
                    "exposure": {
                        "start_time": Time("2026-08-28T02:10:45.112", format="isot", scale="utc"),
                        "end_time": Time("2026-08-28T02:11:02.802", format="isot", scale="utc"),
                    }
                }
            }
        }
    ).write_to(f"{tmp_path}/test1.asdf")
    asdf.AsdfFile(
        {
            "roman": {
                "meta": {
                    "exposure": {
                        "start_time": Time("2026-08-28T03:07:10.117", format="isot", scale="utc"),
                        "end_time": Time("2026-08-28T03:07:31.001", format="isot", scale="utc"),
                    }
                }
            }
        }
    ).write_to(f"{tmp_path}/test2.asdf")
    assert 0.308 < v.signal_from_exp(f"{tmp_path}/test1.asdf") < 0.312
    assert 0.099 < v.signal_from_exp(f"{tmp_path}/test2.asdf") < 0.101

    _dlcommand[0] = oldcom  # put it back


def test_trend2(tmp_path):
    """Test for the trend file workfile with patch to make our files instead of downloading."""

    tmp_path = str(tmp_path)
    oldcom = _dlcommand[0]  # replace the download command
    _dlcommand[0] = _subdownload

    os.makedirs(f"{tmp_path}/tmp", exist_ok=True)

    # make pass table
    with open(f"{tmp_path}/passtable.txt", "w") as f:
        for j in range(1, 10):
            f.write(f" 9999   2  {j:2d}\n")

    # temperatures and voltages
    _dlcommand[0]([f"{tmp_path}/temperature.csv"])
    _dlcommand[0]([f"{tmp_path}/voltage.csv"])

    # YAML config
    with open(f"{tmp_path}/config.yaml", "w") as f:
        f.write("---\n")
        f.write(f"PASSTABLE: {tmp_path}/passtable.txt\n")
        f.write(f"TEMPDIR: {tmp_path}/tmp\n")
        f.write("NSEGMENT: 4\n")
        f.write("TRANGE:\n")
        f.write(' - "2026-08-27T23:59:59"\n')
        f.write(' - "2026-08-29T00:00:01"\n')
        f.write("STEP:\n")
        f.write(" - [6]\n")
        f.write(f"OUT: {tmp_path}/trend.fits\n")
        f.write("...\n")

    # run
    with open(f"{tmp_path}/config.yaml") as f:
        cfg = yaml.safe_load(f)
        build_trend_file_main(cfg, update=False)

    # inspect the file
    with fits.open(f"{tmp_path}/trend.fits") as f:
        # time
        assert np.all(np.abs(f["TIMESTMP"].data - np.linspace(61280.09027778, 61280.75694444, 9)) < 1.0e-5)

        assert np.all(
            np.abs(
                f["TRNDCLN"].data.reshape((6, 9, 288))[:, :, 1]
                - np.array(
                    [
                        [
                            1.0,
                            1.001763,
                            0.9982351,
                            1.0,
                            1.001763,
                            0.9982351,
                            0.99735385,
                            0.9991121,
                            0.9955936,
                        ],
                        [
                            1.0,
                            1.0015024,
                            0.9985015,
                            1.0,
                            1.0015024,
                            0.9985015,
                            0.9977531,
                            0.9992521,
                            0.9962579,
                        ],
                        [
                            1.0,
                            1.0013031,
                            0.9986936,
                            1.0,
                            1.0013031,
                            0.9986936,
                            0.99804103,
                            0.99934155,
                            0.9967372,
                        ],
                        [
                            1.0,
                            1.001154,
                            0.9988473,
                            1.0,
                            1.001154,
                            0.9988473,
                            0.99827147,
                            0.9994234,
                            0.99712074,
                        ],
                        [
                            1.0,
                            1.001035,
                            0.9989654,
                            1.0,
                            1.001035,
                            0.9989654,
                            0.9984485,
                            0.99948186,
                            0.9974155,
                        ],
                        [
                            1.0,
                            1.0009376,
                            0.99906206,
                            1.0,
                            1.0009376,
                            0.99906206,
                            0.99859345,
                            0.99952966,
                            0.9976568,
                        ],
                    ]
                )
            )
            < 1.0e-5
        )  # pulled back from 1e-6, seems to be float32 issues

        # temperature & voltage metadata
        assert 90.5 < f["TEMP_MPA"].data[0] < 90.6
        assert 89.45 < f["TEMP_MPA"].data[-1] < 89.55
        assert np.shape(f["TEMP_MPA"]) == (9,)

    _dlcommand[0] = oldcom  # put it back


def test_icefit(tmp_path):
    """Build a sample ice trend file and fit it."""

    # Make the sample file.

    path = str(tmp_path)
    wl = np.array([0.622, 0.845, 1.034, 1.261, 1.488, 1.660])

    # first the settings
    ns = 2
    nc = 18 * ns**2
    nt = 11
    th = np.linspace(0, 0.2, nt)
    t = np.linspace(0, 20, nt)
    arr = np.ones((6, nt, nc))

    # test metadata
    temperature = 89.5 + 20.0 * np.exp(-t)
    voltage = np.zeros((nt, 7))
    voltage[:, :] = 0.3
    voltage[:, 0] = 0.1

    # make the transmission table
    for j in range(nc):
        flt = FilterDetector(
            np.array([1.4 + 0.1 * np.sin(j), 1.8 + 0.05 * np.cos(0.9911 * j), 2.2]),
            np.array([0.18 + 0.02 * np.sin(1.62 * j), 0.14 + 0.01 * np.cos(1.702 * j), 0.12]),
            1,
        )
        for iwl in range(6):
            p0, p1 = flt.transmitted_power(wl[iwl], [0.1])
            for it in range(1, nt):
                flt2 = copy.deepcopy(flt)
                flt2.add_ice_layer(th[it])
                p2, p3 = flt2.transmitted_power(wl[iwl], [0.1])
                arr[iwl, it, j] = ((p2 + p3) / (p0 + p1)).ravel()[0]

    # make the parts of the file we use (HDUs 2 & 3)
    fits.HDUList(
        [
            fits.PrimaryHDU(),  # dummy
            fits.ImageHDU(np.zeros((3, 6 * nt, nc), dtype=np.float32), name="TRDISP"),  # dummy
            fits.ImageHDU(62000.1 + t, name="TIMESTMP"),
            fits.ImageHDU(arr.reshape((-1, nc)).astype(np.float32), name="TRNDCLN"),
            fits.ImageHDU(temperature, name="TEMP_MPA"),
            fits.ImageHDU(voltage, name="VOLTAGE"),
        ]
    ).writeto(f"{path}/test_trend.fits")

    # make the YAML file: simple version
    with open(f"{path}/fit.yaml", "w") as s:
        _y = (
            f"---\n"
            f"TREND: {path}/test_trend.fits\n"
            f"OUTPUT: {path}/ice_out_x.fits\n"
            f"IWL: [2.2, 0.4, 46]\n"
            f"ICE_T: [0.0, 0.3, 7]\n"
            f"MAX_WORKERS: 2\n"
            f"REGPAR: 0.1\n"
            f"T_RESET:\n"
            f"  - 8.5\n"
            f"MODS:\n"
            f"  BAND1WT: 0.5\n"
            f"  NITER_REDUCE: 12\n"
            f"STOP: 1\n"
            f"...\n"
        )
        s.write(_y)
    # Run icefit (remember it needs a rotation key)
    with open(f"{path}/fit.yaml") as f:
        cfg = yaml.safe_load(f)
    if int(os.environ.get("SW_ICE_CODECOV_TEST", 0)) > 0:
        with mock.patch.dict(os.environ, {"ICEFIT_ROTATION_KEY": "42"}), pytest.warns(
            RuntimeWarning, match=r"divide by zero encountered in divide"
        ), pytest.warns(RuntimeWarning, match=r"invalid value encountered in divide"):
            icefit_main(cfg | {"EXTRACT_ONE_FROM_PARALLEL": True, "EXTRATHETA": [45.0]})
            with fits.open(f"{path}/ice_out_x.fits") as f:
                assert "RELRSP3" in f
    else:
        with mock.patch.dict(os.environ, {"ICEFIT_ROTATION_KEY": "42"}):
            icefit_main(cfg)
            with fits.open(f"{path}/ice_out_x.fits") as f:
                assert "RELRSP3" not in f

    # --- now do the main test ---

    # make the YAML file
    with open(f"{path}/fit.yaml", "w") as s:
        _y = (
            f"---\n"
            f"TREND: {path}/test_trend.fits\n"
            f"OUTPUT: {path}/ice_out.fits\n"
            f"IWL: [2.2, 0.4, 46]\n"
            f"ICE_T: [0.0, 0.3, 7]\n"
            f"MAX_WORKERS: 2\n"
            f"REGPAR: 0.1\n"
            f"T_RESET:\n"
            f"  - 8.5\n"
            f"MODS:\n"
            f"  BAND1WT: 0.5\n"
            f"  NITER_REDUCE: 2\n"
            f"EXTRATHETA: [45.0, 80.0]\n"
            f"STOP: 4\n"
            f"...\n"
        )
        s.write(_y)
        print(_y)

    # Run icefit (remember it needs a rotation key)
    with open(f"{path}/fit.yaml") as f:
        cfg = yaml.safe_load(f)
    with mock.patch.dict(os.environ, {"ICEFIT_ROTATION_KEY": "42"}), pytest.warns(
        RuntimeWarning, match=r"divide by zero encountered in divide"
    ), pytest.warns(RuntimeWarning, match=r"invalid value encountered in divide"):
        icefit_main(cfg)

    # check the outputs
    thickdata = np.loadtxt(f"{path}/ice_out_thickness.dat")
    assert np.allclose(thickdata[:, 0], t[1:])
    assert np.all(thickdata[:, 2:] == 0.0)
    assert np.all(np.abs(thickdata[:, 1] - np.linspace(0.02, 0.2, 10)) < 0.005)

    # the FITS file
    with fits.open(f"{path}/ice_out.fits") as f:
        print(f.info())

        # primary
        assert np.shape(f[0].data) == (19, 72)
        assert np.all(f[0].data[:, 4:] == 0.0)
        print(f[0].data[:, 0])

        # waterfall
        diff = np.abs(f[0].data[9:] - 0.01 * f["WATERFAL"].data[12:22, 10:])
        assert np.all(diff < 1.0e-4)
        diff = np.abs(
            f["WATERFAL"].data[12:22, 0] - np.array([2.0, 4.0, 6.0, 8.0, 1.5, 3.5, 5.5, 7.5, 9.5, 11.5])
        )
        assert np.all(diff < 1.0e-4)
        assert np.all(f["WATERFAL"].data[22:, :10] > 5.0e8)
        assert np.all(~np.isfinite(f["WATERFAL"].data[:6, 10:]))

        # residuals
        assert np.all(f["RESID"].data[0] > 1.0e-5)
        assert np.all(f["RESID"].data[0] < 1.0e-3)
        var = np.mean(f["RESID_B"].data[:, 2].reshape((6, 10)) ** 2)
        assert 0.999 < f["RESID"].data[0, 1, 0] / var**0.5 < 1.001
        assert np.all(np.abs(f["RESID_B"].data) < 0.02)
        assert np.shape(f["RESID_B"].data) == (60, 72)

        # timestamp
        assert np.allclose(t[1:] - t[0], f["TIMESTMP"].data)

        # relative response
        assert np.all(np.abs(f["RELRSP"].data[:, :, 4:] - 1) < 1.0e-6)
        for j in range(4):
            assert 0.064 < np.std(f["RELRSP"].data[:, :, j]) < 0.071
        #
        # R band
        idx = int(
            np.round(
                (1 / 0.622 - f["RELRSP"].header["IWLMIN"])
                / (f["RELRSP"].header["IWLMAX"] - f["RELRSP"].header["IWLMIN"])
                * (f["RELRSP"].header["NIWL"] - 1)
            )
        )
        assert idx == 15
        b1r = f["RELRSP"].data[:, idx, 3]
        err = b1r - arr.reshape((6, -1, nc))[0, 1:, 3]
        assert np.all(np.abs(err) < 0.015)
        #
        # Z band
        idx = int(
            np.round(
                (1 / 0.845 - f["RELRSP"].header["IWLMIN"])
                / (f["RELRSP"].header["IWLMAX"] - f["RELRSP"].header["IWLMIN"])
                * (f["RELRSP"].header["NIWL"] - 1)
            )
        )
        assert idx == 25
        b2r = f["RELRSP"].data[:, idx, 3]
        err = b2r - arr.reshape((6, -1, nc))[1, 1:, 3]
        assert 0.032 < np.std(b2r) < 0.036
        assert np.all(np.abs(err) < 0.018)

        # thickness table
        assert np.shape(f["RELRSP2"].data) == (7, 46, 72)
        assert np.all(np.abs(f["RELRSP2"].data[0, :, :4] - 1) < 1.0e-4)
        rr2 = f["RELRSP2"].data[:, :, :4].reshape((7, 46, 2, 2))

        # assert they agree
        assert -0.003 < f["RELRSP2"].data[2, 15, 3] - f["RELRSP"].data[4, 15, 3] < 0.003
        assert -0.003 < f["RELRSP2"].data[2, 25, 3] - f["RELRSP"].data[4, 25, 3] < 0.003
        assert -0.005 < f["RELRSP2"].data[4, 15, 3] - f["RELRSP"].data[9, 15, 3] < 0.005
        assert -0.005 < f["RELRSP2"].data[4, 25, 3] - f["RELRSP"].data[9, 25, 3] < 0.005

        # now the angle-of-incidence test
        assert np.shape(f["RELRSP3"].data) == (2, 7, 46, 72)
        assert np.allclose(
            f["RELRSP3"].data[1, ::3, ::15, 0].T,
            np.array(
                [
                    [0.6168, 0.8016, 0.5973],
                    [0.7416, 0.7499, 0.7702],
                    [0.6409, 0.7458, 0.6675],
                    [0.5835, 0.6431, 0.7157],
                ]
            ),
            atol=1.0e-3,
        )
        assert np.all(f["RELRSP3"].data[..., 4:] == 0)  # not filled in

    # convert to ASDF
    export_asdf.convert_one_sca(f"{path}/ice_out.fits", 1).write_to(f"{path}/ice_out_wfi01.asdf")
    with asdf.open(f"{path}/ice_out_wfi01.asdf") as af:
        print(af.info(max_rows=None))

        # check metadata
        assert af["meta"]["chip"] == 1
        assert af["meta"]["from_file"] == f"{path}/ice_out.fits"

        # thickness-based table
        assert np.shape(af["RELRSP2"]) == (7, 46, 2, 2)
        assert np.allclose(af["RELRSP2"], rr2)
        assert 0.39999 < af["meta"]["RELRSP2"]["IWLMAX"] < 0.40001
        assert 2.19999 < af["meta"]["RELRSP2"]["IWLMIN"] < 2.20001
        assert af["meta"]["RELRSP2"]["NTK"] == 7
        assert af["meta"]["RELRSP2"]["NIWL"] == 46
        assert -0.00001 < af["meta"]["RELRSP2"]["TKMIN"] < 0.00001
        assert 0.29999 < af["meta"]["RELRSP2"]["TKMAX"] < 0.30001

        # timestamps
        assert np.allclose(62000.1 + t[1:], af["mjd"])
        assert len(af["reset_mjd"]) == 1
        assert 62008.59 < af["reset_mjd"][0] < 62008.61

        # residual
        assert 0.999 < af["RESID"][1, 0] / var**0.5 < 1.001

        # thickness data
        assert np.shape(af["thickness"]) == (10, 2, 2)
        for j in range(10):
            aft = af["thickness"][j].ravel() - 0.02 * (j + 1)
            assert np.all(np.abs(aft) < 0.004)

        # relative response
        print("0, 4 ->", rr2[0, 4, :, :])
        print("1, 4 ->", rr2[1, 4, :, :])
        rr, dq = get_relative_response(af, 62004.0, 0.62, verbose=True)
        assert np.shape(rr) == (4088, 4088)
        assert np.shape(dq) == (4088, 4088)
        assert np.all(dq[512::1024, 512::1024] == 0)
        assert np.allclose(
            rr[512::1024, 512::1024],
            np.array(
                [
                    [0.91736, 0.92374, 0.94001, 0.94987],
                    [0.92219, 0.92825, 0.94332, 0.95159],
                    [0.93638, 0.94092, 0.94626, 0.95092],
                    [0.94543, 0.94797, 0.94938, 0.95069],
                ]
            ),
            atol=3.0e-4,
        )

        # now test some weird behaviors
        rr, dq = get_relative_response(af, 62009.0, 0.62, verbose=True)
        assert 0.899 < np.median(rr) < 0.902
        afc = copy.deepcopy(af.tree)
        afc["reset_mjd"].append(62020.0)
        with pytest.raises(ValueError, match=r".*Insufficient calibrations in this decon cycle.*"):
            get_relative_response(afc, 62022.0, 0.62, verbose=True)

        # go beyond monochromatic
        rr2, dq2 = get_relative_response_led(af, 62004.0, 1)
        print(np.amax(np.abs(rr2 - rr)))
        assert 0.945 < np.median(rr2) < 0.95
        assert np.shape(rr2) == (4088, 4088)
        assert np.shape(dq2) == (4088, 4088)
        assert np.allclose(
            rr2[512::1024, 512::1024],
            np.array(
                [
                    [0.92046222, 0.92704093, 0.9425025, 0.95131275],
                    [0.92661604, 0.93301675, 0.94727129, 0.95435917],
                    [0.94150907, 0.9466137, 0.95145839, 0.95487246],
                    [0.95009905, 0.95336872, 0.9544507, 0.95458314],
                ]
            ),
            atol=3.0e-4,
        )
        del rr2, dq2

        # masking some values
        rr3, dq3 = get_relative_response(
            af, 62009.0, 0.62, resid_cut_scale=0.0, resid_cut_floor=1.01 * var**0.5
        )
        assert 0.89 < np.median(rr3) < 0.9
        assert np.count_nonzero(dq3) == 12533808


def test_exc(tmp_path):
    """Test exception with too-short file."""

    fn = str(tmp_path) + "/temp.csv"
    with open(fn, "w") as f:
        f.write("ObsTime,EUValue\n")
        f.write("2026-11-24T23:59:59.605,0.0\n")

    with pytest.raises(ValueError):
        MnemonicTable(fn)

    with pytest.raises(ValueError):
        get_relative_response_led({}, 62000.0, 3, model="ask an alien species to help")
