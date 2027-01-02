"""Integrated noise & linearity test."""

import json
import os
import warnings
from pathlib import Path

import asdf
import numpy as np
import pytest
from astropy.io import fits
from numpy.random import RandomState
from scipy.optimize import curve_fit
from solid_waffle.histograms import main as hist_main
from solid_waffle.linearity_resample import resample_from_dict
from solid_waffle.linearity_run import build_linearity_file, get_clipmean_cube, get_gw_mask, get_median_cube
from solid_waffle.noise_run import run_noise

LINEARITY_JSON = """{
"SCA": 6,
"RAMPS": [
{
  "FORMAT": 6,
  "FILE": "$TMPDIR/99999999_data_hiflat_001.fits",
  "START": 1,
  "NRAMP": 3,
  "TSTART": 2
},
{
  "FORMAT": 6,
  "FILE": "$TMPDIR/99999999_data_loflat_001.fits",
  "START": 1,
  "NRAMP": 3,
  "TSTART": 2
},
{
  "FORMAT": 6,
  "FILE": "$TMPDIR/99999999_data_dark_001.fits",
  "START": 1,
  "NRAMP": 4,
  "TSTART": 2
}
],
"DARK": -1,
"TFRAME": 3.16,
"P_ORDER": 5,
"OUTPUT": "$TMPDIR/roman_wfi_linearitylegendre_DUMMY99999999_SCA06.asdf",
"SIGN": 1,
"SLOPECUT": 0.25,
"BIAS":
  {
    "FILE": "$TMPDIR/noiseprop.fits"
  },
"NEGATIVEPAD": 500,
"N_WORKERS_LINEARITY": 2
}
"""


def test_gw_mask(tmp_path):
    """Test for Guide Window files."""

    tmp_path = str(tmp_path)

    # first build files
    im = np.zeros((4096, 4096), dtype=np.uint8)
    for j in range(2):
        q = fits.PrimaryHDU(im)
        q.header["GS_XMIN"] = 1024 + 512 * j
        q.header["GS_XMAX"] = 1040 + 512 * j
        q.header["GS_YMIN"] = 3072
        q.header["GS_YMAX"] = 3088
        q.writeto(tmp_path + f"/f{j:1d}.fits")
    del im

    # check a couple examples
    flist = [tmp_path + "/f0.fits", tmp_path + "/f1.fits"]
    target = np.zeros((4096, 4096), dtype=bool)
    target[3071:3089, 1023:1041] = True
    assert np.all(get_gw_mask([flist[0]], row=False, col=False) == target)
    target[3071:3089, 1535:1553] = True
    assert np.all(get_gw_mask(flist, row=False, col=False) == target)
    target[3072:3088, :] = True
    assert np.all(get_gw_mask(flist, col=False) == target)
    target[:, 1024:1040] = True
    target[:, 1536:1552] = True
    assert np.all(get_gw_mask(flist) == target)

    # cleanup
    for j in range(2):
        Path(tmp_path + f"/f{j:1d}.fits").unlink()

    # test continuing
    with pytest.warns(UserWarning, match=r".*Guide window: not a FITS file, skipping .*"):
        x = get_gw_mask(["oops.unrecognizedextension"])
    assert not x


def _f(x, *p):
    """10-Gaussian fitting function."""

    e = np.zeros_like(x)
    for j in range(0, 30, 3):
        e[:] += p[j] * np.exp(-((x - p[j + 1]) ** 2) / 2.0 / p[j + 2] ** 2)
    return e


def test_intlin(tmp_path):
    """Generate some sample files and fit them."""

    tmp_path = str(tmp_path)
    rng = RandomState(20160217)

    # parameters
    nch = 32  # number of channels
    nside = 4096  # side length of array
    nb = 4  # number of border reference pixels
    ndark = 4  # number of darks
    n_loflat = 3  # number of low-intensity flats
    n_hiflat = 3  # number of high-intensity flats
    nt = 11  # number of time slices
    g = 1.5  # gain in e/DN
    refsig = 28000  # reference level in DN
    amp_1f = 0.8
    amp_1f_uncorr = 0.3
    m_ref = 0.6
    c_ref = 0.2
    tfr = 3.16  # time per frame

    # make "truth" information
    _s = np.linspace(0, nside - 1, nside).astype(np.float32)
    x, y = np.meshgrid(_s, _s)
    del _s
    reset_level = (5000.0 + 20.0 * np.sin(np.pi * x / 128) + rng.normal(0.0, 10.0, (nside, nside))).astype(
        np.float32
    )  # DN
    read = rng.uniform(6.0, 9.0, (nside, nside)).astype(np.float32)  # DN, per read
    refread = rng.uniform(2.0, 3.0, (nside, nside // nch)).astype(np.float32)  # DN, per read, ref signal
    intensity = (
        5000.0 * np.exp(-(np.hypot(x - 600, y - 3100) ** 2) / 1.0e8) + rng.uniform(0.0, 25.0, (nside, nside))
    ).astype(np.float32)  # linearized DN per read
    dark = 1.0e-6 * 1.0e8 ** (rng.uniform(0.0, 1.0, (nside, nside)) ** 32)
    scale = (
        8.0e4 * np.exp((np.hypot(x - 2200, y - 3800) ** 2) / 1.0e8) + rng.uniform(0.0, 150.0, (nside, nside))
    ).astype(np.float32)  # scale for linearity curve

    # turn off sensitivity of reference pixels
    for x in [intensity, dark]:
        x[:nb, :] = x[-nb:, :] = 0.0
        x[:, :nb] = x[:, -nb:] = 0.0

    # the linearity mapping is:
    # S_obs = Reset + scale * (1 - exp(-S_lin / scale))
    # This way there is an analytic expectation for how it gets inverted.

    # Now build everything:
    cleanuplist = []
    for x in [("dark", ndark, 0.0), ("loflat", n_loflat, 0.1), ("hiflat", n_hiflat, 1.0)]:
        for sq in range(x[1]):
            # signal
            data = np.zeros((1, nt, nside, nside + nside // nch), dtype=np.uint16)
            data[0, :, :, nside:] = refsig
            q__g = rng.normal(0.0, 25.0, (nside, nside)).astype(np.float32)  # charge/gain in DN_lin
            for t in range(nt):
                q__g[:, :] += rng.poisson(intensity * x[2] + dark) / g  # add new signal
                signal = reset_level + scale * (1.0 - np.exp(-q__g / scale))

                # add some read and 1/f noise
                w = nside // nch
                noise = np.zeros((nside, nside + w), dtype=np.float32)
                noise[:, :nside] = read * rng.normal(0.0, 1.0, (nside, nside))
                noise[:, nside:] = refread * rng.normal(0.0, 1.0, (nside, w))
                for i in range(nch + 2):
                    # first make the 1/f noise realizations
                    le = nside * w
                    _x = np.zeros(2 * le, dtype=np.complex128)
                    _x[1:le] = (
                        rng.normal(0.0, 1.0, le - 1) + 1j * rng.normal(0.0, 1.0, le - 1)
                    ) / np.linspace(1, le - 1, le - 1) ** 0.5
                    s = np.fft.fft(_x)[:le].real.reshape((nside, w))
                    sflip = s[:, ::-1]

                    # uncorrelated across channels
                    if i < nch:
                        noise[:, i * w : (i + 1) * w] += amp_1f_uncorr * (sflip if i % 2 else s)
                    # correlated across channels
                    if i == nch:
                        for j in range(nch):
                            noise[:, j * w : (j + 1) * w] += amp_1f * (sflip if j % 2 else s)
                        noise[:, nside:] += amp_1f * m_ref * s
                    # reference output only
                    if i == nch + 1:
                        noise[:, nside:] += amp_1f * c_ref * s

                # now fill in both the science and reference channels
                data[0, t, :, :nside] = np.clip(signal + noise[:, :nside], 0, 65535).astype(np.uint16)
                data[0, t, :, nside:] = np.clip(refsig + noise[:, nside:], 0, 65535).astype(np.uint16)

            fn = tmp_path + f"/99999999_data_{x[0]:s}_{sq+1:03d}.fits"
            if x[0] == "dark" and sq == 1:
                fitsfile = fits.HDUList(
                    [fits.PrimaryHDU(), fits.ImageHDU(data), fits.ImageHDU(np.zeros((2, 2)), name="CONFIG")]
                )
                fitsfile["CONFIG"].header["ORIGFILE"] = "test_this_didnt_actually_exist_haha.asdf"
                fitsfile[0].header["T_START"] = "2026-11-29T22:48:58.308"
            else:
                fitsfile = fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(data)])
            if x[0] == "loflat":
                fitsfile[0].header["RCS_LED"] = 2
                fitsfile[0].header["RCS_CTS"] = 100
            fitsfile[0].header["TGROUP"] = tfr
            fitsfile.writeto(fn, overwrite=True)
            print(
                "-->",
                fn,
                np.median(data[0, :, :, :nside], axis=(-2, -1)),
                (
                    np.percentile(data[0, :, :, :nside], 75, axis=(-2, -1))
                    - np.percentile(data[0, :, :, :nside], 25, axis=(-2, -1))
                )
                / 1.349,
            )
            cleanuplist.append(f"data_{x[0]:s}_{sq+1:03d}")

    # make histograms
    hist_main(
        [
            None,
            "-f",
            "6",
            "-i",
            tmp_path + "/99999999_data_loflat_001.fits",
            "-o",
            tmp_path + "/hist.dat",
            "-n",
            "3",
        ]
    )
    # do a fit
    p0 = np.zeros(30)
    for j in range(10):
        p0[3 * j] = 20000 * np.exp(-0.1 * j)
        p0[3 * j + 1] = 5300 + 320 * j
        p0[3 * j + 2] = (80 + 20 * j) / 2.355
    p, _ = curve_fit(_f, np.linspace(0, 65535, 65536), np.loadtxt(tmp_path + "/hist.dat")[:, 1], p0=p0)
    p_true = p.reshape((10, 3))
    p_target = np.array(
        [
            [18526.87417942, 5312.12203703, 33.7895383],
            [15695.23260185, 5636.60580996, 39.87963484],
            [13466.77768214, 5960.25377882, 46.46268855],
            [11784.98963044, 6283.56822037, 53.05864227],
            [10274.62231324, 6606.478787, 61.19831133],
            [9094.24783828, 6930.87216767, 69.82947419],
            [8327.41713657, 7256.36065134, 77.77538278],
            [7840.51518358, 7584.20804014, 81.97083429],
            [7606.09658501, 7911.61062761, 88.12513192],
            [7242.42816931, 8220.85040465, 71.39089904],
        ]
    )
    diff = np.abs(p_true - p_target)
    assert np.all(diff[:, 0] < 500)
    assert np.all(diff[:, 1] < 500)
    assert np.all(diff[:, 2] < 25)

    os.remove(tmp_path + "/hist.dat")

    # ... and now we can run the noise script
    run_noise(
        {
            "-f": 6,
            "-i": tmp_path + "/99999999_data_dark_001.fits",
            "-o": tmp_path + "/noiseprop.fits",
            "-n": 4,
            "-t": 1,
            "-cd": 6.0,
            "-rh": 7,
            "-tn": 11,
            "-ro": True,
        },
        verbose=True,
    )

    # now let's look at the file
    with fits.open(tmp_path + "/noiseprop.fits") as nf:
        assert nf[0].header["ORIG0001"] == "99999999_data_dark_001.fits"
        assert nf[0].header["ORIG0002"] == "test_this_didnt_actually_exist_haha.asdf"
        assert nf[0].header["ORIG0003"] == "99999999_data_dark_003.fits"
        assert nf[0].header["ORIG0004"] == "99999999_data_dark_004.fits"

        # bias/reset stuff
        bias = nf["NOISE"].data[nf["NOISE"].header["BIAS"]]
        assert 4910.0 < np.percentile(bias, 1.0) < 4980.0
        assert 5020.0 < np.percentile(bias, 99.0) < 5090.0
        assert 15.0 < np.median(nf["NOISE"].data[nf["NOISE"].header["RESET"]]) < 30.0
        assert 9.0 < np.median(nf["NOISE"].data[nf["NOISE"].header["CDS"]]) < 11.0
        assert 4.0 < np.median(nf["NOISE"].data[nf["NOISE"].header["TNOISE"]]) < 6.0

        # because of the small number of realizations, there is spurious low CDS / high total noise
        assert 500000 < np.count_nonzero(nf["NOISE"].data[nf["NOISE"].header["LCDSHTN"]]) < 1000000

        # darks
        assert 15.0 < np.percentile(dark / tfr, 99.9) < 20.0
        assert -1.0e-3 < np.percentile(dark / tfr, 0.1) < 1.0e-3

        nh = nf["NOISE"].header
        dk1 = nf["NOISE"].data[nh["DARK1"]]
        print("DARK1")
        assert 5.0 < np.percentile(dark / tfr - dk1, 99.9) < 10.0
        assert 1 < np.median(nf["NOISE"].data[nh["DARK1ERR"]]) < 2
        assert -7.0 < np.percentile(dark / tfr - dk1, 0.1) < -5.0
        print("DARK2")
        dk2 = nf["NOISE"].data[nh["DARK2"]]
        for x in [dk2, dark / tfr, dark / tfr - dk2]:
            print(np.percentile(x, 0.1), np.percentile(x, 99.9))
        assert 0.1 < np.median(nf["NOISE"].data[nh["DARK2ERR"]]) < 0.2
        assert 4.0 < np.percentile(dark / tfr - dk2, 99.9) < 7.0
        assert -0.8 < np.percentile(dark / tfr - dk2, 0.1) < -0.5

        # some assertions
        assert 3.15 < nh["TGROUP"] < 3.17
        assert 3.15 < nh["TDARK1"] < 3.17
        assert 31.5 < nh["TDARK2"] < 31.7
        assert 0.001 < nh["PCA0_AMP"] < 10
        assert 0.4 < nh["C_PINK"] < 1.0
        assert 0.3 < nh["U_PINK"] / nh["C_PINK"] < 0.8

        # power spectrum
        assert np.shape(nf["PS"].data) == (35, 552960)
        var = np.sum(nf["PS"].data, axis=1)
        assert np.all(var[:32] > 52.0)
        assert np.all(var[:32] < 55.0)
        assert 6.0 < var[32] < 10.0
        assert 20.0 < var[33] < 30.0
        assert 6.0 < var[34] < 10.0

        # check the histogram adds up
        assert np.sum(nf["NOISEHIST"].data) == nside**2

        # AMP33
        assert np.all(np.abs(nf["AMP33"].data[0] - refsig) < 5.0)
        assert np.shape(nf["AMP33"].data) == (2, 4096, 128)
        assert 0.45 < nf["AMP33"].header["M_PINK"] < 0.75
        assert nf["AMP33"].header["RU_PINK"] < 0.3
        assert 2.0 < np.median(nf["AMP33"].data[1]) < 3.0

    # cubes
    flist_hi = [tmp_path + f"/99999999_data_hiflat_{i:03d}.fits" for i in range(1, 4)]
    cube1 = get_clipmean_cube(flist_hi, fileformat=6, xmin=512, xmax=768, tstart=2, tend=10, sign=1)
    cube2 = get_median_cube(flist_hi, fileformat=6, xmin=512, xmax=768, tstart=2, tend=10, sign=1)
    assert 22600 < np.median(cube1[4]) < 22700
    assert 22600 < np.median(cube2[4]) < 22700
    assert 0.25 < np.abs(np.median(cube1[4]) - np.median(cube2[4])) < 4.25
    assert 34 < np.percentile(cube2 - cube1, 75) - np.percentile(cube2 - cube1, 25) < 37

    # linearity test
    for q in range(4):
        if q == 0:
            with open(tmp_path + "/linearity.json", "w") as fl:
                fl.write(LINEARITY_JSON.replace(r"$TMPDIR", tmp_path))
            build_linearity_file(tmp_path + "/linearity.json")
        elif q == 1:
            build_linearity_file(json.loads(LINEARITY_JSON.replace(r"$TMPDIR", tmp_path)))
        elif q == 2:
            build_linearity_file(
                json.loads(LINEARITY_JSON.replace(r"$TMPDIR", tmp_path))
                | {"WEIGHT_ALPHA": 0.001, "WEIGHT_BETA": 1.0}
            )  # 0.001 is pretty extreme, but I'm doing this so we can see the changes in the fit
        else:
            # q == 3
            build_linearity_file(
                json.loads(LINEARITY_JSON.replace(r"$TMPDIR", tmp_path))
                | {"FLUXRATIO": [[1, 0, 0.125]], "STOP": 16}
            )  # the correct ratio is 0.1, this is designed to force a specific bias we can detect

        with asdf.open(tmp_path + "/roman_wfi_linearitylegendre_DUMMY99999999_SCA06.asdf") as af, fits.open(
            tmp_path + "/roman_wfi_linearitylegendre_DUMMY99999999_SCA06.fits"
        ) as ff:
            # shapes
            for leaf in ["Smax", "Smin", "Sref", "dark", "dq", "maxerr"]:
                assert np.shape(af["roman"][leaf]) == (4096, 4096)
            assert np.shape(af["roman"]["data"]) == (6, 4096, 4096)
            assert np.shape(af["roman"]["ramperr"]) == (3, 4096, 4096)

            # check modified weights
            if q == 2:
                pinfo = af["roman"]["processinfo"]
                print(pinfo["weights"] + 0.0)
                print(pinfo["firstpassfluxes"] + 0.0)
                print(pinfo["meansamples"] + 0.0)
                aref = np.array(
                    [1.6565877e04, 1.8370801e04, 1.3255306e03, 5.7246033e01, 3.6653282e01, -3.2119486e00],
                    dtype=np.float32,
                )
                assert np.all(
                    np.abs(np.median(af["roman"]["data"], axis=(-2, -1)) - aref) < 0.05 * np.abs(aref) + 0.5
                )
                assert np.allclose(pinfo["firstpassfluxes"], np.array([2883, 314, 0]), atol=1.5)
                assert np.allclose(
                    pinfo["meansamples"], np.array([8.98334157, 8.98288828, 4.63121694]), atol=0.1
                )
                continue

            # now check modified linearity from forcing a flux ratio
            if q == 3:
                with warnings.catch_warnings():
                    warnings.filterwarnings(
                        "ignore", message=".*invalid value encountered in divide.*", category=RuntimeWarning
                    )
                    ratio = af["roman"]["pflat"][0, :, :512] / af["roman"]["pflat"][1, :, :512]
                print("percentiles", np.nanpercentile(ratio, 10), np.nanpercentile(ratio, 90))
                assert np.nanpercentile(ratio, 10) > 7.995
                assert np.nanpercentile(ratio, 90) < 8.005

                pmed = np.median(af["roman"]["pflat"][:, :, :512], axis=(-2, -1))
                medcoefs = np.median(af["roman"]["data"][:, :, :512], axis=(-2, -1))
                print(pmed, medcoefs)
                assert 720 < pmed[0] < 730
                assert 7.99 < pmed[0] / pmed[1] < 8.01
                assert 1.2e4 < medcoefs[0] < 1.3e4
                assert 1.2e4 < medcoefs[1] < 1.3e4
                assert 550 < medcoefs[2] < 700

                continue

            # now all the tests of the output
            assert 33500 < np.median(af["roman"]["Smax"]) < 33650
            assert (
                1400 < np.percentile(af["roman"]["Smax"], 75) - np.percentile(af["roman"]["Smax"], 25) < 1560
            )
            assert 4490 < np.median(af["roman"]["Smin"]) < 4510
            assert (
                28.0 < np.percentile(af["roman"]["Smin"], 75) - np.percentile(af["roman"]["Smin"], 25) < 35.0
            )
            assert 4990 < np.median(af["roman"]["Sref"]) < 5010
            assert (
                28.0 < np.percentile(af["roman"]["Smin"], 75) - np.percentile(af["roman"]["Smin"], 25) < 35.0
            )
            assert 30.0 < np.median(af["roman"]["maxerr"]) < 38.0
            assert 50000 < np.count_nonzero(af["roman"]["dq"]) < 100000
            assert -0.003 < np.median(af["roman"]["dark"]) < 0.003
            assert 0.1 < np.percentile(af["roman"]["dark"], 75) - np.percentile(af["roman"]["dark"], 25) < 0.4

            # polynomial coefficients
            aref = np.array(
                [1.6043578e04, 1.7696527e04, 1.2322935e03, 9.3197868e01, 1.5366711e01, -1.0441194e00],
                dtype=np.float32,
            )
            assert np.all(
                np.abs(np.median(af["roman"]["data"], axis=(-2, -1)) - aref) < 0.05 * np.abs(aref) + 0.5
            )

            # pflat
            pflat = np.median(af["roman"]["pflat"], axis=(-2, -1))
            assert 900 < pflat[0] < 1100
            assert 90 < pflat[1] < 110
            assert -0.1 < pflat[2] < 0.1

            # metadata
            meta = af["roman"]["meta"]
            assert meta["instrument"]["detector"] == "WFI06"
            assert meta["instrument"]["name"] == "WFI"
            assert meta["origin"] == "PIT - solid-waffle"
            assert meta["reftype"] == "LINEARITYLEGENDRE"
            assert meta["telescope"] == "ROMAN"
            for _x in ["author", "date", "description", "pedigree", "useafter"]:
                assert meta[_x] is not None
            assert meta["rcs_led"] == [-1, 2, -1]
            assert np.allclose(np.array(meta["rcs_flux"]), np.array([-1, 100, -1]))

            # source files
            assert meta["script"]["P_ORDER"] == 5  # just spot-checking the script is here
            assert len(meta["source_files"]) == 3
            assert meta["source_files"][-1] == [
                "99999999_data_dark_001.fits",
                "test_this_didnt_actually_exist_haha.asdf",
                "99999999_data_dark_003.fits",
                "99999999_data_dark_004.fits",
            ]

            # weighting information
            pinfo = af["roman"]["processinfo"]
            assert np.allclose(pinfo["weights"], np.ones(3))
            assert np.allclose(pinfo["firstpassfluxes"], np.array([2883, 314, 0]), atol=1.5)
            assert np.allclose(pinfo["meansamples"], np.array([8.98334157, 8.98288828, 4.63121694]), atol=0.1)

            # timestamps
            assert len(meta["mjd"]) == 3
            assert not np.isfinite(meta["mjd"][2][0])
            assert not np.isfinite(meta["mjd"][2][2])
            assert not np.isfinite(meta["mjd"][2][3])
            assert 61373.945 < meta["mjd"][2][1] < 61373.955

            # ASDF - FITS output consistency
            assert np.allclose(af["roman"]["data"], ff[0].data[:6], rtol=1.0e-6)
            for sl, leaf in enumerate(["Smin", "Sref", "Smax", "maxerr", "dq"]):
                print(sl, leaf)
                if sl == 3:
                    c = np.clip(np.round(ff[0].data[6 + sl]), 0, 65535).astype(np.int16) - af["roman"][
                        leaf
                    ].astype(np.int16)
                    assert np.all(np.abs(c) <= 1)
                else:
                    assert np.allclose(af["roman"][leaf], ff[0].data[6 + sl])
            for ll in range(6):
                assert ff[0].header[f"SLICE{ll+1:03d}"] == f"Legendre coef L={ll:d}"
            assert ff[0].header["SLICE007"] == "min signal in fit"
            assert ff[0].header["SLICE008"] == "ref signal in fit (usually bias level; slope=1)"
            assert ff[0].header["SLICE009"] == "max signal in fit"
            assert ff[0].header["SLICE010"] == "max error"
            assert ff[0].header["SLICE011"][:7] == "quality"
            assert np.allclose(af["roman"]["pflat"], ff["PFLAT"].data, rtol=1.0e-6)

        if q == 0:
            # resampling test
            asdf.AsdfFile({"roman": {"data": np.full((4096, 4096), 10.0, dtype=np.float32)}}).write_to(
                tmp_path + "/roman_wfi_read_DUMMY99999999_SCA06.asdf"
            )
            asdf.AsdfFile({"roman": {"data": np.full((4096, 4096), 1.75, dtype=np.float32)}}).write_to(
                tmp_path + "/roman_wfi_gain_DUMMY99999999_SCA06.asdf"
            )
            os.makedirs(tmp_path + "/resampling")
            newval, outfiles = resample_from_dict(
                json.loads(LINEARITY_JSON.replace(r"$TMPDIR", tmp_path)),
                2027,
                tmp_path + "/resampling",
                max_workers=2,
                nmax=4,
                maxframes=4,
                extractfirst=True,
            )
            print(tmp_path + "/resampling")
            print(newval)
            print(outfiles)

            assert newval == {
                "SCA": 6,
                "RAMPS": [
                    {
                        "FORMAT": 1,
                        "FILE": f"{tmp_path}/resampling/99999999_data_hiflat_001.fits",
                        "START": 1,
                        "NRAMP": 3,
                        "TSTART": 2,
                    },
                    {
                        "FORMAT": 1,
                        "FILE": f"{tmp_path}/resampling/99999999_data_loflat_001.fits",
                        "START": 1,
                        "NRAMP": 3,
                        "TSTART": 2,
                    },
                    {
                        "FORMAT": 1,
                        "FILE": f"{tmp_path}/resampling/99999999_data_dark_001.fits",
                        "START": 1,
                        "NRAMP": 4,
                        "TSTART": 2,
                    },
                ],
                "DARK": -1,
                "TFRAME": 3.16,
                "P_ORDER": 5,
                "OUTPUT": f"{tmp_path}/roman_wfi_linearitylegendre_DUMMY99999999_SCA06_RESAMPLED.asdf",
                "SIGN": 1,
                "SLOPECUT": 0.25,
                "BIAS": {"FILE": f"{tmp_path}/noiseprop.fits"},
                "NEGATIVEPAD": 500,
                "N_WORKERS_LINEARITY": 2,
            }

            assert outfiles == [
                f"{tmp_path}/resampling/99999999_data_hiflat_001.fits",
                f"{tmp_path}/resampling/99999999_data_hiflat_002.fits",
                f"{tmp_path}/resampling/99999999_data_hiflat_003.fits",
                f"{tmp_path}/resampling/99999999_data_loflat_001.fits",
            ]

            # cleanup resampling
            Path(tmp_path + "/roman_wfi_read_DUMMY99999999_SCA06.asdf").unlink()
            Path(tmp_path + "/roman_wfi_gain_DUMMY99999999_SCA06.asdf").unlink()
            for ir, ofile in enumerate(outfiles):
                with fits.open(ofile) as f:
                    assert np.shape(f[0].data) == (4, 4096, 4224)
                    medval = np.median(f[0].data[:, 512:640, 2048:2176], axis=(-2, -1))
                    print(medval)
                    if ir < 3:
                        assert np.allclose(medval, np.array([5012, 8038, 10951, 13760]), atol=30.0)
                    else:
                        assert np.allclose(medval, np.array([5012, 5320, 5625, 5930]), atol=30.0)
                    if ir == 0:
                        prev = np.copy(f[0].data[:, 512:640, 2048:2176])
                    if ir == 1:
                        diff = f[0].data[:, 512:640, 2048:2176].astype(np.int32) - prev.astype(np.int32)
                        diff = (
                            np.percentile(diff, 75, axis=(-2, -1)) - np.percentile(diff, 25, axis=(-2, -1))
                        ) / 1.349
                        assert np.allclose(diff**2, np.array([198, 3429, 6409, 8864]), rtol=0.1)
                Path(ofile).unlink()

    # test linearity exceptions
    with pytest.raises(ValueError):
        build_linearity_file(
            json.loads(
                LINEARITY_JSON.replace(r"$TMPDIR", tmp_path).replace(r"noiseprop.fits", r"noiseprop.xlsx")
            )
        )

    # test noise exceptions
    with pytest.raises(ValueError):
        run_noise(
            {
                "-f": 6,
                "-o": tmp_path + "/noiseprop.fits",
                "-n": 4,
                "-t": 1,
                "-cd": 6.0,
                "-rh": 7,
                "-tn": 11,
                "-ro": True,
            },
            verbose=True,
        )
    with pytest.raises(ValueError):
        run_noise(
            {
                "-f": 6,
                "-i": tmp_path + "/99999999_data_dark_001.fits",
                "-n": 4,
                "-t": 1,
                "-cd": 6.0,
                "-rh": 7,
                "-tn": 11,
                "-ro": True,
            },
            verbose=True,
        )
    with pytest.raises(ValueError):
        run_noise(
            {
                "-f": 6,
                "-i": tmp_path + "/99999999_data_dark_001.fits",
                "-o": tmp_path + "/noiseprop.fits",
                "-n": 20,
                "-t": 1,
                "-cd": 6.0,
                "-rh": 7,
                "-tn": 11,
                "-nch": 32,
                "-ro": True,
            },
            verbose=True,
        )

    # cleanup
    for f in cleanuplist:
        print("<<", f)
        os.remove(tmp_path + "/99999999_" + f + ".fits")
