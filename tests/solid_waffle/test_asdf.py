import os
from contextlib import chdir

import asdf
import astropy.units as u_ap
import numpy as np
import pytest
import requests
import yaml
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS
from solid_waffle import asdf_to_fits


def test_tvac(tmp_path):
    """Test the TVAC format. This makes ASDF files with only the fields needed for this test."""

    os.makedirs(tmp_path / "IN")

    _s = np.linspace(0, 4095, 4096).astype(np.float32)
    x, y = np.meshgrid(_s, _s)
    datacubes = []
    for ifile in range(3):
        data = np.zeros((5, 4096, 4224), dtype=np.uint16)
        data[0, :, :4096] = np.round(
            4500 + 200 * np.cos(0.01 * x) + (0.01 + 0.003 * ifile) * np.hypot(x - 1000, y - 3500)
        )
        for j in range(1, 5):
            data[j, :, :4096] = data[0, :, :4096] + np.round(j * (80 + 2 * ifile + x / 100 + y / 300))
        for j in range(5):
            data[j, :, -128:] = np.round(18100 - 100 * np.exp(-0.03 * (y[:, 0] % 256))).astype(np.uint16)[
                :, None
            ]
        for j in range(5):
            print(
                np.amin(data[j, :, :4096]),
                np.amax(data[j, :, :4096]),
                np.amin(data[j, :, -128:]),
                np.amax(data[j, :, -128:]),
            )
        datacubes.append(data)

        # save in a file
        asdf.AsdfFile(
            {
                "roman": {
                    "meta": {"exposure": {"frame_time": 3.15}},
                    "data": data[1:, :, :4096],
                    "reference_read": data[None, 1, :, :4096],
                    "reset_reads": data[None, 0, :, :4096],
                    "amp33": data[1:, :, -128:],
                    "amp33_reference_read": data[None, 1, :, -128:],
                    "amp33_reset_reads": data[None, 0, :, -128:],
                }
            }
        ).write_to(str(tmp_path) + f"/IN/im{ifile+1:02d}.asdf")

    asdf_to_fits.main(input_dir=str(tmp_path) + "/IN", output_dir=str(tmp_path) + "/OUT", format="wfi_tvac")

    # check that the outputs exist
    for ifile in range(3):
        ofile = str(tmp_path) + f"/OUT/im{ifile+1:02d}_asdf_to.fits"
        with fits.open(ofile) as f:
            assert np.all(f[0].data == datacubes[ifile][1:, :, :])
            assert 3.149 < f[0].header["TGROUP"] < 3.151
            assert 3.149 < f[0].header["TFRAME"] < 3.151

        os.remove(ofile)

    asdf_to_fits.main(
        input_dir=str(tmp_path) + "/IN", output_dir=str(tmp_path) + "/OUT", format="wfi_tvac_rst"
    )

    # check that the outputs exist
    for ifile in range(3):
        ofile = str(tmp_path) + f"/OUT/im{ifile+1:02d}_asdf_to.fits"
        with fits.open(ofile) as f:
            assert np.all(f[0].data == datacubes[ifile])
            assert 3.149 < f[0].header["TGROUP"] < 3.151
            assert 3.149 < f[0].header["TFRAME"] < 3.151

            assert f["CONFIG"].header["ORIGFILE"] == f"im{ifile+1:02d}.asdf"
            ydict = yaml.safe_load("".join(f["CONFIG"].data["config"]))
            assert ydict["roman"]["data"]["shape"] == [4, 4096, 4096]

            print(f["CONFIG"].header)
            print(yaml.safe_load("".join(f["CONFIG"].data["config"])))

        os.remove(ofile)


def tflight(tmp_path, v):
    """Test the flight engineering format. This makes ASDF files with only the fields needed for this test."""

    data_encoding_offset = 4000

    os.makedirs(tmp_path / "IN", exist_ok=True)

    _s = np.linspace(0, 4095, 4096).astype(np.float32)
    x, y = np.meshgrid(_s, _s)
    datacubes = []
    for ifile in range(3):
        data = np.zeros((5, 4096, 4224), dtype=np.uint16)
        data[0, :, :4096] = np.round(
            4500 + 200 * np.cos(0.01 * x) + (0.01 + 0.003 * ifile) * np.hypot(x - 1000, y - 3500)
        )
        for j in range(1, 5):
            data[j, :, :4096] = data[0, :, :4096] + np.round(j * (80 + 2 * ifile + x / 100 + y / 300))
        for j in range(5):
            data[j, :, -128:] = np.round(18100 - 100 * np.exp(-0.03 * (y[:, 0] % 256))).astype(np.uint16)[
                :, None
            ]
        for j in range(5):
            print(
                np.amin(data[j, :, :4096]),
                np.amax(data[j, :, :4096]),
                np.amin(data[j, :, -128:]),
                np.amax(data[j, :, -128:]),
            )
        datacubes.append(data)

        _offset = (
            np.int32(0) if v == 3 else data[0].astype(np.int32) - data_encoding_offset
        )  # subtract except in one case
        subdata = np.zeros_like(data[1:])
        for k in range(np.shape(subdata)[0]):
            subdata[k] = np.clip(
                data[k + 1, :, :].astype(np.int32) - _offset, 0, 65535
            )  # this test won't overflow but just in case

        # save in a file
        meta = {
            "exposure": {"frame_time": 3.15},
            "instrument": {"data_encoding_offset": data_encoding_offset},
        }
        if v == 1:
            meta["ephemeris"] = {
                "ephemeris_reference_frame": "EME2000",
                "spatial_x": 132775219.96924339,
                "spatial_y": 63420012.52327047,
                "spatial_z": 27394272.53116869,
                "time": 61334.78680555556,
                "type": "PREDICTED",
            }
        if v == 2:
            meta["exposure"] |= {
                "hga_move": False,
                "engineering_quality": "OK",
                "nresultants": 14,
                "read_pattern": [[1], [2], [3, 4, 5], [6, 7, 8], [9]],
                "start_time": Time("2026-10-21T18:52:45.013", format="isot"),
                "end_time": Time("2026-10-21T18:53:29.288", format="isot"),
            }
        if v == 3:
            meta["instrument"] |= {
                "l1_data_encoding_offset_removed": True,
                "l1_reference_read_added": True,
            }
        asdf.AsdfFile(
            {
                "roman": {
                    "meta": meta,
                    "data": subdata[:, :, :4096],
                    "reference_read": data[0, :, :4096],
                    "amp33": subdata[:, :, -128:],
                    "reference_amp33": data[0, :, -128:],
                }
            }
        ).write_to(str(tmp_path) + f"/IN/im{ifile+1:02d}.asdf")

    asdf_to_fits.main(input_dir=str(tmp_path) + "/IN", output_dir=str(tmp_path) + "/OUT", format="flight_eng")

    # check that the outputs exist
    for ifile in range(3):
        ofile = str(tmp_path) + f"/OUT/im{ifile+1:02d}_asdf_to.fits"
        with fits.open(ofile) as f:
            assert np.all(f[0].data == datacubes[ifile])
            assert 3.149 < f[0].header["TGROUP"] < 3.151
            assert 3.149 < f[0].header["TFRAME"] < 3.151

        os.remove(ofile)

    # test glob functionality
    asdf_to_fits.main(
        input_dir=str(tmp_path) + "/IN",
        output_dir=str(tmp_path) + "/OUT",
        fmatch="im?1.asdf",
        format="flight_eng",
    )
    for ifile in range(3):
        ofile = str(tmp_path) + f"/OUT/im{ifile+1:02d}_asdf_to.fits"
        if ifile + 1 == 1:
            os.remove(ofile)
        else:
            assert not os.path.exists(ofile)

    # another test for glob functionality
    asdf_to_fits.main(
        input_dir=str(tmp_path) + "/IN",
        output_dir=str(tmp_path) + "/OUT",
        fmatch="im0[13].asdf",
        format="flight_eng",
    )
    for ifile in range(3):
        ofile = str(tmp_path) + f"/OUT/im{ifile+1:02d}_asdf_to.fits"
        if ifile + 1 in [1, 3]:
            os.remove(ofile)
        else:
            assert not os.path.exists(ofile)

    # test directory functionality
    with chdir(tmp_path / "IN"):
        asdf_to_fits.main(fmatch="im02.asdf", format="flight_eng")
    ofile = str(tmp_path) + "/IN_fits_converted/im02_asdf_to.fits"
    with fits.open(ofile) as f:
        assert np.all(f[0].data == datacubes[1])
        assert 3.149 < f[0].header["TGROUP"] < 3.151
        assert 3.149 < f[0].header["TFRAME"] < 3.151

    # check OK if file already exists
    with chdir(tmp_path / "IN"):
        asdf_to_fits.main(fmatch="im02.asdf", format="flight_eng")
    ofile = str(tmp_path) + "/IN_fits_converted/im02_asdf_to.fits"
    with fits.open(ofile) as f:
        assert np.all(f[0].data == datacubes[1])
        assert 3.149 < f[0].header["TGROUP"] < 3.151
        assert 3.149 < f[0].header["TFRAME"] < 3.151

        # ephemeris test
        if v == 1:
            assert f[0].header["E_REF_FR"] == "EME2000"
            assert f[0].header.comments["E_REF_FR"] == "Ephemeris Reference Frame"
            assert 2.7394e7 < f[0].header["E_SP_Z"] < 2.7395e7
            assert f[0].header.comments["E_SP_Z"] == "Z Spatial Coordinate of Roman (km)"
            assert "velocity_x" not in f[0].header

        # exposure test
        if v == 2:
            assert not f[0].header["HGA_MOVE"]
            assert f[0].header.comments["HGA_MOVE"] == "High Gain Antenna (HGA) Movement"
            assert "type" not in f[0].header
            assert f[0].header["RDP0001"] == "[1]"
            assert f[0].header.comments["RDP0001"] == "Read Pattern 0001"
            assert f[0].header["RDP0002"] == "[2]"
            assert f[0].header.comments["RDP0002"] == "Read Pattern 0002"
            assert f[0].header["RDP0003"] == "[3, 4, 5]"
            assert f[0].header.comments["RDP0003"] == "Read Pattern 0003"
            assert f[0].header["RDP0004"] == "[6, 7, 8]"
            assert f[0].header.comments["RDP0004"] == "Read Pattern 0004"
            assert f[0].header["RDP0005"] == "[9]"
            assert f[0].header.comments["RDP0005"] == "Read Pattern 0005"
            assert f[0].header["T_START"][:17] == "2026-10-21T18:52:"
            assert f[0].header["T_END"][:17] == "2026-10-21T18:53:"

    # cleanup
    os.remove(ofile)


def test_flight(tmp_path):
    """Wrapper for flight tests."""

    for v in range(4):
        tflight(tmp_path, v)


@pytest.mark.filterwarnings(
    "ignore::asdf.exceptions.AsdfConversionWarning",
    "ignore::asdf.exceptions.AsdfPackageVersionWarning",
    "ignore:Card is too long, comment will be truncated\\.:astropy.io.fits.verify.VerifyWarning",
)
def test_l2(tmp_path):
    """L2 test, pulling a file from the pyimcom wiki."""

    tmp_path = str(tmp_path)
    os.makedirs(f"{tmp_path}/IN", exist_ok=True)
    os.makedirs(f"{tmp_path}/OUT", exist_ok=True)

    # get the file
    rp = requests.get(
        "https://github.com/Roman-HLIS-Cosmology-PIT/pyimcom/wiki/test-files/imdestripe/sim_L2_F184_1433_11.asdf"
    )
    rp.raise_for_status()
    with open(f"{tmp_path}/IN/test_l2.asdf", "wb") as file:
        file.write(rp.content)

    asdf_to_fits.main(input_dir=str(tmp_path) + "/IN", output_dir=str(tmp_path) + "/OUT", format="flight_eng")

    with fits.open(f"{tmp_path}/OUT/test_l2_asdf_to.fits") as f:
        w = WCS(f[0].header)
        pos = w.pixel_to_world(100, 4000)
        assert np.abs(pos.ra.to_value(u_ap.deg) - 8.8385322) < 1.0e-4
        assert np.abs(pos.dec.to_value(u_ap.deg) + 44.04153744) < 1.0e-4

        assert np.allclose(
            f[0].data[:4, :4],
            np.array(
                [
                    [0.05790043, 0.09205055, -0.0029425, -0.04290771],
                    [-0.14353943, 0.03483105, 0.06313133, -0.04456425],
                    [0.06539536, 0.02619219, 0.04458904, 0.08432007],
                    [-0.02932358, -0.05150986, 0.01990128, 0.11966324],
                ]
            ),
            atol=1.0e-3,
        )


@pytest.mark.filterwarnings(
    "ignore::asdf.exceptions.AsdfConversionWarning", "ignore::asdf.exceptions.AsdfPackageVersionWarning"
)
def test_l2_warning(tmp_path):
    """L2 test warning, pulling a file from the pyimcom wiki."""

    tmp_path = str(tmp_path)
    os.makedirs(f"{tmp_path}/IN", exist_ok=True)
    os.makedirs(f"{tmp_path}/OUT", exist_ok=True)

    # get the file
    rp = requests.get(
        "https://github.com/Roman-HLIS-Cosmology-PIT/pyimcom/wiki/test-files/imdestripe/sim_L2_F184_1433_11.asdf"
    )
    rp.raise_for_status()
    with open(f"{tmp_path}/IN/test_l2.asdf", "wb") as file:
        file.write(rp.content)

    try:
        _haslocwcs = asdf_to_fits._haslocwcs
        asdf_to_fits._haslocwcs = False
        with pytest.warns(UserWarning):
            asdf_to_fits.main(
                input_dir=str(tmp_path) + "/IN", output_dir=str(tmp_path) + "/OUT", format="flight_eng"
            )
    finally:
        asdf_to_fits._haslocwcs = _haslocwcs
