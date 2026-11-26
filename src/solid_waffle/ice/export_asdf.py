"""Tools to export ice models as ASDF files."""

import sys

import asdf
import numpy as np
from astropy.io import fits


def convert_one_sca(fits_file, chip):
    """Converts the minimal information from one SCA as an ASDF file.

    Parameters
    ----------
    fits_file : str
        The FITS ice file to read.
    chip : int
        Which chip to save (1..18).

    Returns
    -------
    asdf.AsdfFile
        The ASDF file.

    """

    with fits.open(fits_file) as ff:
        # get meta-information
        meta = {
            "chip": chip,
            "from_file": str(fits_file),
            "PRIMARY": dict(ff[0].header),
            "RELRSP2": dict(ff["RELRSP2"].header),
        }

        # remove stuff that doesn't apply to how we respaped the data
        del meta["RELRSP2"]["NAXIS"]
        del meta["RELRSP2"]["NAXIS1"]
        del meta["RELRSP2"]["NAXIS2"]
        del meta["RELRSP2"]["NAXIS3"]

        # general information
        nperaxis = meta["PRIMARY"]["NPERAXIS"]  # sides per axis
        istart = (chip - 1) * nperaxis**2
        iend = chip * nperaxis**2
        niwl = meta["RELRSP2"]["NIWL"]  # number of inverse wavelengths
        ntk = meta["RELRSP2"]["NTK"]  # number of thicknesses
        nt = len(ff["TIMESTMP"].data)

        # now split up the data array
        thickness = ff[0].data[-nt:, istart:iend].reshape((nt, nperaxis, nperaxis)).astype(np.float32)

        # timestamps for the resets
        reset_mjd = []
        nreset = 0
        while f"RST{nreset+1:04d}" in meta["PRIMARY"]:
            reset_mjd.append(meta["PRIMARY"][f"RST{nreset+1:04d}"] + meta["PRIMARY"]["MJDINIT"])
            nreset += 1

        # extract this chip
        relrsp2 = ff["RELRSP2"].data[:, :, istart:iend]

        af = {
            "meta": meta,
            "pars": ff[0].data[:-nt, istart:iend].reshape((-1, nperaxis, nperaxis)).astype(np.float32),
            "reset_mjd": reset_mjd,
            "thickness": thickness,
            "mjd": (ff["TIMESTMP"].data + meta["PRIMARY"]["MJDINIT"]).astype(np.float64),
            "RESID": ff["RESID"].data[chip - 1].reshape((nperaxis, nperaxis)).astype(np.float32),
            "RELRSP2": relrsp2.reshape((ntk, niwl, nperaxis, nperaxis)).astype(np.float32),
        }

    return asdf.AsdfFile(af)


if __name__ == "__main__":  # pragma: no cover
    if len(sys.argv) < 3:
        raise ValueError("sys.argv error; usage: python -m solid_waffle.ice.export_asdf <infile> <chip>")
    chip = int(sys.argv[2])
    convert_one_sca(sys.argv[1], chip).write_to(sys.argv[1][:-5] + f"_wfi{chip:02d}.asdf")
