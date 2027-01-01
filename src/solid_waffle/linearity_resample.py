import copy
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

import asdf
import numpy as np
from astropy.io import fits


def _lin(z, coefs, linextrap=True):
    """
    Helper function to evaluate Legendre-based function.

    Parameters
    ----------
    z : np.array
        Rescaled signal (modified DN), shape (ny,nx).
    coefs : np.array
        Legendre polynomial coefficients, shape (p_order+1,ny,nx).
    linextrap : bool, optional
        Linearly extrapolate beyond end of range?
        (Default = True is better behaved.)

    Returns
    -------
    phi : np.array
        The linearized signal, `` sum_l coefs_l P_p(z)``, shape (ny,nx)
    exflag : np.array of bool
        Extrapolated beyond |z|=1?, shape (ny,nx)

    """

    exflag = np.abs(z) > 1  # are we extrapolating?
    phi = np.copy(coefs[0, :, :])
    poly_prev = np.ones_like(phi)
    poly = np.copy(z)
    for L in range(1, np.shape(coefs)[0]):
        if linextrap:
            phi += coefs[L, :, :] * np.where(
                exflag, np.sign(z) ** L * (1 + L * (L + 1) / 2.0 * (np.abs(z) - 1)), poly
            )
        else:
            phi += coefs[L, :, :] * poly
        # Legendre polynomial recursion relation
        poly_next = (2 * L + 1) / (L + 1) * z * poly - L / (L + 1) * poly_prev
        poly_prev = poly
        poly = poly_next

    return phi, exflag


def resample_ramp(rampfile, linfile, pflat_index, rng, outfile, maxframes, tframe):
    """Resamples a ramp file and generates a new version with a modified filename.

    Parameters
    ----------
    rampfile : str
        The ramp file to resample.
    linfile : str
        The linearity file to use. The gain and read noise files are identified by
        string replacement.
    pflat_index : int
        Which pflat to use (index).
    rng : np.random.Generator or similar
        The random number generator.
    outfile : str
        Where to write the new file.
    maxframes : int or None
        The maximum number of frames to build in the output file; does all of them
        if None is provided.
    tframe : float or None
        Default frame time (in seconds) if not provided. If None and no frame time is
        given in the file, raises an error.

    Returns
    -------
    None
    """

    lsteps = linfile.split("/")
    lsteps[-1] = lsteps[-1].replace("_linearitylegendre_", "_read_")
    readfile = "/".join(lsteps)
    lsteps = linfile.split("/")
    lsteps[-1] = lsteps[-1].replace("_linearitylegendre_", "_gain_")
    gainfile = "/".join(lsteps)

    with fits.open(rampfile) as framp:
        h = framp[0].header
        try:
            n = h["NAXIS3"] if maxframes is None else min(h["NAXIS3"], maxframes)
        except KeyError:
            n = framp[1].header["NAXIS3"] if maxframes is None else min(framp[1].header["NAXIS3"], maxframes)
        d = 0
        mn = h.get("MATB_NAM", "IM_DIAGNOSTIC")  # legacy simulations are in IM_DIAGNOSTIC
        if mn[:4] == "DROP":
            match = re.search(r"DROP_(\d+)_OF_(\d+)", mn)
            d = int(match.group(1))
    target = np.zeros((n, 4096, 4224), dtype=np.uint16)

    with asdf.open(readfile) as af:
        read = np.copy(af["roman"]["data"])  # per-pixel only, no striping for the moment
    with asdf.open(linfile) as af:
        Smin = np.copy(af["roman"]["Smin"])
        Smax = np.copy(af["roman"]["Smax"])
        coefs = np.copy(af["roman"]["data"])
        flat = np.clip(af["roman"]["pflat"][pflat_index], 0, None) * h.get("TFRAME", tframe)
        target[0, :, :4096] = af["roman"]["Sref"]
    with asdf.open(gainfile) as af:
        g = np.clip(af["roman"]["data"], 0.5, 4.0)  # clip unphysical values
        g = np.where(np.isfinite(g), g, np.nanmedian(g))

    slin = np.zeros_like(flat)
    for i in range(n):
        if i >= 1:
            dflat = (1.0 + d) * flat if i > 1 else flat
            slin += rng.poisson(lam=dflat * g) / g  # Poisson in electrons
        sraw = np.full((4096, 4096), 16383.5, dtype=np.float32)
        for j in range(16):
            step = 2 ** (14 - j)
            slin_test, _ = _lin(-1 + 2 * (sraw - Smin) / (Smax - Smin), coefs)
            sraw += np.where(slin_test > slin, -step, step)
        sraw += rng.normal(scale=read)
        target[i, :, :4096] = np.clip(np.round(sraw), 0, 65535)

    hdu = fits.PrimaryHDU(target)
    for x in ["T_START", "RCS_LED", "RCS_CTS", "MATB_ID", "MATB_NAM", "MATB_NMB", "NRESLTNT"] + [
        f"RDP{i:04d}" for i in range(1, 256)
    ]:
        if x in h:
            hdu.header[x] = h[x]
    hdu.writeto(outfile)


def resample_from_dict(
    cfg, seed_start, outdir, linfile=None, max_workers=None, nmax=None, maxframes=None, extractfirst=False
):
    """Resamples files from a JSON linearity script.

    Parameters
    ----------
    cfg : str or dict
        The JSON configuration file (see Notes for details).
        If a string, then reads that file; if a dictionary, then takes as the script.
    seed_start : int
        The starting seed for the random number generator.
    outdir : str
        Where to write the new files.
    linfile : str, optional
        The linearity file. If not given, assumes it was generated from the configuration
        (this will work as long as the linearity configuration was run first).
    max_workers : int, optional
        Maximum number of workers for parallel processing.
    nmax : int, optional
        If specified, stops writing after this many files (mainly used for debugging).
    maxframes : int, optional
        The maximum number of frames to build in the output file; does all of them
        if not provided.
    extractfirst : bool, optional
        Pull one iteration out of the loop? (Used mainly for code coverage.)

    Returns
    -------
    pars_out : dict
        A configuration for the resampled linearity run.
    outfiles : list of str
        A list of the output files generated.
    """

    # extract the configuration dictionary as pars
    if isinstance(cfg, str):
        with open(cfg, "r") as file:
            pars = json.load(file)
    else:
        pars = cfg
    pars_out = copy.deepcopy(pars)
    pars_out["OUTPUT"] = pars_out["OUTPUT"][:-5] + "_RESAMPLED.asdf"
    if linfile is None:
        linfile = pars["OUTPUT"]

    # build the list of files
    rampfiles = []
    pflat_indices = []
    for pj, grp in enumerate(pars["RAMPS"]):
        pars_out["RAMPS"][pj]["FORMAT"] = 1  # default format for *writing*
        pars_out["RAMPS"][pj]["FILE"] = outdir + "/" + pars["RAMPS"][pj]["FILE"].split("/")[-1]
        stem = grp["FILE"][:-9]
        for i in range(grp["START"], grp["START"] + grp["NRAMP"]):
            rampfiles.append(stem + f"_{i:03d}.fits")
        pflat_indices += [pj] * grp["NRAMP"]
    nramp = len(rampfiles)
    if nmax is not None:
        nramp = min(nramp, nmax)

    outfiles = [outdir + "/" + rampfiles[i].split("/")[-1] for i in range(nramp)]

    with ProcessPoolExecutor(max_workers=max_workers) as e:
        start = 1 if extractfirst else 0
        if extractfirst:
            resample_ramp(
                rampfiles[0],
                linfile,
                pflat_indices[0],
                np.random.default_rng(seed_start),
                outfiles[0],
                maxframes,
                pars["TFRAME"],
            )
        futures = [
            e.submit(
                resample_ramp,
                rampfiles[i],
                linfile,
                pflat_indices[i],
                np.random.default_rng(seed_start + i),
                outfiles[i],
                maxframes,
                pars["TFRAME"],
            )
            for i in range(start, nramp)
        ]
        for future in as_completed(futures):
            future.result()

    return pars_out, outfiles


if __name__ == "__main__":  # pragma: no cover
    """Command-line interface: python -m solid_waffle.linearity_resample <config> <target dir>"""
    with open(sys.argv[1], "r") as file:
        cfg = json.load(file)
    resample_from_dict(
        cfg,
        cfg.get("RESAMPLE_SEED_START", 20270101),
        sys.argv[2],
        max_workers=cfg.get("N_WORKERS_LINEARITY", None),
    )
