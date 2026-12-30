"""
Builds a linearity file.

Functions
---------
build_linearity_file
    Main routine to build the linearity file.

"""

import json
import os
import re
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime

import asdf
import fitsio
import numpy as np
from astropy.io import fits
from astropy.time import Time
from scipy.special import eval_legendre

from . import pyirc
from .asdf_to_fits import origfile


def solve_with_constraint(a, b, constraint=None):
    """Solves a linear system with a constraint.

    Parameters
    ----------
    a : np.array of float, shape (..., M, M)
        Coefficient matrix; assumed to be symmetric.
    b : np.array of float, shape (..., M, K)
        Ordinate values.
    constraint: np.array of float, shape (M, N), optional
        Requires solution value x to be orthogonal to each of the N vectors
        ``constraint[:, j]`` (for j=0..N-1).

    Returns
    -------
    x : np.array of float, shape (..., M, K)
        Solution to the M x M matrix equation::

          x[*, :, i] = (a[*] + constraint constraint^T / epsilon)^{-1} b[*, :, i]

        in the limit epsilon->0.

    Notes
    -----
    This is equivalent to ``numpy.linalg.solve`` in the limit that there are no constraints.
    """

    x0 = np.linalg.solve(a, b)
    if constraint is None:
        return x0

    # get all the shapes of things
    ashape = np.shape(a)
    prefix_shape = ashape[:-2]
    M = ashape[-1]
    # K = np.shape(b)[-1]  # <- we don't explicitly call K, but this is what it is
    N = np.shape(constraint)[-1]

    # use limit of Woodbury formula
    # (A + U U^T/epsilon)^{-1} --> A^-1 - A^-1 U (U^T A^-1 U)^-1 U^T A^-1
    u_broadcast = constraint.reshape((1,) * len(prefix_shape) + (M, N))
    ainvu = np.linalg.solve(a, u_broadcast)  # shape prefix_shape + (M, N)
    utainvu = np.swapaxes(ainvu, -2, -1) @ constraint  # shape prefix_shape + (N, N)

    # w = U^T A^-1 x, shape prefix_shape + (N, K)
    w = np.swapaxes(u_broadcast, -2, -1) @ x0

    # g = U (U^T A^-1 U)^-1 U^T A^-1 x, shape prefix_shape + (M, K)
    g = u_broadcast @ np.linalg.solve(utainvu, w)
    return np.linalg.solve(a, b - g)


def get_median_cube(
    flist, fileformat=None, xmin=None, xmax=None, tstart=None, tend=None, sign=1, cutpars=None
):
    """Get the median of a bunch of ramps.

    Parameters
    ----------
    flist : list of str
        The list of files to use.
    fileformat : int
        The solid-waffle file format to use.
    xmin, xmax : int
        The column range to extract from the file.
    tstart, tend : int
        The first and last frames (inclusive) to extract.
    sign : int, optional
        Ramp going up (+1) or down (-1).
    cutpars : dict, optional
        Not used, present for signature consistency.

    Returns
    -------
    np.array of float
        The median data cube, shape (nside, `xmax` - `xmin`, `tend` - `tstart` + 1).

    Notes
    -----
    Most of the named arguments are required to avoid a runtime error.
    """

    nside = pyirc.get_nside(fileformat)
    dx = xmax - xmin
    cube = np.zeros((tend - tstart + 1, nside, dx))
    for t in range(tstart, tend + 1):
        temp = np.zeros((nside, dx, len(flist)), dtype=np.float32)
        for k in range(len(flist)):
            temp[:, :, k] = pyirc.load_segment(flist[k], fileformat, [xmin, xmax, 0, nside], [t], False)
        cube[t - tstart, :, :] = np.median(temp, axis=-1)
    if sign > 0:
        cube = 65535 - cube  # flip to upward-going ramp
    return cube


def get_clipmean_cube(
    flist, fileformat=None, xmin=None, xmax=None, tstart=None, tend=None, sign=1, cutpars=None
):
    """Get the clipped mean of a bunch of ramps.

    Parameters
    ----------
    flist : list of str
        The list of files to use.
    fileformat : int
        The solid-waffle file format to use.
    xmin, xmax : int
        The column range to extract from the file.
    tstart, tend : int
        The first and last frames (inclusive) to extract.
    sign : int, optional
        Ramp going up (+1) or down (-1).
    cutpars : dict, optional
        Parameters for cutting the outliers. If provided, may contain:

        - reset : the reset noise in DN
        - read : the read noise in DN
        - g : the gain in e/DN
        - nsig : the number of sigmas at which to clip

    Returns
    -------
    np.array of float
        The clipped mean data cube, shape (nside, `xmax` - `xmin`, `tend` - `tstart` + 1).

    Notes
    -----
    Most of the named arguments are required to avoid a runtime error.
    """

    nside = pyirc.get_nside(fileformat)
    dx = xmax - xmin
    cube3 = np.zeros((tend - tstart + 1, nside, dx), dtype=np.float32)
    ok = np.ones((nside, dx, len(flist)), dtype=bool)
    if cutpars is None:
        cutpars = {}
    cutpars |= {"reset": 30, "read": 12, "g": 1.4, "nsig": 6.0}
    for t in range(tstart, tend + 1):
        temp = np.zeros((nside, dx, len(flist)), dtype=np.float32)
        for k in range(len(flist)):
            temp[:, :, k] = pyirc.load_segment(flist[k], fileformat, [xmin, xmax, 0, nside], [t], False)
        if t == tstart:
            med = np.median(temp, axis=-1)
            temp2 = np.zeros((nside, dx, len(flist)), dtype=np.float16)
            for k in range(len(flist)):
                temp2[:, :, k] = (
                    pyirc.load_segment(flist[k], fileformat, [xmin, xmax, 0, nside], [tstart + 1], False)
                    - temp[:, :, k]
                )
            d = np.median(temp2, axis=-1)
            del temp2
            ok &= (
                np.abs(temp - med[..., None])
                <= cutpars["nsig"]
                * np.sqrt(
                    np.clip(-d, 0, None) / np.float16(cutpars["g"]) + np.float16(cutpars["reset"] ** 2)
                )[..., None]
            )
            del med
        else:
            temp -= cube3[t - 1 - tstart, :, :, None]
            med = np.median(temp, axis=-1)
            ok &= (
                np.abs(temp - med[..., None])
                <= cutpars["nsig"]
                * np.sqrt(np.clip(-med, 0, None) / cutpars["g"] + cutpars["read"] ** 2)[..., None]
            )
            temp += cube3[t - 1 - tstart, :, :, None]
            del med
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Mean of empty slice", category=RuntimeWarning)
            cube3[t - tstart] = np.nanmean(np.where(ok, temp, np.nan), axis=-1)
        cube3[t - tstart] = np.where(
            np.isfinite(cube3[t - tstart]), cube3[t - tstart], np.median(temp, axis=-1)
        )
        del temp

    if sign > 0:
        cube3 = 65535 - cube3  # flip to upward-going ramp
    return cube3


def get_gw_mask(flist, row=True, col=True):
    """Returns a mask of GW-affected pixels.

    Parameters
    ----------
    flist : list of str
        List of input FITS files.
    row, col : bool, optional
        Whether to mask the rows and columns of the guide windows too.

    Returns
    -------
    np.array of bool or bool
        The mask; 1=affected, 0=not affected. This is a 2D image.
        Returns a single bool (False) if no valid files found.
    """

    _first = True
    mask = False
    for f in flist:
        if f[-5:] != ".fits":
            warnings.warn("Guide window: not a FITS file, skipping ...")
            continue
        h = fitsio.read_header(f)
        if "GS_XMIN" in h:
            if _first:
                n = h["NAXIS2"]
                mask = np.zeros((n, n), dtype=bool)
                _first = False
            xmin = np.clip(h["GS_XMIN"], 0, n)
            xmax = np.clip(h["GS_XMAX"], 0, n)
            ymin = np.clip(h["GS_YMIN"], 0, n)
            ymax = np.clip(h["GS_YMAX"], 0, n)

            # extension
            xmin1 = np.clip(h["GS_XMIN"] - 1, 0, n)
            xmax1 = np.clip(h["GS_XMAX"] + 1, 0, n)
            ymin1 = np.clip(h["GS_YMIN"] - 1, 0, n)
            ymax1 = np.clip(h["GS_YMAX"] + 1, 0, n)

            # central region
            mask[ymin1:ymax1, xmin1:xmax1] = True
            if row:
                mask[ymin:ymax, :] = True
            if col:
                mask[:, xmin:xmax] = True
    return mask


def _process_strip(
    i,
    *,
    dx,
    nside,
    nramps,
    p_order,
    slopecut,
    sign,
    tframe,
    use_dark,
    w,
    pars,
    flists,
    ntslice,
    bias_strip,
    cutpars,
):
    """Parallelization function for building linearity data."""

    dq_strip = np.zeros((nside, dx), dtype=np.uint32)
    pflat_strip = np.zeros((nramps, nside, dx), dtype=np.float32)

    xmin = dx * i
    xmax = xmin + dx

    # median or clipped mean?
    fcn = get_median_cube if int(cutpars.get("MEDIAN", 1)) else get_clipmean_cube

    # now get the median cubes
    # also need to get the Smin and Smax
    for j in range(nramps):
        cube = fcn(
            flists[j],
            fileformat=pars["RAMPS"][j]["FORMAT"],
            xmin=xmin,
            xmax=xmax,
            tstart=pars["RAMPS"][j]["TSTART"],
            tend=ntslice[j],
            sign=sign,
            cutpars=cutpars,
        )
        Smin_ = np.amin(cube, axis=0)
        Smax_ = np.amax(cube, axis=0)

        # mask later parts of the ramp if they saturate
        halfframe = (np.shape(cube)[0] + 1) // 2
        diff = (cube[halfframe, :, :] - cube[0, :, :]) / halfframe
        for k in range(np.shape(cube)[0] - 2, p_order, -1):
            if sign > 0:
                cuthere = cube[k + 1, :, :] - cube[k - 1, :, :] < 2 * slopecut * diff
                Smax_ = np.where(cuthere, cube[k, :, :], Smax_)
            else:
                cuthere = cube[k + 1, :, :] - cube[k - 1, :, :] > 2 * slopecut * diff
                Smin_ = np.where(cuthere, cube[k, :, :], Smin_)
        del diff

        if j == 0:
            Smin = Smin_
            Smax = Smax_
        else:
            Smin = np.minimum(Smin, Smin_)
            Smax = np.maximum(Smax, Smax_)
        del Smin_, Smax_

    # set some more quality flags
    LowSignalRange = np.abs(Smax - Smin) < 1024
    dq_strip |= np.where(LowSignalRange, 2**20, 0).astype(np.uint32)

    # now extend range to cover the bias level
    if sign > 0:
        Smin = np.minimum(Smin, bias_strip - float(pars["NEGATIVEPAD"]))
    else:
        Smax = np.maximum(Smax, bias_strip + float(pars["NEGATIVEPAD"]))

    # clip
    clip = pars.get("EDGECLIP", 512)
    Smin = np.clip(Smin, clip, 65534 - clip)
    Smax = np.clip(Smax, clip, 65534 - clip)  # <-- update to avoid accepting 65535 as unsaturated
    # pad to avoid singularities
    Smin -= 0.5
    Smax += 0.5

    # now get the coefficients in the cost function
    # cost = sum [phi(S) - a f(S) - c]^2
    # where f(S) = timestamp
    # phi(S) = sum_L=0^p g_L P_L(z)
    # where z = S rescaled into -1 .. +1, z = (S-16383.5)/32768.
    # so for each pixel, there is a (p+1+2*nramps) x (p+1+2*nramps) matrix
    Amat = np.zeros((p_order + 1 + 2 * nramps, p_order + 1 + 2 * nramps, nside, dx))
    # build matrices
    for j in range(nramps):
        offset_j = p_order + 1 + 2 * j  # starting index for this ramp
        cube = fcn(
            flists[j],
            fileformat=pars["RAMPS"][j]["FORMAT"],
            xmin=xmin,
            xmax=xmax,
            tstart=pars["RAMPS"][j]["TSTART"],
            tend=ntslice[j],
            cutpars=cutpars,
        )
        rampmask = get_gw_mask(flists[j], row=False, col=False)
        if isinstance(rampmask, np.ndarray):
            rampmask = rampmask[:, xmin:xmax]
        for tt in range(np.shape(cube)[0]):
            z = -1.0 + 2.0 * (cube[tt, :, :] - Smin) / (Smax - Smin)  # put in -1 .. +1

            # apply weights; the internal linear algebra is in float64
            # if outside the range, mask that pixel
            mask = np.where(np.logical_or(np.logical_not(np.abs(z) < 1), rampmask), 0.0, w[j]).astype(
                np.float64, copy=False
            )

            u = np.zeros((p_order + 1, nside, dx))
            for L in range(p_order + 1):
                u[L, :, :] = eval_legendre(L, z)
            for L in range(p_order + 1):
                mu = mask * u[L, :, :]
                for Lp in range(p_order + 1):
                    Amat[L, Lp, :, :] += mu * u[Lp, :, :]
                Amat[offset_j, L, :, :] -= mu * tt
                Amat[L, offset_j, :, :] -= mu * tt
                Amat[offset_j + 1, L, :, :] -= mu
                Amat[L, offset_j + 1, :, :] -= mu
            del mu, mask
            # this constrains the pixel if it's fully masked
            mask2 = np.where(np.logical_not(np.abs(z) < 1), 0.0, w[j]).astype(np.float64, copy=False)
            Amat[offset_j, offset_j, :, :] += mask2 * tt**2
            Amat[offset_j, offset_j + 1, :, :] += mask2 * tt
            Amat[offset_j + 1, offset_j, :, :] += mask2 * tt
            Amat[offset_j + 1, offset_j + 1, :, :] += mask2
            del mask2
        del cube

    # check invertibility (log determinant to avoid underflow/overflow)
    _, logD = np.linalg.slogdet(np.transpose(Amat[2:, 2:, :, :], axes=(2, 3, 0, 1)))
    logDmed = np.median(logD)
    NearSingularMatrix = np.log(1e-12) + logDmed > logD
    dq_strip |= np.where(NearSingularMatrix, 2**20, 0).astype(np.uint32)

    # to prevent instabilities, effectively pin the higher-order coefficients in the low signal cases
    for l_ in range(2, p_order + 1 + 2 * nramps):
        Amat[l_, l_, :, :] += np.where(NearSingularMatrix, 1e24, 0)

    # implement flux ratio constraints if requested
    constraint = None
    if "FLUXRATIO" in pars:
        # this is a list of lists. each component has: index of group1; index of group2;
        # flux ratio grp1/grp2
        nconstraint = len(pars["FLUXRATIO"])
        # because we exclude the first 2 coefficients, "constraint" is shorter than Amat:
        # we have p_order - 1 coefficients for the non-linearity of an order p_order polynomial
        constraint = np.zeros((p_order - 1 + 2 * nramps, nconstraint))
        gdark = use_dark if use_dark >= 0 else nramps + use_dark  # -1 maps to nramps-1
        for k in range(nconstraint):
            g1 = int(pars["FLUXRATIO"][k][0])
            g2 = int(pars["FLUXRATIO"][k][1])
            r = float(pars["FLUXRATIO"][k][2])
            constraint[p_order - 1 + 2 * g1, k] = -1.0 / np.hypot(1.0, r)
            constraint[p_order - 1 + 2 * g2, k] = r / np.hypot(1.0, r)
            constraint[p_order - 1 + 2 * gdark, k] = (1.0 - r) / np.hypot(1.0, r)

    # now get the coefficients assuming we start with 0, 1
    coef = np.zeros((p_order + 1, nside, dx))
    coef[1, :, :] = 1.0
    v = -solve_with_constraint(
        np.transpose(Amat[2:, 2:, :, :], axes=(2, 3, 0, 1)),
        np.transpose(Amat[1, 2:, :, :], axes=(1, 2, 0))[..., None],
        constraint=constraint,
    )[..., 0]  # extra axis for NumPy 2 compatibility
    del Amat
    coef[2:, :, :] = np.transpose(v[:, :, : p_order - 1], axes=(2, 0, 1))

    # get linearization error
    err = np.zeros((nside, dx))
    err2 = np.zeros((nramps, nside, dx))
    for j in range(nramps):
        cube = get_median_cube(
            flists[j],
            fileformat=pars["RAMPS"][j]["FORMAT"],
            xmin=xmin,
            xmax=xmax,
            tstart=pars["RAMPS"][j]["TSTART"],
            tend=ntslice[j],
        )
        for tt in range(np.shape(cube)[0]):
            z = -1.0 + 2.0 * (cube[tt, :, :] - Smin) / (Smax - Smin)  # put in -1 .. +1
            pred = np.copy(z)
            for L in range(2, p_order + 1):
                pred += v[:, :, L - 2] * eval_legendre(L, z)
            this_err = pred - (v[:, :, p_order - 1 + 2 * j] * tt + v[:, :, p_order + 2 * j])
            this_err = np.where(np.abs(z) < 1, this_err, 0.0)
            err = np.maximum(err, np.abs(this_err))
            err2[j, :, :] = np.maximum(err2[j, :, :], np.abs(this_err))

    # now do the rescaling to slope 1 at the bias point
    zbias = (bias_strip - Smin) / (Smax - Smin) * 2.0 - 1.0  # z value at the bias
    slope = np.zeros((nside, dx))
    for L in range(1, p_order + 1):
        # this is to get dP_L(z)/dz, which is equal to sum_{L'<L, L-L' odd} (2L'+1) P_L'(z)
        dPl = np.zeros((nside, dx))
        for Lp in range((L - 1) % 2, L, 2):
            dPl += (2 * Lp + 1) * eval_legendre(Lp, zbias)
        slope += coef[L, :, :] * dPl
        del dPl
    slope *= 2.0 / (Smax - Smin)  # this is dz/dS
    coef = coef / slope[None, :, :]
    err = err / slope  # also need to re-scale the fit error - this is now in linearized DN
    err2 = err2 / slope[None, :, :]  # also need to re-scale the fit error - this is now in linearized DN

    # get the P-flat fields
    for j in range(nramps):
        pflat_strip[j] = (v[:, :, p_order - 1 + 2 * j] / slope / tframe).astype(np.float32)

    del slope

    # and now the intercept
    icpt = np.zeros((nside, dx))
    for L in range(1, p_order + 1):
        icpt += coef[L, :, :] * eval_legendre(L, zbias)
    coef[0, :, :] = -icpt
    del icpt

    # monotonicity checks
    nzstep = 512  # number of grid points to check monotonicity
    for zstep in range(nzstep + 1):
        z = -1.0 + 2 * zstep / nzstep
        Sprime = np.zeros((nside, dx))
        for L in range(1, p_order + 1):
            # this is to get dP_L(z)/dz, which is equal to sum_{L'<L, L-L' odd} (2L'+1) P_L'(z)
            dPl = np.zeros((nside, dx))
            for Lp in range((L - 1) % 2, L, 2):
                dPl += (2 * Lp + 1) * eval_legendre(Lp, z)
            Sprime += coef[L, :, :] * dPl
            del dPl
        dq_strip |= np.where(Sprime <= 0, 2**20, 0).astype(np.uint32)

    return (
        i,
        xmin,
        xmax,
        dq_strip,
        pflat_strip,
        coef,
        Smin,
        Smax,
        err,
        err2,
    )


def build_linearity_file(infile):
    """
    Main routine to build the linearity file.

    This is a script that reads a JSON configuration file.

    Parameters
    ----------
    infile : str or dict
        The JSON configuration file (see Notes for details).
        If a string, then reads that file; if a dictionary, then takes as the script.

    Returns
    -------
    None

    Notes
    -----
    The configuration is a JSON file. An example configuration file (explanation below) would be:

    .. code-block:: json

        {
        "SCA": 1,
        "RAMPS": [
        {
          "FORMAT": 1,
          "FILE": "indata/99999999_SCA01_Flat001_001.fits",
          "START": 1,
          "NRAMP": 5,
          "TSTART": 2
        },
        {
          "FORMAT": 1,
          "FILE": "indata/99999999_SCA01_Flat005_001.fits",
          "START": 1,
          "NRAMP": 10,
          "TSTART": 2
        },
        {
          "FORMAT": 1,
          "FILE": "indata/99999999_SCA01_Noise_001.fits",
          "START": 1,
          "NRAMP": 20,
          "TSTART": 2
        }
        ],
        "DARK": -1,
        "TFRAME": 3.16247,
        "P_ORDER": 12,
        "OUTPUT": "01/roman_wfi_linearitylegendre_COM261227A_SCA01.asdf",
        "SIGN": 1,
        "SLOPECUT": 0.5,
        "WEIGHT_ALPHA": 0.0001,
        "WEIGHT_BETA": 1.0,
        "WEIGHT_GAMMA": 0.0,
        "N_WORKERS_LINEARITY": 2,
        "CLIPPING": {"MEDIAN": 0},
        "BIAS":
          {
            "FILE": "01/roman_wfi_dark_COM261218_SCA01.asdf",
            "PATH": ["roman", "data"],
            "SLICE": 1
          },
        "NEGATIVEPAD": 500,
        "EDGECLIP": 512
        }

    Let's take this apart:

    - ``"SCA": 1`` : This indicates that the file is for detector WFI01.

    - ``"RAMPS:`` : This is a list of groups of files.  Each list is of the form:

      .. code-block:: json

        {
          "FORMAT": 1,
          "FILE": "indata/99999999_SCA01_Flat001_001.fits",
          "START": 1,
          "NRAMP": 5,
          "TSTART": 2
        }

      indicating that the file is of format 1 (in solid-waffle convention) and then the files are of the
      form ``indata/99999999_SCA01_Flat001_*.fits``. The exposures start with number 1 (``"START": 1``) and
      continues for 5 exposures (``"NRAMP": 5``). The "ending" exposure number is ``START + NRAMP - 1``.

      The first frame that we start with is given by ``"TSTART": 2``. This is Fortran-indexed, so in the
      ASDF->FITS converted Roman flight files, this is the first resultant following the reference read
      (which is the first read after reset for Roman's MA tables).

      You may have as many file groups as you have space to store the resulting data.

    - ``"DARK": -1`` : Which of the file groups is taken to be the darks (use -1 for the last one since
      this is Python-indexed).

    - ``"TFRAME": 3.16247`` : The frame time in seconds.

    - ``"P_ORDER": 12`` : The polynomial order to use for the linearity fit.

    - ``"OUTPUT": "01/roman_wfi_linearitylegendre_COM261227A_SCA01.asdf"`` : Where to write the output file.

    - ``"SIGN": 1`` : Whether the ramp goes up (1) or down (-1). This is related to the ADC polarity and is
      1 for Roman flight files.

    - ``"SLOPECUT": 0.5`` : How much the signal(time) curve rolls over before we call the ramp saturated.
      (Defaults to 0.25 if not provided.)

    - ``"WEIGHT_ALPHA": 0.0001, "WEIGHT_BETA": 1.0, "WEIGHT_GAMMA": 0.0`` : Optional parameters for
      weighting the various groups. The formula is::

          w = 1.0 / (1.0 + w_alpha * fluence) / meansamples**w_beta * n_ramps_this_grp**w_gamma

      in terms of the estimated fluence (in DN); the mean number of good samples; and the number of ramps
      in the group.

    - ``"N_WORKERS_LINEARITY": 2`` : If provided, parallelizes the loop over detector subregions and uses
      this number of workers.

    - ``"CLIPPING": {"MEDIAN": 0}`` : Clipping parameters. The ``MEDIAN`` keyword is either 0 (use
      clipped mean) or 1 (use median) for filtering the ramp. Additional keywords to control the clipping
      are allowed: these are ``nsig`` (number of idealized sigmas to clip); and the idealized rms errors
      ``reset``, ``read``, and ``g`` (gain).

    - ``"BIAS":`` : The bias information. The bias is extracted from the indicated ``FILE`` and the
      given path through the ASDF tree, and the indicated slice (so here: ``tree["roman"]["data"][1, ...]``).

    - ``"NEGATIVEPAD": 500`` : How far to go below the reference level (in DN).

    - ``"EDGECLIP": 512`` : How far in DN to step back from the boundaries of the ADC. In this case, the
      fit range is clipped at 512 ... 65535-512=65021 DN. Optional; 512 is the default.

    - ``FLUXRATIO`` : This allows the ratios of fluxes to be forced to a fixed value. This is a list of
      lists: for example, ``"FLUXRATIO": [[1, 0, 0.125]]`` is a single constraint that forces the ratio of
      the flat field fluxes to be flux(grp1)/flux(grp0)=0.125. It is possible to have several such
      constraints, e.g., ``"FLUXRATIO": [[1, 0, 0.125], [3, 2, 0.5]]`` enforces 2 constraints. It is not
      allowed for the constraints to be redundant: for example, it would be illegal to write::

        "FLUXRATIO": [[1, 0, 0.125], [2, 1, 2.0], [2, 0, 0.25]]  # don't do this

      By default, the flux in each pixel in each group of flats is a free parameter.
    """

    # get the parameters for this run
    if isinstance(infile, str):
        with open(infile, "r") as file:
            pars = json.load(file)
            script = file.read()
    else:
        pars = infile
        script = json.dumps(pars)

    # clipping parameters
    cutpars = pars.get("CLIPPING", {})

    # get sizes of things
    nside = pyirc.get_nside(pars["RAMPS"][0]["FORMAT"])
    ncblock = 128  # split into blocks to speed things up -- must be a power of 2
    dx = nside // ncblock
    nramps = len(pars["RAMPS"])

    # global sign parameter -- are we fitting for *increasing* ramps or *decreasing*?
    # sign=1 for increasing
    sign = -1
    if "SIGN" in pars:
        sign = int(pars["SIGN"])

    # we'll use a lot of these
    p_order = int(pars["P_ORDER"])

    # is there a dark in the linearity runs?
    # If so, can specify which ramp number
    # (-1 for the last one)
    use_dark = None
    if "DARK" in pars:
        use_dark = int(pars["DARK"])

    # timiing information
    tframe = 3.04
    if "TFRAME" in pars:
        tframe = float(pars["TFRAME"])

    # fraction of mean slope where we say something is saturated
    slopecut = 0.1
    if "SLOPECUT" in pars:
        slopecut = float(pars["SLOPECUT"])

    # definition for getting cube

    # output image cube:
    # 1st axis is Legendre polymonial coefficients, order 0..p_order
    # then:
    # p_order+1 -> Smin
    # p_order+2 -> Sref
    # p_order+3 -> Smax
    # p_order+4 -> maxerr
    # p_order+5 -> quality (0=OK)
    image_all = np.zeros((p_order + 6, nside, nside))

    # full error array, indicating specific ramps
    err_cube = np.zeros((nramps, nside, nside), dtype=np.uint16)

    # pixel flats
    pflat = np.zeros((nramps, nside, nside), dtype=np.float32)

    # flag reference pixels
    # note only the first 24 flags should be used so that this can be
    # expressed exactly in IEEE 754
    dq = np.zeros((nside, nside), dtype=np.uint32)
    dq[:4, :] |= 2**31
    dq[-4:, :] |= 2**31
    dq[:, :4] |= 2**31
    dq[:, -4:] |= 2**31

    # get bias information, from either ASDF bias reference file or FITS noise output from
    # solid_waffle.noise_run.
    infile = pars["BIAS"]["FILE"]
    if infile[-5:].lower() == ".asdf":
        with asdf.open(infile) as f:
            x = f
            for leaf in pars["BIAS"]["PATH"]:
                x = x[leaf]
            image_all[p_order + 2, :, :] = x[int(pars["BIAS"]["SLICE"]), :, :]
    elif infile[-5:].lower() == ".fits":
        with fits.open(infile) as f:
            image_all[p_order + 2, :, :] = f["NOISE"].data[int(f["NOISE"].header["BIAS"]), :, :]
    else:
        raise ValueError("Only ASDF or FITS bias input currently accepted. Can't read " + infile)

    # get weights
    firstpassfluxes = np.zeros(nramps)
    meansamples = np.zeros(nramps)
    for j in range(nramps):
        ntslicej = pyirc.get_num_slices(pars["RAMPS"][j]["FORMAT"], pars["RAMPS"][j]["FILE"])
        ntry = ntslicej - pars["RAMPS"][j]["TSTART"] + 1
        cube = np.zeros((ntry, nside, nside), dtype=np.float32)
        for i in range(nside // dx):
            xmin = dx * i
            xmax = xmin + dx
            cube[:, :, xmin:xmax] = get_median_cube(
                [pars["RAMPS"][j]["FILE"]],
                fileformat=pars["RAMPS"][j]["FORMAT"],
                xmin=xmin,
                xmax=xmax,
                tstart=pars["RAMPS"][j]["TSTART"],
                tend=ntslicej,
                sign=sign,
            )
        firstpassfluxes[j] = np.median(cube[1] - cube[0])
        cut = np.clip(cube[1] - cube[0], 0, None) * slopecut
        meansamples[j] = 1.0
        for k in range(1, ntry - 1):
            meansamples[j] += np.count_nonzero(cube[k + 1] - cube[k] > cut) / nside**2
        del cube
    w_alpha = float(pars.get("WEIGHT_ALPHA", 0.0))
    w_beta = float(pars.get("WEIGHT_BETA", 0.0))
    w_gamma = float(pars.get("WEIGHT_GAMMA", 0.0))
    n_ramps_this_grp = np.array([pars["RAMPS"][j]["NRAMP"] for j in range(nramps)])
    w = (
        1.0
        / (1.0 + w_alpha * meansamples * np.clip(firstpassfluxes, 0, None))
        / meansamples**w_beta
        * n_ramps_this_grp**w_gamma
    ).astype(np.float32)

    # loop over strips. optional to stop somewhere
    ncblock_use = ncblock
    if "STOP" in pars:
        ncblock_use = min(ncblock, int(pars["STOP"]))
    source_files = []
    mjds = []
    leds = []
    fluxes = []

    # get file names: flists is going to be a list of lists
    flists = []
    ntslice = np.zeros((nramps,), dtype=np.int16)
    for j in range(nramps):
        m = re.search(r"^(.+)/(\d\d\d\d\d\d\d\d)([^/]+)\_(\d+).fits", pars["RAMPS"][j]["FILE"])
        if m:
            prefix = m.group(1)
            stamp = int(m.group(2))
            body = m.group(3)
        else:
            raise ValueError(f"Match failed: {pars["RAMPS"][j]["FILE"]}")
        filelist = []
        for k in range(pars["RAMPS"][j]["NRAMP"]):
            thisname = prefix + f"/{stamp:d}" + body + "_{:03d}.fits".format(k + pars["RAMPS"][j]["START"])
            filelist.append(thisname)
        flists.append(filelist)
        ntslice[j] = pyirc.get_num_slices(pars["RAMPS"][j]["FORMAT"], filelist[0])

        # now get the same but for the *original* files
        source_files_this_ramp = []
        mjds_this_ramp = []
        for k in range(len(filelist)):
            source_files_this_ramp.append(origfile(filelist[k]))
            with fits.open(filelist[k]) as f:
                try:
                    x = Time(f[0].header["T_START"], format="isot", scale="utc").mjd
                    mjds_this_ramp.append(x)
                except KeyError:
                    mjds_this_ramp.append(np.nan)

                # get RCS information
                led = f[0].header.get("RCS_LED", -1)
                led = -1 if str(led).strip() == "None" else int(led)

                flux = float(f[0].header.get("RCS_CTS", -1))
                if k == 0:
                    leds.append(led)
                    fluxes.append(flux)
                else:
                    if led != leds[-1] or np.abs(flux - fluxes[-1]) > 0.5:
                        raise ValueError(f"inconsistent leds or fluxes in group {j}")

        source_files.append(source_files_this_ramp)
        mjds.append(mjds_this_ramp)

    bias_all = image_all[p_order + 2]

    # this part is just for coverage testing, won't be used in production
    if os.getenv("SOLIDWAFFLE_CODECOV_TEST", 0):
        _process_strip(
            0,
            dx=dx,
            nside=nside,
            nramps=nramps,
            p_order=p_order,
            slopecut=slopecut,
            sign=sign,
            tframe=tframe,
            use_dark=use_dark,
            w=w,
            pars=pars,
            flists=flists,
            ntslice=ntslice,
            bias_strip=bias_all[:, :dx],
            cutpars=cutpars,
        )

    with ProcessPoolExecutor(max_workers=pars.get("N_WORKERS_LINEARITY", 1)) as ex:
        futures = [
            ex.submit(
                _process_strip,
                i,
                dx=dx,
                nside=nside,
                nramps=nramps,
                p_order=p_order,
                slopecut=slopecut,
                sign=sign,
                tframe=tframe,
                use_dark=use_dark,
                w=w,
                pars=pars,
                flists=flists,
                ntslice=ntslice,
                bias_strip=bias_all[:, dx * i : dx * (i + 1)],
                cutpars=cutpars,
            )
            for i in range(ncblock_use)
        ]

        for fut in futures:
            i, xmin, xmax, dq_strip, pflat_strip, coef, Smin, Smax, err, err2 = fut.result()
            print("Strip", i, "complete", flush=True)
            dq[:, xmin:xmax] |= dq_strip
            pflat[:, :, xmin:xmax] = pflat_strip
            image_all[: p_order + 1, :, xmin:xmax] = coef
            image_all[p_order + 1, :, xmin:xmax] = Smin
            image_all[p_order + 3, :, xmin:xmax] = Smax
            image_all[p_order + 4, :, xmin:xmax] = err
            err_cube[:, :, xmin:xmax] = np.clip(np.round(err2), 0, 65535).astype(np.uint16)

    # 4D or 3D to 2D projection, displaying lots of strips left to right for visualization
    # (not actually needed in the final script)
    # def to2D(arr):
    #     d = np.shape(arr)
    #     if len(d) == 4:
    #         return np.transpose(arr, axes=(2, 0, 1, 3)).reshape(d[2], -1)
    #     else:
    #         return np.transpose(arr, axes=(1, 0, 2)).reshape(d[1], -1)

    # now OK to convert to float32
    image_all = image_all.astype(np.float32)

    # quality flags store exactly in IEEE754 32-bit arithmetic
    image_all[p_order + 5, :, :] = dq.astype(np.float32)

    # save the data cube
    Im = fits.PrimaryHDU(image_all)
    Im.header["P_ORDER"] = p_order
    Im.header["NSIDE_Y"] = nside
    Im.header["NSIDE_X"] = nside
    for L in range(p_order + 1):
        Im.header[f"SLICE{L+1:03d}"] = f"Legendre coef L={L:d}"
    Im.header[f"SLICE{p_order+2:03d}"] = "min signal in fit"
    Im.header[f"SLICE{p_order+3:03d}"] = "ref signal in fit (usually bias level; slope=1)"
    Im.header[f"SLICE{p_order+4:03d}"] = "max signal in fit"
    Im.header[f"SLICE{p_order+5:03d}"] = "max error"
    Im.header[f"SLICE{p_order+6:03d}"] = "quality"
    Im.header["QBIT20"] = "Bit 20: failed or unstable nonlinearity solution"
    Im.header["QBIT31"] = "Bit 31: ref pixel"

    # do the dark subtraction
    dark = np.zeros((nside, nside), dtype=np.float32)
    if use_dark is not None:
        dark = pflat[use_dark, :, :]
        pflat = pflat - dark[None, :, :]

    fits.HDUList([Im, fits.ImageHDU(pflat, name="PFLAT")]).writeto(
        pars["OUTPUT"][:-5] + ".fits", overwrite=True
    )

    # where the input data came from ...
    pedigree = pars.get("PEDIGREE", "DUMMY")

    # ASDF output
    tree = {
        "roman": {
            "meta": {
                "author": "linearity_run.py",
                "description": "linearity_run.py",
                "instrument": {"detector": "WFI{:02d}".format(int(pars["SCA"])), "name": "WFI"},
                "mjd": mjds,
                "source_files": source_files,
                "rcs_led": leds,
                "rcs_flux": fluxes,
                "script": pars,
                "origin": "PIT - solid-waffle",
                "date": datetime.now(UTC).isoformat(),
                "pedigree": pedigree,
                "reftype": "LINEARITYLEGENDRE",
                "telescope": "ROMAN",
                "useafter": "!time/time-1.2.0 2020-01-01T00:00:00.000",
            },
            "processinfo": {
                "weights": w,
                "firstpassfluxes": firstpassfluxes,
                "meansamples": meansamples,
            },
            "data": image_all[: p_order + 1, :, :],
            "pflat": pflat,
            "dark": dark,
            "dq": dq,
            "Smin": image_all[p_order + 1, :, :],
            "Sref": image_all[p_order + 2, :, :],
            "Smax": image_all[p_order + 3, :, :],
            "maxerr": np.clip(np.round(image_all[p_order + 4, :, :]), 0, 65535).astype(np.uint16),
            "ramperr": err_cube,
        },
        "notes": {
            "script": script,
            "units": "data, maxerr, ramperr: DN_lin; pflat, dark: DN_lin/s; Smin, Sref, Smax: DN_raw",
        },
    }

    asdf.AsdfFile(tree).write_to(pars["OUTPUT"][:-5] + ".asdf")


if __name__ == "__main__":  # pragma: no cover
    build_linearity_file(sys.argv[1])
