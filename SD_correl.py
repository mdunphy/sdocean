#!/usr/bin/env python
# This is very rough code to estimate horizontal correlation length scale
# It could use some tweaking to be reliable
# Further we could switch to fitting a squared exponential to get the length scale instead of finding the exp(-1) point
# But we probably don't need it for the GPy; this mostly gives us an order of magnitude estimate
import matplotlib.pyplot as plt
import netCDF4 as nc
import numpy as np
import os
from glob import glob

from utils import *

nep36path='/home/mid002/SD/dfo/SD-Ocean/Training/models/NEP36-CanOE'

proj = Proj(proj='lcc', lat_1=47, lat_2=51, lat_0=49, lon_0=-133)  # LCC is reasonable for the area we're considering
files=sorted(glob(os.path.join(nep36path,"NEP36-CanOE-VAH2025_lineP_1degband_y*.nc")))

def correlation_length_L(x, y, T, npairs=1000000, nbins=50, maxd=600e3):
    x = np.asarray(x)
    y = np.asarray(y)
    T = np.asarray(T)

    N = len(T)
    if N < 1000:   # not enough points
        return np.nan,np.nan,np.nan

    i = np.random.randint(0, N, npairs)
    j = np.random.randint(0, N, npairs)

    # remove self-pairs if any
    mask = i != j
    i = i[mask]
    j = j[mask]

    # distances
    dx = x[i] - x[j]
    dy = y[i] - y[j]
    r = np.hypot(dx, dy)

    remove="mean"
    #remove="mean_and_trend"
    if remove == "mean_and_trend":
        # Remove 2D horizontal trend, a + b*x + c*y
        A = np.column_stack([np.ones(len(T)), x, y])
        coef, _, _, _ = np.linalg.lstsq(A, T, rcond=None)
        T_trend = A @ coef
        # Horizontal anomalies
        TT = T - T_trend
        # Sample anomalies
        dTi = TT[i]
        dTj = TT[j]
    elif remove == "mean":
        TT = T - np.nanmean(T)
        dTi = TT[i]
        dTj = TT[j]

    # Covariance products
    C = dTi * dTj

    # bin by distance ---
    bins = np.linspace(0, maxd, nbins+1)
    idx = np.digitize(r, bins) - 1
    rb = 0.5 * (bins[:-1] + bins[1:])

    Cb = np.array([
        np.nanmean(C[idx==k]) if np.any(idx==k) else np.nan
        for k in range(nbins)
    ])

    # remove empty
    m = ~np.isnan(Cb)
    rb = rb[m]
    Cb = Cb[m]

    if len(Cb) < 4 or Cb[0] <= 0:
        return np.nan,np.nan,np.nan

    # normalize correlation ---
    Cb = Cb / Cb[0]    # now C(0)=1

    # e-fold target
    target = np.exp(-1)

    # find first bin below e^-1
    k = np.where(Cb <= target)[0]
    if len(k) == 0:
        return rb[-1], rb, Cb

    k0 = k[0]

    # if k0 is the first bin, no interpolation possible
    if k0 == 0:
        return rb[0], rb, Cb

    # linear interpolation between (rb[k0-1], Cb[k0-1]) and (rb[k0], Cb[k0])
    r1, C1 = rb[k0-1], Cb[k0-1]
    r2, C2 = rb[k0],   Cb[k0]

    # avoid division by zero
    if C1 == C2:
        L = r2
    else:
        frac = (C1 - target) / (C1 - C2)
        L = r1 + frac * (r2 - r1)

    return L, rb, Cb


with nc.Dataset(files[0]) as ncf:
    lon=ncf['lon'][:]
    lat=ncf['lat'][:]
    dep=ncf['depth'][:]

x, y = ll2xy(lon, lat)
nz=len(dep)
print("N=",len(x))

print("Gaussian horizontal correlation length scales:")
for f in files[:1]:
    print("File",f)
    with nc.Dataset(f) as ncf:
        for var in ['temp', 'salt', 'O2', 'TAlk', 'DIC', 'NO3']:
            for zi in range(0,nz,2):
                D=ncf[var][0,zi,:].data   # just look at January for now
                # Remove missing values (anywhere D==0 is a missing value for this dataset; Fill value is not setup right)
                mask = ~(D==0)
                xx = x[mask]
                yy = y[mask]
                DD = D[mask]
                L, rb, Cb = correlation_length_L(xx,yy,DD)
                print("Var {} at {:7.2f}m, L = {:8.3f} km".format(var,dep[zi],L/1000))
                if np.isnan(L):
                    continue
