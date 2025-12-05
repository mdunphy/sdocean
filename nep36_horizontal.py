#!/usr/bin/env python
import GPy
import matplotlib.pyplot as plt
import netCDF4 as nc
import numpy as np
import os
import subprocess
from IPython import embed
from glob import glob
from scipy.optimize import curve_fit

from utils import *

workdir='/home/mid002/SD/WORK/nep36_horizontal'
nep36path='/home/mid002/SD/dfo/SD-Ocean/Training/models/NEP36-CanOE'

os.makedirs(workdir, exist_ok=True)
files=sorted(glob(os.path.join(nep36path,"NEP36-CanOE-VAH2025_lineP_1degband_y*.nc")))

with nc.Dataset(files[0]) as ncf:
    lon=ncf['lon'][:]
    lat=ncf['lat'][:]
    dep=ncf['depth'][:]
x, y = ll2xy(lon,lat)
nz=len(dep)
print("N=",len(x))

print("Gaussian horizontal correlation length scales:")
for f in files[:1]:
    print("File",f)
    with nc.Dataset(f) as ncf:
        for var in ['temp', 'salt', 'O2', 'TAlk', 'DIC', 'NO3']:
            zi=0
            # Remove missing values (anywhere D==0 is a missing value for this dataset; Fill value is not setup right)
            D=ncf[var][0,zi,:].data   # just look at January for now
            # Remove missing values (anywhere D==0 is a missing value for this dataset; Fill value is not setup right)
            mask1 = ~(D==0)
            mask2 = trim_nearshore(x,y)
            mask = np.logical_and(mask1,mask2)

            xx = x[mask]   # x coordinate
            yy = y[mask]   # y coordinate
            DD = D[mask]   # data

            X = np.column_stack((xx, yy))   # shape (N,2)
            Y = DD.reshape(-1,1)            # shape (N,1)

            for nmax in [300, 500, 1000, 1500, 2000]:
                # Randomly draw samples
                N = X.shape[0]
                n = min(nmax, N)
                idx = np.random.choice(N, n, replace=False)
                Xs = X[idx]
                Ys = Y[idx]
                Ymean = np.mean(Ys)

                print("var=", var, "zi=", zi, "n=",n)

                #print("Mean:",np.mean(Y))
                length_scale = 25e3      # initial guess
                variance = 10

                kernel = GPy.kern.RBF(input_dim=2, variance=variance, lengthscale=length_scale)
                m = GPy.models.GPRegression(Xs, Ys-Ymean, kernel)

                # Optional: set constraints, then optimize
                m.rbf.lengthscale.constrain_bounded(5e3, 75e3)
                m.optimize(messages=True, max_iters=200)

                print(m)
                opt_lengthscale = m.rbf.lengthscale.values
                print("The length scale is:", opt_lengthscale, 'm')

                # Evaluate GP on ALL available grid points
                X_all = np.column_stack((xx, yy))
                mean_all, var_all = m.predict(X_all)

                mean_all = mean_all[:, 0] + Ymean  # Add mean back
                std_all = np.sqrt(var_all[:, 0])
                data_all = DD  # original data values, already masked

                # Plot – 4 panels (original, predicted, diff, uncertainty)
                fig, axes = plt.subplots(2, 2, figsize=(14, 10))

                xxx=xx*1e-3
                yyy=yy*1e-3

                vmin,vmax = np.min(data_all), np.max(data_all)
                # Panel 1: Original
                sc1 = axes[0, 0].scatter(xxx, yyy, c=data_all, s=5, cmap='viridis', vmin=vmin, vmax=vmax)
                axes[0, 0].set_title("Original values")
                plt.colorbar(sc1, ax=axes[0, 0])

                # Panel 2: GP mean (prediction)
                sc2 = axes[0, 1].scatter(xxx, yyy, c=mean_all, s=5, cmap='viridis', vmin=vmin, vmax=vmax)
                axes[0, 1].set_title("GP prediction (mean)")
                plt.colorbar(sc2, ax=axes[0, 1])

                # Panel 3: Difference
                diff = mean_all - data_all
                v = np.max(np.abs(diff))
                sc3 = axes[1, 0].scatter(xxx, yyy, c=diff, s=5, cmap='seismic', vmin=-v, vmax=v)
                axes[1, 0].set_title("Difference (prediction − data)")
                plt.colorbar(sc3, ax=axes[1, 0])

                # Panel 4: Uncertainty
                sc4 = axes[1, 1].scatter(xxx, yyy, c=std_all, s=5, cmap='magma')
                axes[1, 1].set_title("Predictive Std Dev (uncertainty)")
                plt.colorbar(sc4, ax=axes[1, 1])

                for ax in axes.ravel():
                    ax.set_xlabel("x (km)")
                    ax.set_ylabel("y (km)")

                plt.tight_layout()
                fname=os.path.join(workdir,f'{var}_N{n:04d}_{dep[zi]:06.1f}m.png')
                plt.savefig(fname)
