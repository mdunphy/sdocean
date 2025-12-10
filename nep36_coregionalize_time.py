#!/usr/bin/env python
import GPy
import matplotlib.pyplot as plt
import netCDF4 as nc
import numpy as np
import os
from IPython import embed

workdir='/home/mid002/SD/WORK/nep36_coregionalize_time'
nep36path='/home/mid002/SD/dfo/SD-Ocean/Training/models/NEP36-CanOE'

os.makedirs(workdir, exist_ok=True)
file=os.path.join(nep36path,"NEP36_along_LineP.nc")

with nc.Dataset(file) as ncf:
    lon=ncf['lon'][:]
    lat=ncf['lat'][:]
    dep=ncf['depth'][:]
    time=ncf['time'][:]
nz=len(dep)
print("Number of time records =",len(time))

with nc.Dataset(file) as ncf:
    def get(v):
        # Load variable, extract valid points, remove mean, normalize by std
        D = ncf[v][:120,0,100].data  # 10 years, top level, arbitrary point at index 100
        mask = ~(D == 0)
        t_idx = np.where(mask)
        tt = time[t_idx].data
        DD = D[mask]
        mn = np.mean(DD)
        st = np.std(DD)
        DD = (DD - mn)/st
        return tt,DD,mn,st

    # Prepare data
    X,Y = [],[]
    means, stds = [], []
    vars = ['O2', 'TAlk', 'DIC', 'NO3', 'temp', 'salt']
    nvars=len(vars)
    for var in vars:
        tt,DD,mn,st = get(var)
        means.append(mn)
        stds.append(st)
        Y.append(DD[:,None])
        X.append(tt[:,None])

print("N=",len(DD))

# Normalize X
all_xy = np.vstack(X)
mu = all_xy.mean(0)
std = all_xy.std(0)
for i in range(len(X)):
    X[i] = (X[i] - mu) / std

# With coregionalization
kern = GPy.kern.RBF(input_dim=1, ARD=True) \
      * GPy.kern.StdPeriodic(input_dim=1, period=365/std) \
      ** GPy.kern.Coregionalize(input_dim=1,output_dim=nvars, rank=2)# + \
m1 = GPy.models.GPCoregionalizedRegression(X, Y, kernel=kern)
m1.mul.std_periodic.period.fix()
m1.optimize(messages=True, max_iters=400)

print(m1.kern)

# As six independent models
m2=[]
for j in range(nvars):
    kern2 = GPy.kern.RBF(input_dim=1,ARD=True) * \
            GPy.kern.StdPeriodic(input_dim=1, period=365/std)
    m = GPy.models.GPRegression(X[j],Y[j],kernel=kern2)
    m.mul.std_periodic.period.fix()
    m.optimize(messages=True, max_iters=100)
    print(m.kern)
    m2.append(m)

#embed()

results = []
for i in range(nvars):

    # prediction with coregionalization
    Xtest = np.hstack([X[i], np.full((X[i].shape[0], 1), i, float)])
    Ymeta = {'output_index': np.full((len(Xtest), 1), i, int)}
    mu1, var1 = m1.predict(Xtest, Y_metadata=Ymeta)
    mu1, var1 = mu1.ravel(), var1.ravel()

    # independent prediction
    mu2, var2 = m2[i].predict(X[i])
    mu2, var2 = mu2.ravel(), var2.ravel()

    # convert back to physical units
    mean_i, std_i = means[i], stds[i]
    obs = Y[i].ravel() * std_i + mean_i
    p1  = mu1 * std_i + mean_i
    p2  = mu2 * std_i + mean_i
    e1  = obs - p1
    e2  = obs - p2
    s1  = np.sqrt(var1) * std_i
    s2  = np.sqrt(var2) * std_i

    Xtime = X[i][:, 0] * std[0] + mu[0]  # original time units

    fig, ax = plt.subplots(3, 1, figsize=(10, 12), sharex=True)
    fig.suptitle(f"{vars[i]} — 1-D comparison vs time", fontsize=14)

    # ---------------- Row 1: predictions ----------------
    ax[0].plot(Xtime, obs, 'k-', label="Obs")
    ax[0].plot(Xtime, p1, 'r-', label="Coreg")
    ax[0].plot(Xtime, p2, 'b--', label="Indep")
    ax[0].set_ylabel(vars[i])
    ax[0].set_title("Observations and Predictions")
    ax[0].legend()

    # ---------------- Row 2: errors ----------------
    ax[1].plot(Xtime, e1, 'r-', label="Err coreg")
    ax[1].plot(Xtime, e2, 'b--', label="Err indep")
    ax[1].set_ylabel("Error")
    ax[1].set_title("Prediction Error")
    ax[1].legend()

    # ---------------- Row 3: std ----------------
    ax[2].plot(Xtime, s1, 'r-', label="Std coreg")
    ax[2].plot(Xtime, s2, 'b--', label="Std indep")
    ax[2].set_xlabel("Time (days)")
    ax[2].set_ylabel("Std")
    ax[2].set_title("Predictive Std Dev")
    ax[2].legend()

    plt.tight_layout()
    plt.savefig(f"{workdir}/track_time_{vars[i]}.png")
    plt.close()

    # metrics
    rms_coreg = np.sqrt(np.mean(e1**2))
    rms_indep = np.sqrt(np.mean(e2**2))
    std_coreg = np.mean(s1)
    std_indep = np.mean(s2)
    maxerr_coreg = np.max(np.abs(e1))
    maxerr_indep = np.max(np.abs(e2))

    results.append((vars[i], rms_coreg, rms_indep, std_coreg, std_indep,
                    maxerr_coreg, maxerr_indep))


print("\n==================== SUMMARY ====================")
header = f"{'Var':<8}{'RMS(coreg)':>12}{'RMS(indep)':>12}{'STD(coreg)':>12}{'STD(indep)':>12}{'MaxErr(c)':>12}{'MaxErr(i)':>12}"
print(header)
print("-" * len(header))

for row in results:
    v, r1, r2, s1m, s2m, m1e, m2e = row
    print(f"{v:<8}{r1:12.4f}{r2:12.4f}{s1m:12.4f}{s2m:12.4f}{m1e:12.4f}{m2e:12.4f}")

print("=" * len(header))


#embed()
