import nbformat as nbf, os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
nb=nbf.v4.new_notebook(); C=[]
md=lambda s:C.append(nbf.v4.new_markdown_cell(s.strip()))
code=lambda s:C.append(nbf.v4.new_code_cell(s.strip()))
md(r"""
# Can a Gaussian process forecast atmospheric CO2 better than a trend plus harmonics?

Data: monthly mean CO2 at Mauna Loa, from NOAA Global Monitoring Laboratory (`co2_mm_mlo.csv`, March 1958 onward; the 1958-1974 part is the Keeling record from Scripps). Values are in parts per million (ppm). The file is downloaded from `gml.noaa.gov/webdata/ccgg/trends/co2/`.

The series has a smooth, accelerating trend and a regular yearly cycle. I forecast 36 months ahead from eleven different year-end cut-offs (December 2012 to December 2022), using only data up to each cut-off, with four methods: a seasonal-naive forecast with drift, harmonic regression, a Gaussian process fitted to the raw series, and a Gaussian process fitted to the residuals of a quadratic trend. The score is the root-mean-square error against what was later measured.
""")
code(r"""
import os, time, warnings, numpy as np, pandas as pd, matplotlib.pyplot as plt
warnings.filterwarnings("ignore")
from sklearn.gaussian_process import GaussianProcessRegressor as GPR
from sklearn.gaussian_process.kernels import RBF, ExpSineSquared as ESS, RationalQuadratic as RQ, WhiteKernel as W, ConstantKernel as Ck
pd.set_option("display.width", 140)
os.makedirs("data", exist_ok=True); os.makedirs("figures", exist_ok=True)
if not os.path.exists("data/co2_mm_mlo.csv"):
    import urllib.request
    urllib.request.urlretrieve("https://gml.noaa.gov/webdata/ccgg/trends/co2/co2_mm_mlo.csv", "data/co2_mm_mlo.csv")
d = pd.read_csv("data/co2_mm_mlo.csv", comment="#", header=0, names="year month t co2 deseason ndays sdev unc".split())
d["date"] = pd.to_datetime(dict(year=d.year, month=d.month, day=1))
d["interpolated"] = d.sdev < 0
print("months:", len(d), "| first:", d.date.min().date(), "| last:", d.date.max().date())
print("missing values coded as -99.99:", int((d.co2 < 0).sum()), "| months flagged as interpolated by NOAA:", int(d.interpolated.sum()))
print("CO2 range: %.2f to %.2f ppm" % (d.co2.min(), d.co2.max()))
print("mean annual increase, 1960s: %.2f ppm/yr, 2010s: %.2f ppm/yr" % tuple(
    np.polyfit(g.t, g.co2, 1)[0] for g in [d[(d.t>=1960)&(d.t<1970)], d[(d.t>=2010)&(d.t<2020)]]))
""")
md(r"""
## The two structures in the series

The growth rate itself has risen, so a straight line is not enough, and the yearly cycle sits on top of the trend. The left panel shows the full record and the right panel shows the average seasonal shape after removing a local trend.
""")
code(r"""
NAVY="#111b2e"; OR_="#e2552f"; BL="#2c6fbb"; GR="#7a8aa6"
detr = d.co2 - d.co2.rolling(12, center=True).mean()
season = detr.groupby(d.month).mean()
print("seasonal swing (max month minus min month of the average cycle): %.2f ppm" % (season.max()-season.min()))
print("peak month:", int(season.idxmax()), "| trough month:", int(season.idxmin()))
fig,ax = plt.subplots(1,2,figsize=(12,4.4))
ax[0].plot(d.t, d.co2, color=NAVY, lw=1.2); ax[0].set_xlabel("year"); ax[0].set_ylabel("CO2 (ppm)"); ax[0].set_title("Mauna Loa monthly mean CO2")
ax[1].plot(season.index, season.values, color=OR_, marker="o"); ax[1].axhline(0, color=GR, lw=.8)
ax[1].set_xticks(range(1,13)); ax[1].set_xlabel("month"); ax[1].set_ylabel("ppm above 12-month centred mean"); ax[1].set_title("Average yearly cycle")
for a_ in ax: a_.spines[["top","right"]].set_visible(False)
plt.tight_layout(); plt.savefig("figures/series_and_cycle.png", dpi=140); plt.show()
""")
md(r"""
## Method

Let $y_i$ be the CO2 value at time $t_i$ (decimal years). Four forecasters are compared.

**Seasonal naive with drift.** For horizon $h$ months after the cut-off $T$, repeat the value observed one year before the target month and add the average yearly growth over the last five years times the number of years skipped:
$$\hat y_{T+h}=y_{T+h-12\lceil h/12\rceil}+\lceil h/12\rceil\,\hat d,\qquad \hat d=\tfrac15\left(\bar y_{[T-11,T]}-\bar y_{[T-71,T-60]}\right).$$

**Harmonic regression.** Ordinary least squares on a quadratic trend and two annual harmonics,
$$y(t)=\beta_0+\beta_1 t+\beta_2 t^2+\sum_{j=1}^{2}\left[a_j\sin(2\pi j t)+b_j\cos(2\pi j t)\right]+\varepsilon.$$

**Gaussian process.** The function is a draw from a GP prior with covariance $k(t,t')$ and Gaussian noise. With data $(t,y)$, the posterior at new times $t_*$ is
$$\mu_*=K_*^{\top}(K+\sigma_n^2I)^{-1}y,\qquad \Sigma_*=K_{**}-K_*^{\top}(K+\sigma_n^2I)^{-1}K_*,$$
and the hyperparameters are chosen by maximising the log marginal likelihood
$$\log p(y\mid t)=-\tfrac12 y^{\top}(K+\sigma_n^2I)^{-1}y-\tfrac12\log\left|K+\sigma_n^2I\right|-\tfrac n2\log 2\pi.$$
The kernel is a sum of a smooth long-term term, a yearly periodic term that is allowed to drift, a medium-term irregularity term and short-term noise, in the form used by Rasmussen and Williams (2006, section 5.4.3):
$$k(\tau)=\theta_1^2e^{-\tau^2/2\ell_1^2}+\theta_2^2e^{-\tau^2/2\ell_2^2}e^{-2\sin^2(\pi\tau/p)/\ell_3^2}+\theta_4^2\left(1+\tfrac{\tau^2}{2\alpha\ell_4^2}\right)^{-\alpha}+\theta_5^2e^{-\tau^2/2\ell_5^2}+\sigma_n^2\delta_{\tau 0}$$
with the period fixed at $p=1$ year. A stationary kernel reverts to its prior mean away from the data, so I fit it two ways: to the raw series, and to the residuals of a quadratic trend fitted on the training data only (the trend is added back to the forecast).

**Score.** RMSE by horizon band, and the share of held-out months inside the model's 95% interval, $\hat y\pm1.96\,\hat s$.
""")
code(r"""
def make_kernel():
    return (Ck(4.0**2)*RBF(30.0)
            + Ck(2.0**2)*RBF(50.0)*ESS(1.0, 1.0, periodicity_bounds="fixed")
            + Ck(0.5**2)*RQ(1.0, 1.0)
            + Ck(0.2**2)*RBF(0.2) + W(0.1**2))
T0 = 1985.0
def design(t):
    u = t - T0
    cols = [np.ones_like(u), u, u**2]
    for j in (1,2):
        cols += [np.sin(2*np.pi*j*t), np.cos(2*np.pi*j*t)]
    return np.column_stack(cols)
def fc_naive(tr, te):
    # tr, te: DataFrames with columns t, co2 ; te sorted by time, h = 1..len(te)
    tr = tr.reset_index(drop=True); n = len(tr)
    dhat = (tr.co2.iloc[-12:].mean() - tr.co2.iloc[-72:-60].mean())/5
    out = []
    for h in range(1, len(te)+1):
        k = int(np.ceil(h/12))
        out.append(tr.co2.iloc[n-12 + ((h-1)%12)] + k*dhat)
    return np.array(out), None
def fc_harm(tr, te):
    X = design(tr.t.values); b, *_ = np.linalg.lstsq(X, tr.co2.values, rcond=None)
    s = np.std(tr.co2.values - X@b, ddof=X.shape[1])
    return design(te.t.values)@b, np.full(len(te), s)
def fc_gp(tr, te, detrend):
    t = (tr.t.values - T0)[:,None]; y = tr.co2.values
    if detrend:
        p = np.polyfit(t[:,0], y, 2); base_tr = np.polyval(p, t[:,0]); base_te = np.polyval(p, te.t.values-T0)
    else:
        base_tr = np.full(len(y), y.mean()); base_te = np.full(len(te), y.mean())
    g = GPR(make_kernel(), normalize_y=False).fit(t, y-base_tr)
    mu, sd = g.predict((te.t.values-T0)[:,None], return_std=True)
    return base_te + mu, sd, g.kernel_
""")
md(r"""
## Rolling-origin evaluation

For each cut-off year $Y$ from 2012 to 2022, train on every month up to December $Y$ and forecast January of $Y+1$ through December of $Y+3$. Each fit uses only data from before the forecast window. The Gaussian process fits take about a minute each.
""")
code(r"""
origins = list(range(2012, 2023)); H = 36
rows = []; kernels = {}; store = {}
t0 = time.time()
for Y in origins:
    tr = d[d.year <= Y]; te = d[(d.year > Y) & (d.year <= Y+3)].iloc[:H]
    assert len(te) == H and te.year.min() == Y+1
    outs = {}
    outs["seasonal naive + drift"] = fc_naive(tr, te)
    outs["harmonic regression"] = fc_harm(tr, te)
    a = fc_gp(tr, te, False); outs["GP, raw series"] = a[:2]
    b = fc_gp(tr, te, True);  outs["GP on quadratic residuals"] = b[:2]; kernels[Y] = b[2]
    for name, (mu, sd) in outs.items():
        for h in range(H):
            rows.append(dict(origin=Y, model=name, h=h+1, t=te.t.values[h], actual=te.co2.values[h], pred=mu[h],
                             sd=(np.nan if sd is None else sd[h])))
    store[Y] = outs
    print(Y, "done, %.0f s elapsed" % (time.time()-t0), flush=True)
R = pd.DataFrame(rows); R["err"] = R.pred - R.actual
R["band"] = pd.cut(R.h, [0,12,24,36], labels=["months 1-12","months 13-24","months 25-36"])
R["inside95"] = np.where(R.sd.notna(), (R.err.abs() <= 1.96*R.sd), np.nan)
R.to_csv("forecast_errors_long.csv", index=False)
""")
md(r"""
## Results

RMSE in ppm, pooled over the eleven cut-offs, by how far ahead the forecast looks.
""")
code(r"""
order = ["seasonal naive + drift","harmonic regression","GP, raw series","GP on quadratic residuals"]
rmse = lambda x: np.sqrt(np.mean(x**2))
tab = R.groupby(["model","band"]).err.apply(rmse).unstack().loc[order]
tab["all 36 months"] = R.groupby("model").err.apply(rmse).loc[order]
bias = R.groupby("model").err.mean().loc[order]
print(tab.round(2).to_string()); print()
print("mean error (pred - actual), ppm:"); print(bias.round(2).to_string())
tab.round(3).to_csv("results_summary.csv")
""")
code(r"""
per = R.groupby(["origin","model"]).err.apply(rmse).unstack()[order]
print("RMSE by cut-off year over 36 months (ppm):"); print(per.round(2).to_string()); print()
for m in order[:1]+order[2:]:
    print("harmonic regression beats %-27s in %2d of %d cut-offs" % (m, int((per["harmonic regression"] < per[m]).sum()), len(per)))
print("GP on quadratic residuals beats harmonic regression in %d of %d cut-offs" % (int((per["GP on quadratic residuals"] < per["harmonic regression"]).sum()), len(per)))
per.round(3).to_csv("results_by_origin.csv")
cov = R[R.sd.notna()].groupby("model").inside95.mean().loc[["harmonic regression","GP, raw series","GP on quadratic residuals"]]
covb = R[R.sd.notna()].groupby(["model","band"]).inside95.mean().unstack().loc[["harmonic regression","GP, raw series","GP on quadratic residuals"]]
print("\nshare of held-out months inside the nominal 95% interval:"); print(covb.round(2).to_string()); print(cov.round(2).to_string())
covb.round(3).to_csv("results_coverage.csv")
""")
code(r"""
Y = 2019; te = d[(d.year > Y) & (d.year <= Y+3)].iloc[:H]
fig,ax = plt.subplots(figsize=(10,4.8))
hist = d[(d.year <= Y) & (d.year >= 2014)]
ax.plot(hist.t, hist.co2, color=GR, lw=1.3, label="training data")
ax.plot(te.t, te.co2, color="black", lw=2, label="measured later")
cols = {"seasonal naive + drift":"#c9a227","harmonic regression":BL,"GP, raw series":"#2a9d8f","GP on quadratic residuals":OR_}
for m in order: ax.plot(te.t, store[Y][m][0], color=cols[m], lw=1.6, label=m)
mu, sd = store[Y]["GP on quadratic residuals"]; ax.fill_between(te.t, mu-1.96*sd, mu+1.96*sd, color=OR_, alpha=.15)
ax.set_xlabel("year"); ax.set_ylabel("CO2 (ppm)"); ax.set_title("Forecasts made in December 2019 for the next 36 months")
ax.legend(frameon=False, fontsize=9, loc="upper left"); ax.spines[["top","right"]].set_visible(False)
plt.tight_layout(); plt.savefig("figures/forecast_2019.png", dpi=140); plt.show()
""")
code(r"""
fig,ax = plt.subplots(figsize=(9,4.4)); bands = list(tab.columns[:3]); x = np.arange(3); w = .2
for i,m in enumerate(order): ax.bar(x+(i-1.5)*w, tab.loc[m, bands], w, color=cols[m], label=m)
ax.set_xticks(x, bands); ax.set_ylabel("RMSE (ppm)"); ax.set_title("Forecast error by horizon, 11 cut-offs pooled")
ax.legend(frameon=False, fontsize=9); ax.spines[["top","right"]].set_visible(False)
plt.tight_layout(); plt.savefig("figures/rmse_by_horizon.png", dpi=140); plt.show()
""")
md(r"""
## What the fitted kernel says

Fitted kernels of the residual GP at the first and the last cut-off. In the yearly term, the RBF length scale is how many years the seasonal shape stays correlated with itself.
""")
code(r"""
print("cut-off 2012:", kernels[2012]); print(); print("cut-off 2022:", kernels[2022])
""")
md(r"""
## Reading the results

The scores above come from eleven overlapping forecast windows, so they are not eleven independent trials: the 2019 and 2020 cut-offs share two of their three forecast years, and all windows share the same underlying series. The ranking is therefore descriptive. There is no p-value here, and the per-cut-off table is the better guide to how stable the ranking is. The interval coverage of the harmonic regression assumes independent residuals, which monthly CO2 does not have, so its intervals are expected to be too narrow. The data also include the 2022-2023 gap in Mauna Loa measurements, when the series came from a nearby site, which NOAA documents in the file header.
""")
nb.cells=C
nbf.write(nb,"mauna_loa_gp_forecast.ipynb")
