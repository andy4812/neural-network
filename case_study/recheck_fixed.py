"""Independent recheck for Section 6. Usage: python -I recheck_fixed.py <path-to-neural-network-HEAD>. Needs numpy, pandas, scipy."""
import sys
import numpy as np, pandas as pd

root = sys.argv[1]
etth = pd.read_csv(f"{root}/data/ETTh1.csv", parse_dates=["date"])
ot32 = etth.OT.astype(np.float32).astype(np.float64).to_numpy()
N = len(etth); tr_end = int(N * .6); va_end = int(N * .8)
print("N", N, "train_end", tr_end, "val_end", va_end)
print("train", etth.date[0], etth.date[tr_end-1], "| val", etth.date[tr_end], etth.date[va_end-1], "| test", etth.date[va_end], etth.date[N-1])

def origins(start, end, L=96, H=96):
    return np.arange(max(L-1, start-1), end-H)
o_tr, o_va, o_te = origins(0, tr_end), origins(tr_end, va_end), origins(va_end, N)
print("origins", len(o_tr), len(o_va), len(o_te), "first test origin", etth.date[o_te[0]], "last", etth.date[o_te[-1]])

vol = np.full(N, np.nan)
for t in range(23, N):
    vol[t] = np.diff(ot32[t-23:t+1]).std(ddof=0)   # 24 values -> 23 changes
thr = np.quantile(vol[o_tr], .8)
print("threshold (train origins, linear) %.6f" % thr, "| using train hours instead: %.6f" % np.nanquantile(vol[23:tr_end], .8))
print("high share: train %.3f val %.3f test %.3f (%d/%d)" % ((vol[o_tr] > thr).mean(), (vol[o_va] > thr).mean(), (vol[o_te] > thr).mean(), (vol[o_te] > thr).sum(), len(o_te)))
near = np.abs(vol[o_te] - thr) < 1e-4
print("test origins within 1e-4 of threshold:", near.sum())

p = pd.read_csv(f"{root}/runs/project_v1/predictions_test_h1_h24_h96.csv.gz", low_memory=False)
p = p[p.method.isin(["quantile", "gaussian_single", "gaussian_ensemble_m2", "gaussian_ensemble_m3", "seasonal_naive", "persistence"])].copy()
p["repeat"] = pd.to_numeric(p["repeat"], errors="coerce")
# alignment checks against raw file
oid = p.origin_id.to_numpy(); h = p.horizon.to_numpy()
assert (etth.date.to_numpy()[oid] == pd.to_datetime(p.origin_time).to_numpy()).all()
assert (etth.date.to_numpy()[oid + h] == pd.to_datetime(p.target_time).to_numpy()).all()
print("max |y_true - OT(target)| =", np.abs(p.y_true.to_numpy() - ot32[oid + h]).max())
print("origin ids == test origins:", set(p.origin_id) == set(o_te))
myreg = np.where(vol[oid] > thr, "high", "ordinary")
print("regime mismatches vs export:", (myreg != p.regime.to_numpy()).sum(), "| max |vol diff|", np.nanmax(np.abs(vol[oid] - p.historical_volatility.to_numpy())))

p["below"] = p.y_true < p.q05; p["above"] = p.y_true > p.q95
p["cov"] = ~(p.below | p.above); p["ae"] = (p.y_true - p.q50).abs(); p["w"] = p.q95 - p.q05
p["err"] = p.q50 - p.y_true
base=p.method.isin(["seasonal_naive","persistence"])
assert p.loc[base,"point_forecast"].notna().all()
assert p.loc[~base,["q05","q50","q95"]].notna().all().all()
assert not p.duplicated(["method","repeat","origin_id","horizon"]).any()
p.loc[base,"err"]=p.loc[base,"point_forecast"]-p.loc[base,"y_true"]
p["ae"]=p.err.abs()
for col in ("cov","below","above"):
    p[col]=p[col].astype("boolean").mask(base)
print("Mean OT train/test",ot32[:tr_end].mean(),ot32[va_end:].mean())

ens = p[(p.method == "gaussian_ensemble_m3") & (p.horizon == 24)]
print("\n== M3 ensemble, h=24, by run x regime ==")
t = ens.groupby(["repeat", "regime"]).agg(n=("ae", "size"), below=("below", "sum"), above=("above", "sum"),
     cov=("cov", "mean"), mae=("ae", "mean"), bias=("err", "mean"), width=("w", "mean"))
print(t.round(4).to_string())
print("below-share in high:", (t.xs("high", level=1).below / 120 * 100).round(2).tolist())
print("overall cov by run:", ens.groupby("repeat")["cov"].mean().round(4).tolist(), "mean", round(ens["cov"].mean(), 4))
print("overall mean signed error (median - obs) by run:", ens.groupby("repeat").err.mean().round(3).tolist())
print("share of ALL misses that are below, by run:", (ens.groupby("repeat").below.sum() / (~ens["cov"]).groupby(ens["repeat"]).sum()).round(3).tolist())

hi = ens[ens.regime == "high"]
k = (~hi["cov"]).groupby(hi.origin_id).sum()
print("\nhigh origins:", hi.origin_id.nunique(), "| misses across runs ->", k.value_counts().sort_index().to_dict())
print(">=1:", (k >= 1).sum(), " all 3:", (k == 3).sum(), " share all3 = %.2f%%" % (100 * (k == 3).mean()))
ever = sorted(k[k >= 1].index); always = sorted(k[k == 3].index)
times = etth.date
def runs_of(ids):
    ids = np.array(ids); cuts = np.where(np.diff(ids) > 1)[0] + 1
    return [(str(times[g[0]]), str(times[g[-1]]), len(g)) for g in np.split(ids, cuts)]
print("clusters of origins missed in all 3 runs (consecutive hours):", runs_of(always))
print("clusters of high origins (all 120):", len(runs_of(sorted(hi.origin_id.unique()))))
print("clusters of origins missed >=1:", len(runs_of(ever)))
print("all-3 origins by date:", pd.Series([times[i].date() for i in always]).value_counts().sort_index().to_dict())
print("high origins by date:", pd.Series([times[i].date() for i in sorted(hi.origin_id.unique())]).value_counts().sort_index().to_dict())

# case study
c = hi[(hi["repeat"] == 0) & ~hi["cov"]].sort_values("origin_id").iloc[0]
print("\n== case ==", c.origin_id, c.origin_time, c.target_time, "vol %.4f" % vol[c.origin_id])
cs = p[(p.origin_id == c.origin_id) & (p.horizon == 24)].sort_values(["method", "repeat"])
print(cs[["method", "repeat", "y_true", "q05", "q50", "q95", "w", "below"]].round(3).to_string(index=False))
print("ensemble distance below lower bound run0: %.3f" % (c.q05 - c.y_true))
# preceding observations at origin and before target
o = int(c.origin_id)
print("OT at origin-3..origin:", ot32[o-3:o+1].round(3), " OT around target t+20..t+28:", ot32[o+20:o+29].round(3))
print("OT at origin and seasonal forecast",ot32[o],cs.loc[cs.method=="seasonal_naive","point_forecast"].iloc[0])
trajectory=pd.read_csv(f"{root}/runs/project_v1/etth1_interval_miss_forecasts.csv")
trajectory=trajectory[trajectory.method=="gaussian_ensemble_m3"].sort_values("horizon")
assert np.array_equal(trajectory.horizon,np.arange(1,97))
assert np.allclose(trajectory.y_true,ot32[o+1:o+97])
print("Leads below lower bound",sum(trajectory.y_true<trajectory.q05))
# was case missed at other leads (1,96) by ensemble run0
print(p[(p.origin_id == o) & (p.method == "gaussian_ensemble_m3")][["repeat", "horizon", "y_true", "q05", "q50", "q95", "cov"]].round(3).to_string(index=False))

# back out members from single (member 0), m2 (members 0,1), m3 (0,1,2) at the case, run 0
from scipy.stats import norm
from scipy.optimize import least_squares
z = norm.ppf(.95)
def mix_q(params, q):
    mus, sds = params
    from scipy.optimize import brentq
    f = lambda x: np.mean([norm.cdf((x - m) / s) for m, s in zip(mus, sds)]) - q
    return brentq(f, -100, 100)
r0 = cs[cs["repeat"] == 0].set_index("method")
mu0 = (r0.loc["gaussian_single", "q05"] + r0.loc["gaussian_single", "q95"]) / 2
sd0 = (r0.loc["gaussian_single", "q95"] - r0.loc["gaussian_single", "q05"]) / (2 * z)
def solve(known_mu, known_sd, target):
    def res(x):
        mus = known_mu + [x[0]]; sds = known_sd + [abs(x[1])]
        return [mix_q((mus, sds), q) - target[q] for q in (.05, .5, .95)]
    best = None
    for m0 in np.linspace(2, 12, 11):
        for s0 in (0.5, 1, 2, 3):
            try:
                r = least_squares(res, [m0, s0])
            except Exception:
                continue
            if best is None or r.cost < best.cost: best = r
    return best.x[0], abs(best.x[1]), best.cost
m2 = r0.loc["gaussian_ensemble_m2"]; m3 = r0.loc["gaussian_ensemble_m3"]
mu1, sd1, c1 = solve([mu0], [sd0], {.05: m2.q05, .5: m2.q50, .95: m2.q95})
mu2, sd2, c2 = solve([mu0, mu1], [sd0, sd1], {.05: m3.q05, .5: m3.q50, .95: m3.q95})
print("\nreconstructed members (run 0, case, h=24):")
for i, (m, s) in enumerate([(mu0, sd0), (mu1, sd1), (mu2, sd2)]):
    print(f" member seed {i}: mean {m:.3f} sd {s:.3f} 90% [{m - z*s:.3f}, {m + z*s:.3f}] covers 1.899? {m - z*s <= 1.899 <= m + z*s}")
print(" fit residual costs", c1, c2)
print(" check m3 quantiles from members:", [round(mix_q(([mu0, mu1, mu2], [sd0, sd1, sd2]), q), 3) for q in (.05, .5, .95)])
mus = np.array([mu0, mu1, mu2]); sds = np.array([sd0, sd1, sd2])
print(" within var %.3f  between var %.3f" % ((sds**2).mean(), mus.var()))
bv = p[(p.origin_id == o) & (p.horizon == 24) & (p.method == "gaussian_ensemble_m3") & (p["repeat"] == 0)].between_variance
print(" export between_variance:", bv.tolist())

# retention
print("\n== retention: narrowest 20% vs full-sample mean (= expected random) ==")
rows = []
for (m, hh, r), g in p[p.method.isin(["quantile", "gaussian_single", "gaussian_ensemble_m3"])].groupby(["method", "horizon", "repeat"]):
    n = len(g); k20 = int(round(.2 * n))
    srt = g.sort_values(["w", "origin_id"], kind="mergesort")
    nar = srt.ae.iloc[:k20].mean()
    ties = (g.w == srt.w.iloc[k20 - 1]).sum()
    rows.append([m, hh, r, n, k20, nar, g.ae.mean(), ties, srt["cov"].iloc[:k20].mean(), g["cov"].mean(),
                 srt.err.iloc[:k20].mean(), np.corrcoef(g.w, g.ae)[0, 1], g[["w", "ae"]].corr("spearman").iloc[0, 1]])
R = pd.DataFrame(rows, columns=["model", "lead", "run", "n", "k", "narrow", "random", "ties_at_cut", "cov_narrow", "cov_all", "bias_narrow", "pearson_w_ae", "spearman_w_ae"])
print(R.round(4).to_string(index=False))
print("\nmean over runs:")
print(R.groupby(["model", "lead"])[["narrow", "random", "cov_narrow", "cov_all", "spearman_w_ae"]].mean().round(4).to_string())
# order of averaging: pooled across runs vs mean of per-run means
e = R[R.model == "gaussian_ensemble_m3"]
print("ensemble per-run narrow:", e.pivot(index="lead", columns="run", values="narrow").round(3).to_string())
print("ensemble per-run random:", e.pivot(index="lead", columns="run", values="random").round(3).to_string())

print("Deterministic baselines: point MAE only. No interval in this export.")
print(p[base].groupby(["method","horizon"]).ae.mean())
print("24-hour coverage: narrow, all")
print(R[(R.model=="gaussian_ensemble_m3")&(R.lead==24)][["cov_narrow","cov_all"]].mean())
print("24-hour neural methods")
print(p[~base & (p.horizon==24)].groupby(["method","repeat","regime"]).agg(coverage=("cov","mean"),below=("below","sum"),above=("above","sum"),mae=("ae","mean")))
