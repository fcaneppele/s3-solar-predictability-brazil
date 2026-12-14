"""
s3pipe — pipeline for:
"Seasonal and synoptic components of daily solar irradiation predictability across Brazil:
the roles of cloudiness seasonality, maritime exposure and latitude" (manuscript submitted for publication).

Steps (all paths relative to the repository root):
  run_models()             six regressors + references, random 80/20 (sets A, B) and walk-forward 2018-2023 (set B);
                           warnings of every fit are logged (ANN convergence: results/tables/ann_convergence.csv)
  coast_distance()         great-circle distance to the nearest ocean pixel (GLOBE land-sea mask)
  descriptors()            climatological descriptors of each site (2013-2023)
  decomposition()          seasonal share f, synoptic skill SS, identity R2 = f + SS(1-f), tests,
                           block bootstrap over calendar test years (same years resampled at all sites)
  tables()                 Tables 1-3 and the CSV files of Online Resources 1-2
  kRs_tests()              Spearman correlations of the calibrated Hargreaves-Samani coefficient (Section 3.6)
  interannual_trend()      drift of f and SS with test year (training length grows from 5 to 10 years)
  open_ocean_distance()    sensitivity: distance to the open ocean, excluding estuaries and coastal lagoons
  sensitivity_open_ocean() sensitivity: correlations of f and SS with the open-ocean distance
  run_sensitivity()        sensitivity: predictor vector with sin/cos(WD2M) and/or the daily temperature range
  figures()                Figs. 1-5 (TIFF 600 dpi, EPS, PDF, PNG)
  esm()                    Online Resources 1-2 as .xlsx (metadata/esm_about.json)
"""
from pathlib import Path
import os, warnings
import numpy as np, pandas as pd

ROOT = Path(os.environ.get("S3_ROOT", Path(__file__).resolve().parents[1]))
DATA = ROOT / "data" / "raw"
TAB = ROOT / "results" / "tables"
PRED = ROOT / "results" / "predictions"
FIG = ROOT / "results" / "figures"
for p in (TAB, PRED, FIG):
    p.mkdir(parents=True, exist_ok=True)
import sys as _sys
_VENDOR = str(ROOT / "vendor" / "py-earth")
if _VENDOR not in _sys.path:
    _sys.path.insert(0, _VENDOR)
os.environ["PYTHONPATH"] = os.pathsep.join([_VENDOR, str(ROOT / "src"), os.environ.get("PYTHONPATH", "")])

CITIES = ["Manaus", "Belem", "Cuiaba", "Brasilia", "Belo_Horizonte", "Fortaleza", "Recife",
          "Rio_de_Janeiro", "Sao_Paulo", "Curitiba", "Porto_Alegre"]
NAME = {"Manaus": "Manaus", "Belem": "Belém", "Cuiaba": "Cuiabá", "Brasilia": "Brasília",
        "Belo_Horizonte": "Belo Horizonte", "Fortaleza": "Fortaleza", "Recife": "Recife",
        "Rio_de_Janeiro": "Rio de Janeiro", "Sao_Paulo": "São Paulo", "Curitiba": "Curitiba",
        "Porto_Alegre": "Porto Alegre"}
CODE = {"Manaus": "MAO", "Belem": "BEL", "Cuiaba": "CGB", "Brasilia": "BSB", "Belo_Horizonte": "BHZ",
        "Fortaleza": "FOR", "Recife": "REC", "Rio_de_Janeiro": "RIO", "Sao_Paulo": "SAO",
        "Curitiba": "CWB", "Porto_Alegre": "POA"}
TARGET = "ALLSKY_SFC_SW_DWN"
FEAT_A = ["T2M", "RH2M", "WD2M", "WS2M"]                       # preliminary-study predictors
FEAT_B = FEAT_A + ["TOA_SW_DWN", "doy_sin", "doy_cos"]         # primary predictor vector
TEST_YEARS = list(range(2018, 2024))
ENSEMBLE = ["RF", "GBT", "SVM", "ANN", "MARS"]
MODELS = ENSEMBLE + ["CART"]
COASTAL_FAO = {"Belem", "Fortaleza", "Recife", "Rio_de_Janeiro", "Porto_Alegre"}  # FAO-56 kRs = 0.19
COAST_KM = 60.0
N_BOOT, SEED = 2000, 42
# sensitivity predictor vectors (walk-forward only): circular wind direction and/or daily temperature range
FEAT_SENS = {"C1": ["T2M", "RH2M", "WD2M_sin", "WD2M_cos", "WS2M", "TOA_SW_DWN", "doy_sin", "doy_cos"],
             "C2": FEAT_B + ["DTR"],
             "C": ["T2M", "RH2M", "WD2M_sin", "WD2M_cos", "WS2M", "DTR", "TOA_SW_DWN", "doy_sin", "doy_cos"]}
OPEN_OCEAN_R_KM = (5, 10, 20, 40)       # opening radii for the open-ocean distance
OPEN_SEA_KM = 200.0                     # water at least this far from land is open sea
META = ROOT / "metadata"
ESM = ROOT / "results" / "esm"


# ----------------------------------------------------------------- data & models
def load(city):
    d = pd.read_csv(DATA / f"{city}.csv", parse_dates=["date"])
    d["doy"] = d["date"].dt.dayofyear
    d["year"] = d["date"].dt.year
    d["doy_sin"] = np.sin(2 * np.pi * d["doy"] / 365.25)
    d["doy_cos"] = np.cos(2 * np.pi * d["doy"] / 365.25)
    d["WD2M_sin"] = np.sin(np.radians(d["WD2M"]))     # used only by the sensitivity vectors
    d["WD2M_cos"] = np.cos(np.radians(d["WD2M"]))
    d["DTR"] = d["T2M_MAX"] - d["T2M_MIN"]
    return d


def make_models():
    if _VENDOR not in _sys.path:
        _sys.path.insert(0, _VENDOR)
    from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
    from sklearn.svm import SVR
    from sklearn.tree import DecisionTreeRegressor
    from sklearn.neural_network import MLPRegressor
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline
    from pyearth import Earth
    return {
        "RF": RandomForestRegressor(random_state=42),
        "GBT": GradientBoostingRegressor(random_state=42),
        "SVM": Pipeline([("scaler", StandardScaler()), ("model", SVR())]),
        "ANN": Pipeline([("scaler", StandardScaler()),
                         ("model", MLPRegressor(hidden_layer_sizes=(64, 32), activation="relu",
                                                solver="adam", max_iter=800, random_state=42))]),
        "MARS": Earth(),
        "CART": DecisionTreeRegressor(random_state=42),
    }


def _arr(x):
    """Writable float64 copy (pandas >= 3 returns read-only views; py-earth needs writable buffers)."""
    return np.array(x, dtype=float, copy=True)


def metrics(y, p):
    y, p = np.asarray(y), np.asarray(p)
    e = p - y
    return dict(RMSE=float(np.sqrt(np.mean(e ** 2))), MAE=float(np.mean(np.abs(e))), MBE=float(np.mean(e)),
                R2=float(1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2)), n=int(len(y)))


def climatology(train):
    """Training-period day-of-year mean, smoothed with a centred 31-day circular moving average."""
    g = train.groupby("doy")[TARGET].mean().reindex(range(1, 367)).interpolate(limit_direction="both").values
    ext = np.concatenate([g[-15:], g, g[:15]])
    return pd.Series(np.convolve(ext, np.ones(31) / 31, "valid"), index=range(1, 367))


def references(city, train, test):
    clim = climatology(train)
    x_tr = np.sqrt(np.clip(train["T2M_MAX"] - train["T2M_MIN"], 0, None)) * train["TOA_SW_DWN"]
    x_te = np.sqrt(np.clip(test["T2M_MAX"] - test["T2M_MIN"], 0, None)) * test["TOA_SW_DWN"]
    k_fao = 0.19 if city in COASTAL_FAO else 0.16
    k_cal = float((x_tr * train[TARGET]).sum() / (x_tr ** 2).sum())
    return {"CLIM": clim.loc[test["doy"]].values, "HS_FAO": (k_fao * x_te).values,
            "HS_CAL": (k_cal * x_te).values}, k_cal


def _fit(m, name, X, y, tag, conv, wlog):
    """Fit one model, recording every warning (nothing is suppressed) and, for the ANN, convergence."""
    from sklearn.exceptions import ConvergenceWarning
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        m.fit(X, y)
    for x in w:
        wlog.append(dict(**tag, model=name, category=x.category.__name__, message=str(x.message).splitlines()[0][:300]))
    if name == "ANN":
        mlp = m.named_steps["model"]
        conv.append(dict(**tag, n_iter=int(mlp.n_iter_), max_iter=int(mlp.max_iter),
                         converged=not any(issubclass(x.category, ConvergenceWarning) for x in w)))
    return m


def run_city(city):
    from sklearn.model_selection import train_test_split
    d = load(city)
    rows, krow, conv, wlog = [], [], [], []
    # random 80/20
    i_tr, i_te = train_test_split(d.index, test_size=0.2, random_state=42)
    tr, te = d.loc[i_tr], d.loc[i_te]
    pr = pd.DataFrame({"date": te["date"].values, "obs": te[TARGET].values})
    ref, k = references(city, tr, te)
    for name, p in ref.items():
        pr[name] = p
        rows.append(dict(city=city, design="random", year="all", features="-", model=name, **metrics(te[TARGET], p)))
    for fs_name, fs in (("A", FEAT_A), ("B", FEAT_B)):
        for name, m in make_models().items():
            _fit(m, name, _arr(tr[fs]), _arr(tr[TARGET]), dict(city=city, design="random", features=fs_name, test_year="all"), conv, wlog)
            p = m.predict(_arr(te[fs])); pr[f"{name}_{fs_name}"] = p
            rows.append(dict(city=city, design="random", year="all", features=fs_name, model=name, **metrics(te[TARGET], p)))
    pr.to_csv(PRED / f"{city}_random.csv", index=False)
    # walk-forward, expanding window, set B
    allp = []
    for Y in TEST_YEARS:
        tr, te = d[d.year < Y], d[d.year == Y]
        pr = pd.DataFrame({"date": te["date"].values, "year": Y, "obs": te[TARGET].values})
        ref, k = references(city, tr, te); krow.append(dict(city=city, test_year=Y, kRs_cal=k))
        for name, p in ref.items():
            pr[name] = p
        for name, m in make_models().items():
            _fit(m, name, _arr(tr[FEAT_B]), _arr(tr[TARGET]), dict(city=city, design="walkforward", features="B", test_year=str(Y)), conv, wlog)
            pr[f"{name}_B"] = m.predict(_arr(te[FEAT_B]))
        allp.append(pr)
    allp = pd.concat(allp, ignore_index=True)
    allp.to_csv(PRED / f"{city}_walkforward.csv", index=False)
    for c in [c for c in allp.columns if c not in ("date", "year", "obs")]:
        model, fs = (c, "-") if c in ("CLIM", "HS_FAO", "HS_CAL") else c.rsplit("_", 1)
        rows.append(dict(city=city, design="walkforward", year="pooled", features=fs, model=model,
                         **metrics(allp["obs"], allp[c])))
        for Y, g in allp.groupby("year"):
            rows.append(dict(city=city, design="walkforward", year=str(Y), features=fs, model=model,
                             **metrics(g["obs"], g[c])))
    return pd.DataFrame(rows), pd.DataFrame(krow), pd.DataFrame(conv), pd.DataFrame(wlog)


def _write_logs(out, conv_name, warn_name):
    conv = pd.concat([o[2] for o in out], ignore_index=True)
    wl = [o[3] for o in out if len(o[3])]
    wl = pd.concat(wl, ignore_index=True) if wl else pd.DataFrame(columns=["city", "design", "features", "test_year", "model", "category", "message"])
    conv.to_csv(TAB / conv_name, index=False); wl.to_csv(TAB / warn_name, index=False)
    print(f"ANN fits: {len(conv)}; not converged within max_iter: {int((~conv.converged).sum())}; "
          f"warnings logged: {len(wl)} ({', '.join(f'{k}: {v}' for k, v in wl.groupby(['model', 'category']).size().items()) or 'none'})")
    return conv, wl


def run_models(n_jobs=2, cities=None):
    from joblib import Parallel, delayed
    out = Parallel(n_jobs=n_jobs, verbose=5)(delayed(run_city)(c) for c in (cities or CITIES))
    m = pd.concat([o[0] for o in out], ignore_index=True); k = pd.concat([o[1] for o in out], ignore_index=True)
    m.to_csv(TAB / "metrics_all.csv", index=False); k.to_csv(TAB / "kRs_calibrated_walkforward.csv", index=False)
    _write_logs(out, "ann_convergence.csv", "warnings_log.csv")
    return m, k


# ----------------------------------------------------------------- climatology
def coast_distance(half_km=2000.0, step_km=1.0):
    """Great-circle distance from each site to the nearest ocean cell of the GLOBE land-sea mask (global-land-mask),
    evaluated on a 1-km azimuthal equidistant grid of +/- half_km centred on the site (_aeqd_grid; the same grid as
    open_ocean_distance). Fixed in v1.1.1: v1.0.0-v1.1.0 searched growing square latitude-longitude windows and
    stopped at the first window containing any ocean, which for Manaus returned a window-corner coast at 1,242 km
    instead of the nearest coast at 1,003 km."""
    from global_land_mask import globe
    rows = []
    for c in CITIES:
        d = load(c); la, lo = float(d.lat[0]), float(d.lon[0])
        LA, LO, RHO = _aeqd_grid(la, lo, half_km, step_km)
        ocean = globe.is_ocean(LA, LO)
        if not ocean.any():
            raise RuntimeError(f"{c}: no ocean within {half_km} km")
        rows.append(dict(city=c, lat=la, lon=lo, dist_coast_km=round(float(RHO[ocean].min()), 1)))
    df = pd.DataFrame(rows); df.to_csv(TAB / "distance_to_coast.csv", index=False); return df


def descriptors():
    dist = pd.read_csv(TAB / "distance_to_coast.csv").set_index("city")
    rows = []
    for c in CITIES:
        d = load(c); d["m"] = d.date.dt.month
        g = d[TARGET]; kt = g / d.TOA_SW_DWN
        clim = climatology(d).values; anom = pd.Series(g.values - clim[d.doy.values - 1])
        mm = d.groupby("m")[[TARGET, "TOA_SW_DWN"]].mean(); ktm = kt.groupby(d.m).mean()
        rows.append(dict(city=c, lat=d.lat[0], lon=d.lon[0], abs_lat=abs(d.lat[0]), dist_coast_km=dist.loc[c, "dist_coast_km"],
                         maritime=bool(dist.loc[c, "dist_coast_km"] <= COAST_KM),
                         GHI_mean=g.mean(), Kt_mean=kt.mean(), Kt_sd=kt.std(), anom_sd=anom.std(),
                         anom_lag1_acf=anom.autocorr(1), rain_day_freq=(d.PRECTOTCORR > 1).mean(),
                         RH_mean=d.RH2M.mean(), DTR_mean=(d.T2M_MAX - d.T2M_MIN).mean(),
                         r_phase_Kt_TOA=np.corrcoef(ktm, mm.TOA_SW_DWN)[0, 1],
                         TOA_monthly_range=np.ptp(mm.TOA_SW_DWN), Kt_monthly_range=np.ptp(ktm),
                         GHI_monthly_range=np.ptp(mm[TARGET])))
    df = pd.DataFrame(rows); df.to_csv(TAB / "climate_descriptors.csv", index=False); return df


def _components(g, col):
    var = ((g.obs - g.obs.mean()) ** 2).mean(); mc = ((g.CLIM - g.obs) ** 2).mean(); mm = ((g[col] - g.obs) ** 2).mean()
    return 1 - mc / var, 1 - mm / mc, 1 - mm / var


def decomposition(n_boot=2000):
    from scipy.stats import spearmanr, mannwhitneyu
    desc = pd.read_csv(TAB / "climate_descriptors.csv").set_index("city").loc[CITIES]
    rows = []
    for c in CITIES:
        for design in ("walkforward", "random"):
            p = pd.read_csv(PRED / f"{c}_{design}.csv")
            groups = list(p.groupby("year")) + [("pooled", p)] if design == "walkforward" else [("all", p)]
            for Y, g in groups:
                for m in MODELS:
                    f, ss, r2 = _components(g, f"{m}_B")
                    rows.append(dict(city=c, design=design, year=str(Y), model=m, f=f, SS=ss, R2=r2,
                                     identity_err=r2 - (f + ss * (1 - f))))
    d = pd.DataFrame(rows); d.to_csv(TAB / "decomposition_all.csv", index=False)
    ens = d[d.model.isin(ENSEMBLE)]
    med = ens.groupby(["city", "design", "year"])[["f", "SS", "R2"]].median().reset_index()
    med.to_csv(TAB / "decomposition_ensemble_median.csv", index=False)
    pool = med[(med.design == "walkforward") & (med.year == "pooled")].set_index("city").loc[CITIES]
    tests = []
    for comp in ("f", "SS", "R2"):
        for x in ("abs_lat", "dist_coast_km", "r_phase_Kt_TOA", "anom_lag1_acf"):
            r, pv = spearmanr(pool[comp], desc[x]); tests.append(dict(design="walkforward", component=comp, descriptor=x, rho=r, p=pv))
        u = mannwhitneyu(pool.loc[desc.maritime, comp], pool.loc[~desc.maritime, comp], alternative="two-sided")
        tests.append(dict(design="walkforward", component=comp, descriptor="maritime_vs_continental_MWU", rho=np.nan, p=u.pvalue))
    r, pv = spearmanr(pool.f, pool.SS); tests.append(dict(design="walkforward", component="f", descriptor="SS", rho=r, p=pv))
    r, pv = spearmanr(desc.dist_coast_km, desc.abs_lat); tests.append(dict(design="-", component="dist_coast_km", descriptor="abs_lat", rho=r, p=pv))
    rnd = med[med.design == "random"].set_index("city").loc[CITIES]
    for comp, x in (("f", "dist_coast_km"), ("SS", "abs_lat"), ("f", "abs_lat"), ("SS", "dist_coast_km")):
        r, pv = spearmanr(rnd[comp], desc[x]); tests.append(dict(design="random", component=comp, descriptor=x, rho=r, p=pv))
    yr = med[(med.design == "walkforward") & (med.year != "pooled")]
    for Y, g in yr.groupby("year"):
        g = g.set_index("city").loc[CITIES]
        for comp, x in (("f", "dist_coast_km"), ("SS", "abs_lat"), ("f", "abs_lat"), ("SS", "dist_coast_km")):
            tests.append(dict(design=f"walkforward_{Y}", component=comp, descriptor=x, rho=spearmanr(g[comp], desc[x])[0], p=np.nan))
    pairs = [("f", desc.abs_lat), ("f", desc.dist_coast_km), ("SS", desc.abs_lat), ("SS", desc.dist_coast_km),
             ("f", desc.r_phase_Kt_TOA)]
    for (comp, x), (lo, hi) in zip(pairs, block_bootstrap(pairs, n_boot)):
        tests.append(dict(design="walkforward_bootstrap", component=comp, descriptor=x.name, rho=np.nan, p=np.nan, ci_lo=lo, ci_hi=hi))
    t = pd.DataFrame(tests); t.to_csv(TAB / "decomposition_tests.csv", index=False)
    return d, med, t


def _year_sums():
    """Per site and test year: n, sum(obs), sum(obs^2), SSE of the climatology and SSE of each ensemble model."""
    out = {}
    for c in CITIES:
        p = pd.read_csv(PRED / f"{c}_walkforward.csv")
        g = p.groupby("year")
        s = {"n": g.obs.size().values.astype(float), "s1": g.obs.sum().values, "s2": (p.obs ** 2).groupby(p.year).sum().values,
             "ec": ((p.CLIM - p.obs) ** 2).groupby(p.year).sum().values}
        for m in ENSEMBLE:
            s[m] = ((p[f"{m}_B"] - p.obs) ** 2).groupby(p.year).sum().values
        out[c] = s
    return out


def _pooled_components(s, idx):
    """Pooled f and ensemble-median SS of one site over the test years idx (with repetition): same statistics as Table 2."""
    n = s["n"][idx].sum(); var = s["s2"][idx].sum() / n - (s["s1"][idx].sum() / n) ** 2
    ec = s["ec"][idx].sum()
    return 1 - ec / n / var, float(np.median([1 - s[m][idx].sum() / ec for m in ENSEMBLE]))


def block_bootstrap(pairs, n_boot=N_BOOT, seed=SEED):
    """Percentile 95% intervals of Spearman rho(component, descriptor) for the fixed set of sites.
    Each replicate draws the six calendar test years with replacement, the SAME years at every site, and recomputes
    the pooled f and ensemble-median SS of each site from those years (an interannual interval, not a spatial one)."""
    from scipy.stats import spearmanr
    sums = _year_sums(); ny = len(TEST_YEARS)
    full = {c: _pooled_components(sums[c], np.arange(ny)) for c in CITIES}
    t2 = pd.read_csv(TAB / "decomposition_ensemble_median.csv", dtype={"year": str})
    t2 = t2[(t2.design == "walkforward") & (t2.year == "pooled")].set_index("city")
    assert all(abs(full[c][0] - t2.f[c]) < 1e-9 and abs(full[c][1] - t2.SS[c]) < 1e-9 for c in CITIES)
    rng = np.random.default_rng(seed); bs = [[] for _ in pairs]
    for _ in range(n_boot):
        idx = rng.integers(0, ny, ny)
        v = pd.DataFrame([_pooled_components(sums[c], idx) for c in CITIES], index=CITIES, columns=["f", "SS"])
        for i, (comp, x) in enumerate(pairs):
            bs[i].append(spearmanr(v[comp], x.loc[CITIES])[0])
    return [tuple(np.nanpercentile(b, [2.5, 97.5])) for b in bs]


def tables():
    m = pd.read_csv(TAB / "metrics_all.csv")
    med = pd.read_csv(TAB / "decomposition_ensemble_median.csv", dtype={"year": str})
    desc = pd.read_csv(TAB / "climate_descriptors.csv").set_index("city")
    wf = m[(m.design == "walkforward") & (m.year == "pooled")]
    dec = pd.read_csv(TAB / "decomposition_all.csv", dtype={"year": str})
    dp = dec[(dec.design == "walkforward") & (dec.year == "pooled") & dec.model.isin(ENSEMBLE)]
    rows = []
    for c in CITIES:
        e = wf[(wf.city == c) & (wf.features == "B") & wf.model.isin(ENSEMBLE)]; s = dp[dp.city == c]
        ref = wf[(wf.city == c) & (wf.features == "-")].set_index("model")
        rows.append(dict(city=c, maritime=desc.loc[c, "maritime"], R2_med=e.R2.median(), R2_min=e.R2.min(), R2_max=e.R2.max(),
                         f=s.f.iloc[0], SS_med=s.SS.median(), SS_min=s.SS.min(), SS_max=s.SS.max(),
                         RMSE_med=e.RMSE.median(), MAE_med=e.MAE.median(), MBE_med=e.MBE.median(),
                         R2_HS_FAO=ref.loc["HS_FAO", "R2"], R2_HS_CAL=ref.loc["HS_CAL", "R2"], MBE_HS_FAO=ref.loc["HS_FAO", "MBE"],
                         R2_CART=wf[(wf.city == c) & (wf.features == "B") & (wf.model == "CART")].R2.iloc[0]))
    t2 = pd.DataFrame(rows).set_index("city"); t2.to_csv(TAB / "Table2.csv")
    rnd = m[(m.design == "random") & (m.features == "B") & m.model.isin(ENSEMBLE)].groupby("city").R2.median()
    (rnd - t2.R2_med).rename("R2_random_minus_walkforward").to_csv(TAB / "random_vs_walkforward_gap.csv")
    k = pd.read_csv(TAB / "kRs_calibrated_walkforward.csv").groupby("city").kRs_cal.agg(["mean", "min", "max"])
    k.to_csv(TAB / "kRs_summary.csv")
    # Online Resources
    m[(m.design == "random") & (m.features.isin(["A", "-"]))].to_csv(TAB / "ESM_1_random_split_preliminary_predictors.csv", index=False)
    m[(m.design == "walkforward") | ((m.design == "random") & (m.features == "B"))].merge(
        dec[["city", "design", "year", "model", "f", "SS"]].rename(columns={"year": "year"}),
        on=["city", "design", "year", "model"], how="left").to_csv(TAB / "ESM_2_all_results.csv", index=False)
    # Table 1: sites; Koppen class of the Alvares et al. (2013) map at the site coordinates (data/external, see README)
    kop = pd.read_csv(ROOT / "data" / "external" / "koppen_alvares2013_sites.csv").set_index("city")
    t1 = pd.DataFrame({"site": [NAME[c] for c in CITIES], "lat": desc.lat.loc[CITIES].values, "lon": desc.lon.loc[CITIES].values,
                       "koppen": kop.koppen.loc[CITIES].values, "dist_coast_km": desc.dist_coast_km.loc[CITIES].values,
                       "exposure": np.where(desc.maritime.loc[CITIES].astype(bool), "Maritime", "Continental"),
                       "GHI_mean": desc.GHI_mean.loc[CITIES].values, "Kt_mean": desc.Kt_mean.loc[CITIES].values}, index=CITIES)
    t1.index.name = "city"; t1.to_csv(TAB / "Table1.csv")
    # Table 3: Hargreaves-Samani with the FAO-56 coefficient at the four low-latitude tropical sites (north of 9 deg S)
    low = [c for c in CITIES if desc.abs_lat[c] < 9]
    t3 = t2.loc[low, ["R2_HS_FAO", "MBE_HS_FAO"]].sort_values("R2_HS_FAO"); t3.to_csv(TAB / "Table3.csv")
    return t2


def kRs_tests():
    """Section 3.6: Spearman rho of the mean calibrated kRs with the mean daily temperature range and with distance."""
    from scipy.stats import spearmanr
    k = pd.read_csv(TAB / "kRs_summary.csv").set_index("city").loc[CITIES]
    desc = pd.read_csv(TAB / "climate_descriptors.csv").set_index("city").loc[CITIES]
    rows = []
    for x in ("DTR_mean", "dist_coast_km", "abs_lat"):
        r, p = spearmanr(k["mean"], desc[x]); rows.append(dict(component="kRs_mean", descriptor=x, rho=r, p=p))
    t = pd.DataFrame(rows); t.to_csv(TAB / "kRs_tests.csv", index=False); return t


def interannual_trend():
    """Drift of the annual f and SS (ensemble medians) with test year, i.e. with training length (5 to 10 years)."""
    from scipy.stats import spearmanr
    med = pd.read_csv(TAB / "decomposition_ensemble_median.csv", dtype={"year": str})
    yr = med[(med.design == "walkforward") & (med.year != "pooled")].copy(); yr["y"] = yr.year.astype(int)
    rows = []
    for c in CITIES:
        g = yr[yr.city == c].sort_values("y")
        for comp in ("f", "SS"):
            r, p = spearmanr(g.y, g[comp]); rows.append(dict(city=c, component=comp, rho_year=r, p=p))
    # across sites: annual values centred on each site's mean, pooled over the 11 sites
    for comp in ("f", "SS"):
        a = yr[comp] - yr.groupby("city")[comp].transform("mean")
        r, p = spearmanr(yr.y, a)
        rows.append(dict(city="all_sites_centred", component=comp, rho_year=r, p=p))
    t = pd.DataFrame(rows); t.to_csv(TAB / "interannual_trend.csv", index=False); return t


# ----------------------------------------------------------------- sensitivity: distance to the open ocean
def _aeqd_grid(lat0, lon0, half_km, step_km=1.0):
    """Latitude/longitude of a square grid in the azimuthal equidistant projection centred on the site (sphere,
    R = 6371 km). Distances from the centre are exact great-circle distances; distortion is < 1% within 1,500 km."""
    R = 6371.0
    x = np.arange(-half_km, half_km + step_km / 2, step_km)
    X, Y = np.meshgrid(x, x[::-1])
    rho = np.hypot(X, Y); c = rho / R
    p0, l0 = np.radians(lat0), np.radians(lon0)
    with np.errstate(invalid="ignore", divide="ignore"):
        lat = np.arcsin(np.cos(c) * np.sin(p0) + np.where(rho > 0, Y * np.sin(c) * np.cos(p0) / rho, 0))
        lon = l0 + np.arctan2(X * np.sin(c), rho * np.cos(p0) * np.cos(c) - Y * np.sin(p0) * np.sin(c))
    lon = (np.degrees(lon) + 180) % 360 - 180
    return np.degrees(lat), lon, rho


def open_ocean_distance(radii=OPEN_OCEAN_R_KM, half_km=2000.0, step_km=1.0):
    """Distance from each site to the OPEN ocean, i.e. excluding estuaries and coastal lagoons.

    Method (same 1-km grid and GLOBE land-sea mask as coast_distance):
      1. ocean mask on a 1-km azimuthal equidistant grid of +/- half_km around the site;
      2. morphological opening of the ocean with a disk of radius R (erosion then dilation, computed exactly with
         Euclidean distance transforms): water bodies or connections narrower than 2R are removed, so estuaries,
         lagoons and bays that reach the sea through narrow inlets are cut off;
      3. only opened water connected to open sea (ocean at least OPEN_SEA_KM from land) is kept;
      4. distance = great-circle distance from the site to the nearest kept cell.
    Also written: d_open_R0_km, the distance to mask water connected to the open sea without any opening
    (dist_coast_km, from coast_distance, uses all mask water).
    """
    from global_land_mask import globe
    from scipy import ndimage
    desc = pd.read_csv(TAB / "climate_descriptors.csv").set_index("city")
    rows = []
    for c in CITIES:
        la, lo = float(desc.lat[c]), float(desc.lon[c])
        LA, LO, RHO = _aeqd_grid(la, lo, half_km, step_km)
        ocean = globe.is_ocean(LA, LO); del LA, LO
        d_land = ndimage.distance_transform_edt(ocean) * step_km          # distance of each ocean cell to land
        seeds = d_land >= OPEN_SEA_KM
        row = dict(city=c, dist_coast_km=float(desc.dist_coast_km[c]))
        assert abs(row["dist_coast_km"] - round(float(RHO[ocean].min()), 1)) < 0.05, (c, "coast_distance mismatch")
        for R in (0,) + tuple(radii):
            if R == 0:
                opened = ocean
            else:
                eroded = d_land > R
                opened = ndimage.distance_transform_edt(~eroded) * step_km <= R
            lab, _ = ndimage.label(opened, structure=np.ones((3, 3)))
            keep = np.isin(lab, np.unique(lab[seeds & opened])) & (lab > 0)
            if not keep.any():
                raise RuntimeError(f"{c}: no open ocean within {half_km} km for R = {R} km")
            row[f"d_open_R{R}_km"] = round(float(RHO[keep].min()), 1)
        rows.append(row); print(c, row)
    df = pd.DataFrame(rows); df.to_csv(TAB / "distance_open_ocean.csv", index=False); return df


def sensitivity_open_ocean(n_boot=N_BOOT):
    """Correlations of f and SS with the open-ocean distance for each opening radius (same tests as Sections 3.3-3.5)."""
    from scipy.stats import spearmanr
    oo = pd.read_csv(TAB / "distance_open_ocean.csv").set_index("city").loc[CITIES]
    med = pd.read_csv(TAB / "decomposition_ensemble_median.csv", dtype={"year": str})
    pool = med[(med.design == "walkforward") & (med.year == "pooled")].set_index("city").loc[CITIES]
    rnd = med[med.design == "random"].set_index("city").loc[CITIES]
    yr = med[(med.design == "walkforward") & (med.year != "pooled")]
    cols = ["dist_coast_km"] + [f"d_open_R{R}_km" for R in OPEN_OCEAN_R_KM]
    ci = dict(zip(cols, block_bootstrap([("f", oo[x].rename(x)) for x in cols], n_boot)))
    rows = []
    for x in cols:
        r, p = spearmanr(pool.f, oo[x]); rs, ps = spearmanr(pool.SS, oo[x]); rr, pr = spearmanr(rnd.f, oo[x])
        per_year = [spearmanr(g.set_index("city").loc[CITIES].f, oo[x])[0] for _, g in yr.groupby("year")]
        rows.append(dict(distance=x, rho_f=r, p_f=p, ci_lo_f=ci[x][0], ci_hi_f=ci[x][1], rho_f_year_min=min(per_year),
                         rho_f_year_max=max(per_year), n_years_negative=int(sum(v < 0 for v in per_year)),
                         rho_f_random=rr, p_f_random=pr, rho_SS=rs, p_SS=ps,
                         rho_dist_lat=spearmanr(oo[x], pd.read_csv(TAB / "climate_descriptors.csv").set_index("city").loc[CITIES].abs_lat)[0]))
    t = pd.DataFrame(rows); t.to_csv(TAB / "sensitivity_open_ocean_tests.csv", index=False); return t


# ----------------------------------------------------------------- sensitivity: predictor vector
def _sens_city(city):
    d = load(city); rows, conv, wlog = [], [], []
    for fs_name, fs in FEAT_SENS.items():
        allp = []
        for Y in TEST_YEARS:
            tr, te = d[d.year < Y], d[d.year == Y]
            pr = pd.DataFrame({"year": Y, "obs": te[TARGET].values, "CLIM": climatology(tr).loc[te["doy"]].values})
            models = make_models()
            for name in ENSEMBLE:
                m = _fit(models[name], name, _arr(tr[fs]), _arr(tr[TARGET]),
                         dict(city=city, design="walkforward", features=fs_name, test_year=str(Y)), conv, wlog)
                pr[name] = m.predict(_arr(te[fs]))
            allp.append(pr)
        allp = pd.concat(allp, ignore_index=True)
        for Y, g in list(allp.groupby("year")) + [("pooled", allp)]:
            for name in ENSEMBLE:
                f, ss, r2 = _components(g, name)
                rows.append(dict(city=city, features=fs_name, year=str(Y), model=name, f=f, SS=ss, R2=r2))
    return pd.DataFrame(rows), None, pd.DataFrame(conv), pd.DataFrame(wlog)


def run_sensitivity(n_jobs=2, cities=None):
    """Walk-forward runs with the sensitivity vectors C1 (sin/cos WD2M), C2 (+ DTR) and C (both); the main vector B
    is taken from the main run. Writes per-model results, site summaries and the key correlations."""
    from joblib import Parallel, delayed
    from scipy.stats import spearmanr
    out = Parallel(n_jobs=n_jobs, verbose=5)(delayed(_sens_city)(c) for c in (cities or CITIES))
    _write_logs(out, "ann_convergence_sensitivity.csv", "warnings_log_sensitivity.csv")
    s = pd.concat([o[0] for o in out], ignore_index=True)
    dec = pd.read_csv(TAB / "decomposition_all.csv", dtype={"year": str})
    b = dec[(dec.design == "walkforward") & dec.model.isin(ENSEMBLE)].assign(features="B")[["city", "features", "year", "model", "f", "SS", "R2"]]
    s = pd.concat([b, s], ignore_index=True); s.to_csv(TAB / "sensitivity_predictors_all.csv", index=False)
    pool = s[s.year == "pooled"]
    summ = pool.groupby(["features", "city"]).agg(R2_med=("R2", "median"), R2_min=("R2", "min"), R2_max=("R2", "max"),
                                                    f=("f", "first"), SS_med=("SS", "median"), SS_min=("SS", "min"),
                                                    SS_max=("SS", "max")).reset_index()
    summ["city"] = pd.Categorical(summ.city, CITIES); summ = summ.sort_values(["features", "city"])
    summ.to_csv(TAB / "sensitivity_predictors.csv", index=False)
    desc = pd.read_csv(TAB / "climate_descriptors.csv").set_index("city").loc[CITIES]
    yrmed = s[s.year != "pooled"].groupby(["features", "city", "year"])[["f", "SS", "R2"]].median().reset_index()
    rows = []
    for fs in ["B"] + list(FEAT_SENS):
        p = summ[summ.features == fs].set_index("city").loc[CITIES]
        for comp, col in (("f", "f"), ("SS", "SS_med"), ("R2", "R2_med")):
            for x in ("abs_lat", "dist_coast_km", "r_phase_Kt_TOA", "anom_lag1_acf"):
                r, pv = spearmanr(p[col], desc[x]); rows.append(dict(features=fs, component=comp, descriptor=x, rho=r, p=pv))
        per_year = [spearmanr(g.set_index("city").loc[CITIES].SS, desc.abs_lat)[0] for _, g in yrmed[yrmed.features == fs].groupby("year")]
        rows.append(dict(features=fs, component="SS", descriptor="abs_lat_per_year_min", rho=min(per_year), p=np.nan))
        rows.append(dict(features=fs, component="SS", descriptor="abs_lat_per_year_max", rho=max(per_year), p=np.nan))
        r, pv = spearmanr(p.f, p.SS_med); rows.append(dict(features=fs, component="f", descriptor="SS", rho=r, p=pv))
    t = pd.DataFrame(rows); t.to_csv(TAB / "sensitivity_predictors_tests.csv", index=False)
    return summ, t


# ----------------------------------------------------------------- figures
def figures(check=None):
    """Figures 1-5 in the journal format: exact widths of 84 or 174 mm, Arial lettering of 8 pt (panel labels 9 pt),
    RGB TIFF (600 dpi, LZW, no alpha channel), EPS and PDF with a fixed creation date, PNG preview (200 dpi).
    `check`, if given, is called with each finished figure before saving (used to test lettering and overlaps)."""
    import io
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from PIL import Image
    from scipy.stats import spearmanr
    os.environ["SOURCE_DATE_EPOCH"] = "1797206400"  # 2026-12-14 00:00 UTC: fixed EPS/PDF creation date
    MM = 1 / 25.4
    FS, FS_PANEL = 8, 9
    plt.rcdefaults()  # same starting point in a notebook kernel (inline backend) and in a plain interpreter
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                         "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
                         "mathtext.bf": "Arial:bold", "mathtext.fallback": "cm",
                         "font.size": FS, "axes.titlesize": FS, "axes.labelsize": FS, "xtick.labelsize": FS, "ytick.labelsize": FS,
                         "legend.fontsize": FS, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.unicode_minus": True,
                         "ps.fonttype": 42, "pdf.fonttype": 42, "savefig.facecolor": "white", "figure.facecolor": "white"})
    COL = {True: "#1f5fa8", False: "#b8501a"}; MK = {True: "o", False: "^"}; INK, MUTED = "#222222", "#444444"
    LAB = {True: "Maritime-exposed", False: "Continental"}
    RPH = r"$r_{\mathrm{phase}}$"; KT = r"$K_{\mathrm{T}}$"
    num = lambda v, fmt="+.2f": format(v, fmt).replace("-", "−")
    desc = pd.read_csv(TAB / "climate_descriptors.csv").set_index("city"); mar = desc.maritime.astype(bool)
    t2 = pd.read_csv(TAB / "Table2.csv", index_col=0)
    tests = pd.read_csv(TAB / "decomposition_tests.csv")
    med = pd.read_csv(TAB / "decomposition_ensemble_median.csv", dtype={"year": str})
    ym = med[(med.design == "walkforward") & (med.year != "pooled")]

    def save(fig, name):
        fig.canvas.draw()  # one constrained-layout pass, then freeze it: later draws (checks, each savefig) keep
        fig.set_layout_engine("none")  # the same axes positions, so every caller gets identical files
        if check is not None:
            check(fig, name)
        for ext in ("eps", "pdf"):
            fig.savefig(FIG / f"{name}.{ext}")
        for ext, dpi in (("tif", 600), ("png", 200)):
            buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=dpi); buf.seek(0)
            im = Image.open(buf); bg = Image.new("RGB", im.size, (255, 255, 255)); bg.paste(im, mask=im.getchannel("A"))
            if ext == "tif":
                bg.save(FIG / f"{name}.tif", compression="tiff_lzw", dpi=(dpi, dpi))
            else:
                bg.save(FIG / f"{name}.png", dpi=(dpi, dpi), optimize=False)
        plt.close(fig)

    def exp_handles(ms=5):
        return [Line2D([], [], marker=MK[m], ls="", color=COL[m], ms=ms, label=LAB[m]) for m in (True, False)]

    def panel(ax, lab):
        ax.set_title(f"({lab})", loc="left", fontsize=FS_PANEL)

    # Fig 1: map, 84 mm wide
    from global_land_mask import globe
    lon = np.arange(-76, -30, 0.05); lat = np.arange(-36, 7, 0.05); LO, LA = np.meshgrid(lon, lat); land = globe.is_land(LA, LO)
    fig, ax = plt.subplots(figsize=(84 * MM, 77 * MM), layout="constrained")
    ax.imshow(np.where(land, 1, 0), extent=[lon[0], lon[-1], lat[0], lat[-1]], origin="lower",
              cmap=matplotlib.colors.ListedColormap(["#ffffff", "#e3e3e0"]), interpolation="nearest")
    ax.contour(LO, LA, land.astype(float), levels=[0.5], colors="#9a9a9a", linewidths=0.3)
    ax.axhline(-23.44, color=MUTED, lw=0.5, ls="--"); ax.text(-75.5, -22.9, "Tropic of Capricorn", color=MUTED)
    ax.axhline(0, color=MUTED, lw=0.5, ls=":"); ax.text(-75.5, 0.5, "Equator", color=MUTED)
    # label anchor offsets (degrees) and alignment, set so that no label touches a marker, a line or another label
    off = {"Manaus": (0.0, -2.1, "center"), "Belem": (-1.1, 0.0, "right"), "Cuiaba": (0.0, -2.6, "center"),
           "Brasilia": (1.0, 0.4, "left"), "Belo_Horizonte": (1.0, 0.6, "left"), "Fortaleza": (-1.0, -1.7, "right"),
           "Recife": (-1.0, -2.3, "right"), "Rio_de_Janeiro": (0.9, -3.2, "left"), "Sao_Paulo": (-1.0, 1.7, "right"),
           "Curitiba": (-1.0, -0.7, "right"), "Porto_Alegre": (-1.0, -0.7, "right")}
    for c in CITIES:
        ax.plot(desc.lon[c], desc.lat[c], MK[mar[c]], color=COL[mar[c]], ms=5.5, mec="white", mew=0.6, zorder=3)
        dx, dy, ha = off[c]
        ax.text(desc.lon[c] + dx, desc.lat[c] + dy, NAME[c].replace("Rio de Janeiro", "Rio de\nJaneiro"), color=INK, ha=ha, va="center", linespacing=1.0)
    ax.set_xlim(-76, -30); ax.set_ylim(-36, 7); ax.set_aspect("equal")
    ax.set_xlabel("Longitude (°)"); ax.set_ylabel("Latitude (°)")
    for s in ("top", "right"): ax.spines[s].set_visible(True)
    ax.legend(handles=exp_handles(), loc="lower right", frameon=False, handlelength=1.0, handletextpad=0.4, borderaxespad=0.3)
    save(fig, "Fig1")

    # Fig 2: annual cycles, 174 mm wide
    fig, axes = plt.subplots(3, 4, figsize=(174 * MM, 132 * MM), sharex=True, sharey=True, layout="constrained")
    order = sorted(CITIES, key=lambda c: desc.abs_lat[c])
    for ax, c in zip(axes.flat, order):
        x = load(c); x["m"] = x.date.dt.month
        toa = x.groupby("m").TOA_SW_DWN.mean(); kt = (x[TARGET] / x.TOA_SW_DWN).groupby(x.m).mean()
        z = lambda s: (s - s.mean()) / s.std()
        ax.plot(toa.index, z(toa), color=MUTED, ls="--", lw=1.0)
        ax.plot(kt.index, z(kt), color=COL[mar[c]], lw=1.6, marker=MK[mar[c]], ms=3); ax.axhline(0, color="#cccccc", lw=0.4)
        ax.set_title(f"{NAME[c]} ({num(desc.abs_lat[c], '.1f')}° S)\n{RPH} = {num(desc.r_phase_Kt_TOA[c])}", loc="left")
        ax.set_xticks(range(1, 13)); ax.set_xticklabels(list("JFMAMJJASOND"))
    for ax in axes[:, 0]: ax.set_ylabel("Standardized\nmonthly mean")
    lg = axes.flat[-1]; lg.axis("off")
    lg.legend(handles=[Line2D([], [], color=MUTED, ls="--", label="TOA insolation"),
                       Line2D([], [], color=COL[True], marker="o", ms=3, label=f"Clearness index {KT}\n(maritime-exposed)"),
                       Line2D([], [], color=COL[False], marker="^", ms=3, label=f"Clearness index {KT}\n(continental)")],
              loc="center", frameon=False)
    save(fig, "Fig2")

    # Fig 3: decomposition bars, 84 mm wide; group names as headings inside the axes
    cont = sorted([c for c in CITIES if not mar[c]], key=lambda c: t2.R2_med[c]); mari = sorted([c for c in CITIES if mar[c]], key=lambda c: t2.R2_med[c])
    fig, ax = plt.subplots(figsize=(84 * MM, 112 * MM), layout="constrained"); y = 0; yt, yl = [], []
    for grp, label in ((cont, LAB[False]), (mari, LAB[True])):
        for c in grp:
            f = t2.f[c]; syn = t2.SS_med[c] * (1 - f)
            ax.barh(y, f, color="#4a4a4a", height=0.7, edgecolor="white", lw=0.8)
            ax.barh(y, syn, left=max(f, 0), color="#bdbdbd", height=0.7, edgecolor="white", lw=0.8, hatch="////")
            ax.errorbar(t2.R2_med[c], y, xerr=[[t2.R2_med[c] - t2.R2_min[c]], [t2.R2_max[c] - t2.R2_med[c]]], fmt="none", ecolor=INK, elinewidth=0.6, capsize=1.5)
            ax.text(t2.R2_max[c] + 0.015, y, f"{t2.R2_med[c]:.2f}", va="center", color=INK)
            yt.append(y); yl.append(NAME[c]); y += 1
        ax.text(0.02, y - 0.25, label, color=COL[label == LAB[True]], fontweight="bold", va="bottom", ha="left")
        y += 0.9
    ax.set_yticks(yt); ax.set_yticklabels(yl); ax.set_ylim(-0.6, y - 0.2)
    ax.set_xlim(0, 0.9); ax.set_xlabel("Explained variance $R$²\n(walk-forward, 2018–2023)")
    fig.legend(handles=[Patch(fc="#4a4a4a", label="Seasonal share $f$"),
                        Patch(fc="#bdbdbd", hatch="////", ec="white", label="Synoptic contribution $SS\\,(1-f)$")],
               loc="outside lower center", ncol=1, frameon=False)
    save(fig, "Fig3")

    # Fig 4: descriptors, 174 mm wide
    def ci(comp, x):
        r = tests[(tests.design == "walkforward_bootstrap") & (tests.component == comp) & (tests.descriptor == x)]
        return (r.ci_lo.iloc[0], r.ci_hi.iloc[0]) if len(r) else None
    fig, axes = plt.subplots(1, 3, figsize=(174 * MM, 74 * MM), layout="constrained")
    panels = [("f", np.log10(desc.dist_coast_km + 1), "dist_coast_km", "Distance to the coast (km, log scale)", "Seasonal share $f$"),
              ("f", desc.r_phase_Kt_TOA, "r_phase_Kt_TOA", f"Phase correlation {RPH} ({KT} vs TOA)", "Seasonal share $f$"),
              ("SS", desc.abs_lat, "abs_lat", "Latitude (° S)", "Synoptic skill $SS$")]
    # site-code offsets in points (default: 3, 2), chosen so that no code touches a marker or another code
    offs = {("a", "Manaus"): (-6, 6), ("a", "Brasilia"): (-21, -4), ("a", "Cuiaba"): (-2, -11), ("a", "Belo_Horizonte"): (-8, 5),
            ("a", "Porto_Alegre"): (-21, -2),
            ("b", "Cuiaba"): (-11, -13), ("b", "Brasilia"): (8, -13), ("b", "Manaus"): (5, -3), ("b", "Rio_de_Janeiro"): (3, 4),
            ("b", "Belo_Horizonte"): (-20, 3), ("b", "Curitiba"): (4, -10), ("b", "Sao_Paulo"): (-21, 3),
            ("c", "Belem"): (-19, -3), ("c", "Brasilia"): (-20, 2), ("c", "Manaus"): (3, -10), ("c", "Fortaleza"): (5, -2), ("c", "Cuiaba"): (3, -10)}
    for ax, (comp, xv, xn, xl, ylab), lab in zip(axes, panels, "abc"):
        yv = t2.f if comp == "f" else t2.SS_med
        for c in CITIES:
            ax.plot(xv[c], yv[c], MK[mar[c]], color=COL[mar[c]], ms=5, mec="white", mew=0.5)
            ax.annotate(CODE[c], (xv[c], yv[c]), xytext=offs.get((lab, c), (3, 2)), textcoords="offset points", color=INK)
        rho, p = spearmanr(yv.loc[CITIES], xv.loc[CITIES])
        txt = f"$\\rho$ = {num(rho)} ($p$ = {p:.3f})" if p >= 0.001 else f"$\\rho$ = {num(rho)} ($p$ < 0.001)"
        b = ci(comp, xn)
        if b: txt += f"\n95% CI [{num(b[0])}, {num(b[1])}]"
        if lab == "a": ax.text(0.98, 0.98, txt, transform=ax.transAxes, va="top", ha="right")
        else: ax.text(0.02, 0.98, txt, transform=ax.transAxes, va="top")
        ax.set_xlabel(xl); ax.set_ylabel(ylab); panel(ax, lab)
        if xn == "dist_coast_km":
            ax.set_xticks(np.log10(np.array([0, 10, 100, 1000]) + 1)); ax.set_xticklabels(["0", "10", "100", "1000"])
        ax.margins(**{"a": dict(x=0.08, y=0.12), "b": dict(x=0.23, y=0.20), "c": dict(x=0.26, y=0.12)}[lab])  # room for site codes inside the axes
    fig.legend(handles=exp_handles(), loc="outside lower center", ncol=2, frameon=False); save(fig, "Fig4")

    # Fig 5: interannual distribution, 174 mm wide
    fig, axes = plt.subplots(1, 2, figsize=(174 * MM, 78 * MM), sharex=True, layout="constrained")
    for ax, comp, ylab, lab in zip(axes, ("f", "SS"), ("Seasonal share $f$", "Synoptic skill $SS$"), "ab"):
        for i, c in enumerate(order):
            v = ym[ym.city == c][comp].values
            ax.plot(np.full(len(v), i) + np.linspace(-0.18, 0.18, len(v)), v, "o", color="#9a9a9a", ms=2.5, mew=0)
            ax.plot(i, np.median(v), MK[mar[c]], color=COL[mar[c]], ms=6, mec="white", mew=0.6, zorder=3)
        ax.axhline(0, color="#cccccc", lw=0.4)
        # site codes in two rows (every other site on a longer minor tick), so that no two codes touch at 174 mm
        ax.set_xticks(range(0, len(order), 2)); ax.set_xticklabels([CODE[c] for c in order[0::2]])
        ax.set_xticks(range(1, len(order), 2), minor=True); ax.set_xticklabels([CODE[c] for c in order[1::2]], minor=True)
        ax.tick_params(axis="x", which="minor", length=14, width=0.5, labelsize=FS)
        ax.set_xlabel("Site (ordered by latitude, north to south)"); ax.set_ylabel(ylab); panel(ax, lab)
    h = [Line2D([], [], marker="o", ls="", color="#9a9a9a", ms=3, label="Single test year"),
         Line2D([], [], marker="o", ls="", color=COL[True], ms=5, label="Median, maritime-exposed"),
         Line2D([], [], marker="^", ls="", color=COL[False], ms=5, label="Median, continental")]
    fig.legend(handles=h, loc="outside lower center", ncol=3, frameon=False); save(fig, "Fig5")

# ----------------------------------------------------------------- Online Resources (.xlsx)
ESM_SHEETS = {
    "ESM_1": [("random_split_A", "ESM_1_random_split_preliminary_predictors.csv")],
    "ESM_2": [("results", "ESM_2_all_results.csv"), ("descriptors", "climate_descriptors.csv"),
              ("kRs_walkforward", "kRs_calibrated_walkforward.csv"), ("tests", "decomposition_tests.csv"),
              ("kRs_tests", "kRs_tests.csv"), ("interannual_trend", "interannual_trend.csv"),
              ("ann_convergence", "ann_convergence.csv"), ("ann_convergence_sens", "ann_convergence_sensitivity.csv"),
              ("open_ocean_distance", "distance_open_ocean.csv"),
              ("open_ocean_tests", "sensitivity_open_ocean_tests.csv"), ("sens_predictors", "sensitivity_predictors.csv"),
              ("sens_predictors_tests", "sensitivity_predictors_tests.csv"), ("sens_predictors_all", "sensitivity_predictors_all.csv")],
}


def _normalize_zip(path, stamp=(2026, 12, 10, 0, 0, 0)):
    """Rewrite an .xlsx with fixed member timestamps and a fixed docProps 'modified' date (openpyxl sets it
    to the time of saving) so that identical content gives identical bytes."""
    import re, zipfile
    iso = "%04d-%02d-%02dT%02d:%02d:%02dZ" % stamp
    with zipfile.ZipFile(path) as z:
        items = [(i.filename, z.read(i.filename)) for i in z.infolist()]
    items = [(n, re.sub(rb"(<dcterms:modified[^>]*>)[^<]*(<)", rb"\g<1>" + iso.encode() + rb"\g<2>", d) if n == "docProps/core.xml" else d)
             for n, d in items]
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in items:
            zi = zipfile.ZipInfo(name, stamp); zi.compress_type = zipfile.ZIP_DEFLATED; z.writestr(zi, data)


def esm():
    """Write Online Resources 1-2 (ESM_1.xlsx, ESM_2.xlsx): an 'About' sheet from metadata/esm_about.json
    followed by one sheet per result table (values as in the CSV files)."""
    import json, datetime
    from openpyxl import Workbook
    meta = json.loads((META / "esm_about.json").read_text(encoding="utf-8"))
    ESM.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime(2026, 12, 10)
    for name, sheets in ESM_SHEETS.items():
        wb = Workbook(); ab = wb.active; ab.title = "About"
        ab.append(["Field", "Value"])
        for k in ("Article", "Status", "Authors", "Corresponding author"):
            ab.append([k, meta[k]])
        ab.append(["Content", meta["Content"][name]])
        for title, csv in sheets:
            df = pd.read_csv(TAB / csv, dtype={"year": str} if "year" in pd.read_csv(TAB / csv, nrows=0).columns else None)
            ws = wb.create_sheet(title); ws.append(list(df.columns))
            for r in df.itertuples(index=False):
                ws.append([None if (isinstance(v, float) and np.isnan(v)) else (v.item() if hasattr(v, "item") else v) for v in r])
        wb.properties.creator = meta["Corresponding author"].split(",")[0]
        wb.properties.created = wb.properties.modified = stamp
        wb.save(ESM / f"{name}.xlsx"); _normalize_zip(ESM / f"{name}.xlsx")
    return sorted(p.name for p in ESM.glob("*.xlsx"))


def run_all(n_jobs=2):
    run_models(n_jobs=n_jobs); coast_distance(); descriptors(); decomposition(); t2 = tables()
    kRs_tests(); interannual_trend(); open_ocean_distance(); sensitivity_open_ocean(); run_sensitivity(n_jobs=n_jobs)
    figures(); esm()
    return t2


if __name__ == "__main__":
    print(run_all().round(2).to_string())
