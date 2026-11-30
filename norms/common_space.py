"""Robustness checks requested by Gärdenfors & Osta-Vélez (review comments, Nov 2026).

Point 1 - one common space and one universal prototype for animals and artifacts.
    The Leuven norms have no cross-domain judgements (artifacts were never rated on animal
    features and vice versa). We build a common space of all 295 domain exemplars on the
    union of both feature sets (the 35 features present in both domains are merged) and fill
    the missing cross-domain cells either with 0 ("does not apply") or with the observed
    feature mean (Gärdenfors' suggestion). C_X is recomputed around
      * the domain mean (as in the comment),
      * a global mean over all 295 exemplars (n-weighted), and
      * a balanced global mean (average of the two domain means),
    with three salience schemes (category's own importance ratings, importance averaged over
    all categories, uniform).

    Analytic note: with mean imputation, the global prototype on an imputed dimension equals
    the observed domain's mean, and every exemplar of the other domain sits exactly at that
    value, so the dimension contributes nothing to S_u. Mean imputation therefore leaves C_X
    unchanged except through the 35 shared features.

Point 2 - general object features (size, shape, weight, colour, texture).
    C_X is recomputed on (a) features selected by keyword as general object properties and
    (b) the 35 features rated in both domains (the only genuinely common space in the data).

Usage: python common_space.py LEUVEN_EN_DIR OUT_DIR
"""
import itertools
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from coherence import coherence, pc_scores

LEU, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
EF = LEU / "exemplar_feature_judgments/exemplar_features"
DOM = {"animal": ["bird", "fish", "insect", "mammal", "reptile"],
       "artifact": ["clothing", "kitchen_utensil", "musical_instrument", "tool", "vehicle", "weapon"]}
CATS = DOM["animal"] + DOM["artifact"]
DOMOF = {c: d for d, cs in DOM.items() for c in cs}
R_MAIN = 0.5

A = pd.read_csv(EF / "domains/animal/animal_exemplar_features_sum.csv", index_col=0) / 4
B = pd.read_csv(EF / "domains/artifact/artifact_exemplar_features_sum.csv", index_col=0) / 4
SHARED = sorted(set(A.columns) & set(B.columns))
FEATS = list(A.columns) + [f for f in B.columns if f not in SHARED]


def build(impute):
    U = pd.DataFrame(np.nan, index=list(A.index) + list(B.index), columns=FEATS)
    U.loc[A.index, A.columns] = A.values
    U.loc[B.index, B.columns] = B.values
    return U.fillna(0.0) if impute == "zero" else U.fillna(U.mean())


def load_cat(c):
    idx = pd.read_csv(EF / f"categories/{c}/{c}_exemplar_features_sum.csv", index_col=0).index
    imp = pd.read_csv(EF / f"feature_importance_ratings/{c}_feature_importance_ratings.csv", index_col=0)["mean"]
    typ = pd.read_csv(LEU / f"exemplar_judgments/typicality_ratings/{c}_typicality_ratings.csv", index_col=0)["mean"]
    sim = pd.read_csv(LEU / f"pairwise_similarities/{c}/{c}_pairwise_similarities_mean.csv", index_col=0)
    return idx, imp, typ, sim


CAT = {c: load_cat(c) for c in CATS}
IMP_ALL = pd.concat([CAT[c][1] for c in CATS], axis=1).mean(axis=1)
SAL_GLOBAL = ((IMP_ALL.reindex(FEATS) + 3) / 6).fillna(0.5).values
HSIM = {c: CAT[c][3].loc[CAT[c][0], CAT[c][0]].values[~np.eye(len(CAT[c][0]), dtype=bool)].mean() for c in CATS}


def perm(vals, lab):
    """Exact permutation test (all 462 splits) for the natural - artifact mean difference."""
    vals, lab = np.asarray(vals), np.asarray(lab, bool)
    obs = vals[lab].mean() - vals[~lab].mean()
    n, k = len(vals), lab.sum()
    d = []
    for idx in itertools.combinations(range(n), k):
        m = np.zeros(n, bool); m[list(idx)] = True
        d.append(vals[m].mean() - vals[~m].mean())
    return float(np.mean(np.abs(d) >= abs(obs) - 1e-12))


def reference(V, c, ref):
    ia = [V.index.get_loc(i) for i in A.index]
    ib = [V.index.get_loc(i) for i in B.index]
    if ref == "domain":
        return V.values[ia if DOMOF[c] == "animal" else ib].mean(0)
    if ref == "global":
        return V.values.mean(0)
    return 0.5 * (V.values[ia].mean(0) + V.values[ib].mean(0))      # balanced


def run(V, sal_mode, ref):
    rows = []
    for c in CATS:
        idx, imp, typ, _ = CAT[c]
        if sal_mode == "category":
            s = ((imp.reindex(V.columns) + 3) / 6).fillna(0).values
        elif sal_mode == "global":
            s = pd.Series(SAL_GLOBAL, index=FEATS).reindex(V.columns).values
        else:
            s = np.ones(V.shape[1])
        u = reference(V, c, ref)
        X = V.loc[idx].values
        cu, co = coherence(X, s, u, R_MAIN), coherence(X, s, "own", R_MAIN)
        sc, _ = pc_scores(X, s, u, 1)
        t = typ.reindex(idx).values; ok = ~np.isnan(t)
        rows.append(dict(category=c, domain=DOMOF[c], C_univ=cu["C"], C_own=co["C"], dist_share=cu["dist_share"],
                         human_sim=HSIM[c], typ_rho_PC1=float(stats.spearmanr(sc[ok, 0], t[ok])[0])))
    T = pd.DataFrame(rows)
    lab = T.domain.eq("animal").values
    z = np.arctanh(np.clip(T.typ_rho_PC1, -.999, .999)).mean()
    summ = dict(d=V.shape[1], rho_C_dist=float(stats.spearmanr(T.C_univ, T.dist_share)[0]),
                mean_dist_share=float(T.dist_share.mean()),
                C_univ_animal=float(T.C_univ[lab].mean()), C_univ_artifact=float(T.C_univ[~lab].mean()),
                p_C_univ=perm(T.C_univ, lab),
                C_own_animal=float(T.C_own[lab].mean()), C_own_artifact=float(T.C_own[~lab].mean()),
                p_C_own=perm(T.C_own, lab),
                p_dist_share=perm(T.dist_share, lab),
                rho_C_univ_humansim=float(stats.spearmanr(T.C_univ, T.human_sim)[0]),
                typicality_PC1_mean_rho=float(np.tanh(z)))
    return summ, T


res = {"n_features_union": len(FEATS), "n_shared_features": len(SHARED), "shared_features": SHARED}

# ------------------------------------------------------------------ point 1: common space
p1, tabs = [], {}
for imp in ["zero", "mean"]:
    U = build(imp)
    for sal in ["category", "global", "uniform"]:
        for ref in ["domain", "global", "balanced"]:
            s, T = run(U, sal, ref)
            p1.append(dict(impute=imp, salience=sal, reference=ref, **s))
            tabs[(imp, sal, ref)] = T
P1 = pd.DataFrame(p1)
P1.to_csv(OUT / "common_space_point1.csv", index=False)
res["point1_max_abs_diff_mean_imputation_domain_vs_global"] = {
    sal: float(np.abs(tabs[("mean", sal, "domain")].C_univ.values - tabs[("mean", sal, "global")].C_univ.values).max())
    for sal in ["category", "global", "uniform"]}
pd.concat({f"{k[0]}|{k[1]}|{k[2]}": v for k, v in tabs.items()}).to_csv(OUT / "common_space_point1_categories.csv")

# ------------------------------------------------------------------ point 2: general object features
KW = {"size": r"\b(big|small|large|little|tiny|huge|long|short|tall|thick|thin|wide|narrow|size|sizes)\b",
      "weight": r"\b(heavy|light|weigh|weighs|weight)\b",
      "shape": r"\b(round|flat|elongated|oval|pointed|pointy|shape|curved|straight|square|sharp|spherical)\b",
      "colour": r"\b(colou?rs?|black|white|brown|grey|gray|red|green|blue|yellow|orange|pink|beige|dark|bright|"
                r"metallic|striped|stripes|spotted)\b",
      "texture": r"\b(soft|hard|rough|smooth|slippery|fluffy|hairy|greasy|feels)\b"}
gen = [f for f in FEATS if any(re.search(p, f.lower()) for p in KW.values())]
PREFIX = ("is ", "heavy", "feels", "fluffy", "hard", "dark", "grey", "has a dark", "has bright", "has many col",
          "beautiful col", "can be brown", "exists in different size", "both large")
EXCLUDE = ["hard to", "little house", "weigh ingredients", "light fabric", "also a sharp", "short haired"]
pure = [f for f in gen if f.lower().startswith(PREFIX) and not any(e in f for e in EXCLUDE)]
res["object_property_features"] = pure
U0 = build("zero")
p2 = []
for name, F in [("object_properties", pure), ("shared_35", SHARED)]:
    for ref in ["domain", "global", "balanced"]:
        s, _ = run(U0[F], "uniform", ref)
        p2.append(dict(feature_set=name, reference=ref, **s))
P2 = pd.DataFrame(p2)
P2.to_csv(OUT / "common_space_point2.csv", index=False)

json.dump(res, open(OUT / "common_space.json", "w"), indent=2)
pd.set_option("display.width", 250, "display.max_columns", 30, "display.precision", 3)
cols = ["rho_C_dist", "mean_dist_share", "C_univ_animal", "C_univ_artifact", "p_C_univ", "p_C_own",
        "rho_C_univ_humansim", "typicality_PC1_mean_rho"]
print(P1[["impute", "salience", "reference"] + cols].to_string(index=False))
print(P2[["feature_set", "reference", "d", "C_own_animal", "C_own_artifact"] + cols].to_string(index=False))
print(json.dumps({k: v for k, v in res.items() if k.startswith("point1")}, indent=1))
