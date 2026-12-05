"""Generate all manuscript figures from results/*.json (Figs 1, 3-7) and Fig 2 schematic."""
import json, sys, os, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle
R = sys.argv[1] if len(sys.argv) > 1 else "results"; O = sys.argv[2] if len(sys.argv) > 2 else "figures"
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False, "axes.spines.right": False})
C = {"surface": "#1f77b4", "color": "#d62728"}
L = {"surface": "surface code $d=5$", "color": "$[[19,1,5]]$ color code"}
J = lambda f: json.load(open(os.path.join(R, f)))

# ---------------- Fig 1: framework overview
fig = plt.figure(figsize=(7.2, 3.3)); ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off"); ax.set_xlim(0, 100); ax.set_ylim(0, 46)
ax.text(1, 43.5, "(a) Nested coupling sets", weight="bold")
for r, lab, col in [(10, r"$\mathcal{U}$ (estimation)", "0.85"), (7, r"$E^{+}$ (verification)", "#cfe2f3"), (4, r"$E_c$ (nominal)", "#9fc5e8")]:
    ax.add_patch(Circle((12, 26), r, fc=col, ec="0.3", lw=0.6))
ax.text(12, 26, r"$E_c$", ha="center", va="center"); ax.text(12, 32.5, r"$E^{+}$", ha="center"); ax.text(12, 35.6, r"$\mathcal{U}$", ha="center")
ax.text(1, 11, "verify against $E^{+}$;\nestimate over $\\mathcal{U}$;\nomissions outside $\\mathcal{U}$\nare seen only by the residual", fontsize=6.5, va="top")
ax.text(27, 43.5, "(b) Two layers and the closed loop", weight="bold")
boxes = [
 (36, 33, "Candidate units\nrules, sham idles,\nwitness-guided synthesis", "#eeeeee"),
 (56, 33, "Verification\nfault distance with\nevents of $E^{+}$", "#cfe2f3"),
 (76, 33, "Verified bank\n$\\Sigma_{\\rm ver}(E^{+})$ and\ntransitions $G_T$", "#cfe2f3"),
 (76, 13, "Observation model\nparity features,\nexact $y=B\\beta+A\\theta$", "#fce5cd"),
 (56, 13, "Identification\nnuisance projected,\nexact covariance", "#fce5cd"),
 (36, 13, "Decision\ntests, residual monitor,\ntargeted hardening", "#d9ead3"),
]
for x, y, t, col in boxes:
    ax.add_patch(FancyBboxPatch((x - 8.5, y - 6), 17, 12, boxstyle="round,pad=0.4", fc=col, ec="0.35", lw=0.7))
    ax.text(x, y, t, ha="center", va="center", fontsize=6.6)
arr = dict(arrowstyle="->", lw=0.9, color="0.25")
for (a_, b_) in [((44.8, 33), (47.2, 33)), ((64.8, 33), (67.2, 33)), ((67.2, 13), (64.8, 13)), ((47.2, 13), (44.8, 13))]:
    ax.annotate("", xy=b_, xytext=a_, arrowprops=arr)
ax.annotate("", xy=(76, 19.6), xytext=(76, 26.4), arrowprops=arr)
ax.text(86.5, 23, "switch along $G_T$;\nrecord detectors", fontsize=6.2, color="0.25", va="center")
ax.annotate("", xy=(36, 26.4), xytext=(36, 19.6), arrowprops=dict(arrowstyle="->", lw=0.9, color="#cc0000"))
ax.text(34.5, 23, "alarm: harden against\nflagged pairs, re-verify", fontsize=6.2, color="#cc0000", ha="right", va="center")
ax.annotate("", xy=(67.2, 29), xytext=(44.8, 16), arrowprops=dict(arrowstyle="->", lw=0.9, color="#38761d", ls="--"))
ax.text(57, 21.2, "selected working unit", fontsize=6.2, color="#38761d", ha="center", rotation=29)
fig.savefig(f"{O}/Fig1_overview.pdf", bbox_inches="tight"); plt.close(fig)

# ---------------- Fig 3: verified bank and frontier, rule-based and augmented with synthesized units
fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.15))
for code in ["color", "surface"]:
    r = J(f"e8_{code}.json"); rad = r["radii"]; nU = r["n_U"]
    for key, ls, mk in [("frontier_rule", "--", "s"), ("frontier_all", "-", "o")]:
        fr = [r[key][str(x)] for x in rad]
        axs[0].plot(rad, [len(f["bank"]) for f in fr], mk + ls, ms=3, color=C[code], label=L[code] if key == "frontier_all" else None)
        axs[1].plot(rad, [f["n_ident"] / nU for f in fr], mk + ls, ms=3, color=C[code])
        axs[2].semilogy(rad, [f["smin"] if f["smin"] > 0 else np.nan for f in fr], mk + ls, ms=3, color=C[code])
        best = [min([r["durations"][n] for n in f["bank"]], default=np.nan) for f in fr]
        axs[3].plot(rad, np.array(best) / r["durations"]["ref"], mk + ls, ms=3, color=C[code])
    axs[1].axhline(r["single_ref_identifiable"] / nU, color=C[code], ls=":", lw=1)
axs[0].set_ylabel("verified units"); axs[1].set_ylabel("identifiable fraction of $\\mathcal{U}$")
axs[2].set_ylabel("$\\sigma_{\\min}$ on identifiable set"); axs[3].set_ylabel("shortest verified unit / reference")
for a in axs: a.set_xlabel("radius of $E^{+}$")
axs[0].legend(frameon=False, fontsize=5.6, loc="upper right", handlelength=1.2, borderaxespad=0.1)
axs[3].text(1.0, 1.42, "solid: with synthesis\ndashed: rules only", fontsize=5.8)
for a, t in zip(axs, "abcd"): a.set_title(f"({t})", loc="left", fontsize=8, weight="bold")
fig.tight_layout(w_pad=0.6); fig.savefig(f"{O}/Fig3_frontier.pdf"); plt.close(fig)

# ---------------- Fig 4: model validation (40 independent samples per unit)
from scipy import stats as _st
r = J("e2_color.json")
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.4))
for name, mk, col in [("ref", "o", "#1f77b4"), ("ystripe-all", "s", "#ff7f0e")]:
    p = np.array(r[name]["pred"]); e = np.array(r[name]["emp"]); sd = np.array(r[name]["sd"])
    axs[0].errorbar(p, e, yerr=sd, fmt=mk, ms=2, lw=0.4, alpha=0.6, color=col, label=name)
    axs[1].hist(r[name]["z_mean"], bins=12, histtype="step", color=col,
                label=f"{name}: {r[name]['z_mean_avg']:+.2f} $\\pm$ {r[name]['z_mean_se']:.2f}")
    axs[2].hist(r[name]["chi2"], bins=12, histtype="step", density=True, color=col, label=name)
lim = [0, max(np.max(r["ref"]["pred"]), np.max(r["ref"]["emp"])) * 1.05]
axs[0].plot(lim, lim, "k-", lw=0.6); axs[0].set_xlabel("predicted $y_u$ (exact parity model)"); axs[0].set_ylabel("sampled $\\hat y_u$ (one sample)")
axs[0].legend(frameon=False, fontsize=6.5)
axs[1].axvline(0, color="k", lw=0.6); axs[1].set_xlabel("mean standardized residual of a sample"); axs[1].set_ylabel("samples"); axs[1].legend(frameon=False, fontsize=5.8, loc="upper left")
axs[1].set_ylim(0, axs[1].get_ylim()[1] * 1.35)
nf = r["ref"]["n_features"]; q = np.linspace(nf - 70, nf + 70, 200)
axs[2].plot(q, _st.chi2(nf).pdf(q), "k:", lw=0.9, label=f"$\\chi^2_{{{nf}}}$")
axs[2].set_xlabel("whitened residual statistic"); axs[2].set_ylabel("density"); axs[2].legend(frameon=False, fontsize=6)
for a, t in zip(axs, "abc"): a.set_title(f"({t})", loc="left", fontsize=8, weight="bold")
fig.tight_layout(); fig.savefig(f"{O}/Fig4_validation.pdf"); plt.close(fig)

# ---------------- Fig 5: finite-sample decisions
r = J("e3_color.json"); N = np.array(r["N"])
fig, ax = plt.subplots(figsize=(3.6, 2.5))
ax.semilogx(N, r["power"], "o-", color="#38761d", label="empirical power")
ax.semilogx(N, r["false_alarm"], "s-", color="#cc0000", label="empirical false alarm")
ax.semilogx(N, np.minimum(1, r["bound"]), "k--", lw=0.8, label="Bernstein bound (Prop. 4)")
ax.axvline(r["N_sufficient_alpha05"], color="0.4", ls=":", lw=0.8); ax.axhline(0.05, color="0.6", lw=0.5)
ax.text(r["N_sufficient_alpha05"] * 1.1, 0.75, "sufficient $N$\n(Prop. 4), $\\alpha=0.05$", fontsize=6.5)
ax.set_xlabel("trajectories per arm $N$"); ax.set_ylabel("probability"); ax.legend(frameon=False, fontsize=6.3, loc="center right", bbox_to_anchor=(1.0, 0.42))
fig.tight_layout(); fig.savefig(f"{O}/Fig5_power.pdf"); plt.close(fig)

# ---------------- Fig 6: estimation and monitoring
r = J("e4_color.json")
U = [tuple(e) for e in r["U"]]; ok = np.array(r["identifiable"]); act = set(map(tuple, r["active"]))
est = np.array(r["estimates"]); m = est.mean(0); s = est.std(0, ddof=1)
truth = np.array([r["theta_active"] if e in act else 0 for e in U])
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.4), gridspec_kw=dict(width_ratios=[1.6, 1, 1]))
idx = np.arange(len(U))
axs[0].errorbar(idx[ok], m[ok] * 1e3, yerr=s[ok] * 1e3, fmt="o", ms=2, lw=0.6, color="#1f77b4", label="identifiable")
axs[0].plot(idx[~ok], np.zeros((~ok).sum()), "x", color="0.5", ms=4, label="aliased (not estimated)")
axs[0].plot(idx, truth * 1e3, "_", color="#cc0000", ms=6, label="true $\\theta_e$")
axs[0].set_xlabel("pair index in $\\mathcal{U}$"); axs[0].set_ylabel("$\\hat\\theta_e$ ($10^{-3}$)"); axs[0].legend(frameon=False, fontsize=6)
nb = np.array([x[0] for x in r["omission_norms"]]); nbb = np.array([x[1] for x in r["omission_norms"]])
axs[1].semilogx(np.clip(nb / nbb, 1e-16, None), np.arange(len(nb)), "k.", ms=3)
axs[1].set_xlabel("$\\|b_\\perp\\|/\\|b\\|$"); axs[1].set_ylabel("omission (sorted)")
dof = r["dof"]; zq = lambda v: (np.array(v) - dof) / np.sqrt(2 * dof)
for lab, vals, col in [("null", r["null_Q"], "0.4"), ("visible", r["alt_Q"]["visible"], "#cc0000"), ("aliased", r["alt_Q"]["aliased"], "#1f77b4")]:
    axs[2].plot(zq(vals), np.full(len(vals), {"null": 0, "visible": 2, "aliased": 1}[lab]), "o", color=col, ms=3, alpha=0.6)
zt = float(zq([r["threshold_chi2_99"]])[0])
axs[2].axvline(zt, color="k", ls=":", lw=0.8); axs[2].text(zt * 1.25, 2.25, "99% quantile", fontsize=6)
axs[2].set_xscale("symlog", linthresh=4); axs[2].set_yticks([0, 1, 2]); axs[2].set_yticklabels(["no\nomission", "blind\nomission", "visible\nomission"])
axs[2].set_xlabel("$(Q-\\nu)/\\sqrt{2\\nu}$"); axs[2].set_ylim(-0.5, 2.6); axs[2].set_xticks([-2, 0, 2, 10, 100, 1000]); axs[2].set_xticklabels(["$-2$", "0", "2", "10", "$10^2$", "$10^3$"])
axs[2].xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
for a, t in zip(axs, "abc"): a.set_title(f"({t})", loc="left", fontsize=8, weight="bold")
fig.tight_layout(); fig.savefig(f"{O}/Fig6_estimation_monitoring.pdf"); plt.close(fig)

# ---------------- Fig 7: protection under drift (10 replicates, 3 scenarios)
r = J("e5_surface.json"); logs = r["log"]; seeds = r["seeds"]
pols = ["fixed-ref", "uniform-switching", "adaptive", "fixed-serialized", "oracle"]
cols = {"fixed-ref": "#cc0000", "fixed-serialized": "#1f77b4", "uniform-switching": "0.5", "adaptive": "#38761d", "oracle": "k"}
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw=dict(width_ratios=[1.2, 1]))
W = r["windows"]
for p in pols:
    R7 = np.array([[next(x["failures"] / x["elapsed"] for x in logs if x["scenario"] == "step-w4" and x["policy"] == p
                        and x["seed"] == s and x["window"] == w) for w in range(W)] for s in seeds])
    axs[0].semilogy(range(W), R7.mean(0), "o-" if p != "oracle" else "--", ms=2.5, lw=1, color=cols[p], label=p)
    axs[0].fill_between(range(W), R7.min(0), R7.max(0), color=cols[p], alpha=0.12)
axs[0].axvline(3.5, color="k", ls=":", lw=0.8); axs[0].text(3.6, 1.3e-6, "onset", fontsize=6.5)
axs[0].set_xlabel("window (scenario step-w4)"); axs[0].set_ylabel("logical failures per unit time")
h, l = axs[0].get_legend_handles_labels()
scen = r["scenarios"]; xoff = np.linspace(-0.3, 0.3, len(pols))
for i, p in enumerate(pols):
    m = [r["summary"][sc][p]["total"]["mean"] for sc in scen]
    lo = [r["summary"][sc][p]["total"]["min"] for sc in scen]; hi = [r["summary"][sc][p]["total"]["max"] for sc in scen]
    axs[1].errorbar(np.arange(len(scen)) + xoff[i], m, yerr=[np.array(m) - lo, np.array(hi) - m], fmt="o", ms=3,
                    color=cols[p], capsize=2, lw=0.8)
axs[1].set_yscale("log"); axs[1].set_xticks(range(len(scen))); axs[1].set_xticklabels(scen)
axs[1].set_ylabel("time-averaged failure rate")
for a, t in zip(axs, "ab"): a.set_title(f"({t})", loc="left", fontsize=8, weight="bold")
fig.tight_layout(rect=(0, 0.08, 1, 1)); fig.legend(h, l, loc="lower center", ncol=5, frameon=False, fontsize=6.5)
fig.savefig(f"{O}/Fig7_protection.pdf"); plt.close(fig)
# ---------------- Fig 8: targeted hardening under a localized defect and break-even map
r = J("e9_surface.json"); logs = r["log"]; seeds = r["seeds"]; W = r["windows"]
pols = ["fixed-ref", "hedge-rule", "hedge-cf", "adaptive-hedge", "adaptive-targeted", "oracle-targeted"]
names = {"fixed-ref": "reference", "hedge-rule": "rule-based hedge", "hedge-cf": "conflict-free hedge", "adaptive-hedge": "adaptive, to hedge",
         "adaptive-targeted": "adaptive, targeted", "oracle-targeted": "oracle (privileged)"}
cols = {"fixed-ref": "#cc0000", "hedge-rule": "#1f77b4", "hedge-cf": "#9467bd", "adaptive-hedge": "0.5", "adaptive-targeted": "#38761d", "oracle-targeted": "k"}
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.75))
site = "data-27"
for p in pols:
    R_ = np.array([[next(x["failures"] / x["elapsed"] for x in logs if x["site"] == site and x["policy"] == p and x["seed"] == s and x["window"] == w)
                    for w in range(W)] for s in seeds]) * 1e5
    axs[0].plot(range(W), R_.mean(0), "o-" if p != "oracle-targeted" else "--", ms=2.3, lw=1, color=cols[p], label=names[p])
    axs[0].fill_between(range(W), R_.min(0), R_.max(0), color=cols[p], alpha=0.12)
axs[0].axvline(r["onset"] - 0.5, color="k", ls=":", lw=0.8)
axs[0].set_xlabel("window (defect on a data qubit)"); axs[0].set_ylabel("failures per gate moment ($10^{-5}$)")
h, l = axs[0].get_legend_handles_labels()
sites = list(r["sites"]); xoff = np.linspace(-0.32, 0.32, len(pols))
for i, p in enumerate(pols):
    for k, st_ in enumerate(sites):
        per = np.array([np.mean([x["failures"] / x["elapsed"] for x in logs if x["site"] == st_ and x["policy"] == p and x["seed"] == s]) for s in seeds]) * 1e5
        axs[1].errorbar(k + xoff[i], per.mean(), yerr=[[max(0.0, per.mean() - per.min())], [max(0.0, per.max() - per.mean())]], fmt="o", ms=3, color=cols[p], capsize=2, lw=0.8)
axs[1].set_xticks(range(len(sites))); axs[1].set_xticklabels(["data qubit", "auxiliary qubit"]); axs[1].set_xlabel("site of the defect"); axs[1].set_ylabel("time-averaged failure rate ($10^{-5}$)")
g = lambda st_, lab: r["rates"][f"{site}|{st_}|{lab}"]["rate"] * 1e5
Tc = np.linspace(0, 30, 200)
for hedge, col in [("hedge-cf", "#9467bd"), ("hedge-rule", "#1f77b4")]:
    for post, ls in [("targeted+probes", "-"), ("targeted", "--")]:
        gain_c = g("clean", hedge) - g("clean", "ref+probes"); gain_p = g("exposed", hedge) - g("exposed", post)
        loss = g("exposed", "ref+probes") - g("exposed", hedge)
        if gain_p > 0:
            Te = 1 + (loss - Tc * gain_c) / gain_p; axs[2].plot(Tc, np.clip(Te, 1, None), ls, color=col, lw=1)
        else:
            Tcs = np.linspace(0, 30, 200); Te = 1 + (Tcs * gain_c - loss) / (-gain_p); axs[2].plot(Tcs[Te >= 1], Te[Te >= 1], ls, color=col, lw=1)
axs[2].plot([r["onset"]], [W - r["onset"]], "k*", ms=6); axs[2].set_xlim(0, 30); axs[2].set_ylim(1, 30)
axs[2].set_xlabel("coupling-free windows"); axs[2].set_ylabel("windows with the defect")
axs[2].text(29.5, 2.2, "adaptive, targeted is better\nabove or right of each line\nviolet: vs conflict-free hedge\nblue: vs rule-based hedge\ndashed: no probing after hardening", fontsize=5.4, ha="right", va="bottom")
for a, t in zip(axs, "abc"): a.set_title(f"({t})", loc="left", fontsize=8, weight="bold")
fig.tight_layout(rect=(0, 0.09, 1, 1)); fig.legend(h, l, loc="lower center", ncol=6, frameon=False, fontsize=6.2)
fig.savefig(f"{O}/Fig8_targeted.pdf"); plt.close(fig)
print("figures written")
