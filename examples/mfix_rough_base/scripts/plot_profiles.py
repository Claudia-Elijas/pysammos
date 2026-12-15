"""Plot the time-averaged profiles saved by verify_cg.py. Usage: python plot_profiles.py RUNDIR title out.png"""
import sys, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
run, title, out = sys.argv[1:4]
p = np.load(f"{run}/verify_profiles.npz")
y = p["y"] * 1e3; tot = p["sigma_c_y"] + p["P_y"]; pred = p["pred"]; K = float(p["K"])
B, O, T2, S = "#257de0", "#f47230", "#191919", "#666666"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": S, "axes.labelcolor": T2, "xtick.color": S, "ytick.color": S})
fig, ax = plt.subplots(1, 3, figsize=(10, 3.8), sharey=True)
for a in ax:
    a.axhspan(-2, 1.6, color="#eeeeee", lw=0); a.grid(color="#e5e5e5", lw=0.6); a.spines[["top", "right"]].set_visible(False)
ax[0].plot(tot[:, 1] / K, y, color=B, lw=2, label="CG  $\\sigma_{yy}$")
ax[0].plot(pred[:, 1] / K, y, color=B, lw=1.2, ls="--", label="balance  $\\int(t_y-\\rho g_y)$")
ax[0].plot(-tot[:, 0] / K, y, color=O, lw=2, label="CG  $-\\sigma_{xy}$")
ax[0].plot(-pred[:, 0] / K, y, color=O, lw=1.2, ls="--", label="balance  $-\\int(t_x-\\rho g_x)$")
ax[0].set_xlabel("stress (Pa)"); ax[0].set_ylabel("height y (mm)"); ax[0].legend(frameon=False, fontsize=7.5, loc="upper right")
ax[1].plot(p["rho"] / K if K != 1 else p["rho"], y, color=B, lw=2); ax[1].set_xlabel("density $\\rho$ (kg/m$^3$)" if K == 1 else "$\\rho / K$ (kg/m$^2$)")
ax[2].plot(p["t"][:, 1] / K, y, color=B, lw=2, label="$t_y$"); ax[2].plot(p["t"][:, 0] / K, y, color=O, lw=2, label="$t_x$")
ax[2].set_xlabel("base force density $t$ (N/m$^3$)" if K == 1 else "$t / K$ (N/m$^2$)"); ax[2].legend(frameon=False, fontsize=8)
ax[0].text(0.02, 0.02, "rough base", transform=ax[0].transAxes, color=S, fontsize=7.5)
fig.suptitle(title, color=T2, fontsize=10); fig.tight_layout(); fig.savefig(out, dpi=150)
