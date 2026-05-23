import pandas as pd
import matplotlib.pyplot as plt

# Shared x/y
opt_steps = [10, 20, 40, 60, 80, 100]
diff_steps = [20, 50, 100, 200, 500]

# --- Data ---
psnr_vals = [
    [29.368, 29.909, 30.324, 30.500, 30.592, 30.643],
    [29.846, 30.323, 30.675, 30.808, 30.866, 30.888],
    [29.995, 30.436, 30.750, 30.862, 30.904, 30.914],
    [30.014, 30.434, 30.736, 30.838, 30.874, 30.880],
    [29.887, 30.294, 30.582, 30.683, 30.719, 30.728],
]
lpips_vals = [
    [0.195, 0.180, 0.167, 0.161, 0.158, 0.156],
    [0.191, 0.176, 0.164, 0.159, 0.156, 0.154],
    [0.190, 0.176, 0.165, 0.160, 0.157, 0.155],
    [0.192, 0.178, 0.167, 0.162, 0.159, 0.158],
    [0.196, 0.181, 0.170, 0.165, 0.162, 0.161],
]
ssim_vals = [
    [0.834, 0.846, 0.855, 0.859, 0.861, 0.861],
    [0.844, 0.854, 0.862, 0.865, 0.866, 0.866],
    [0.847, 0.857, 0.864, 0.866, 0.867, 0.867],
    [0.847, 0.857, 0.863, 0.866, 0.866, 0.867],
    [0.845, 0.854, 0.861, 0.863, 0.864, 0.864],
]

# Convert to DataFrames
df_psnr = pd.DataFrame(psnr_vals, index=diff_steps, columns=opt_steps)
df_lpips = pd.DataFrame(lpips_vals, index=diff_steps, columns=opt_steps)
df_ssim = pd.DataFrame(ssim_vals, index=diff_steps, columns=opt_steps)

# SITCOM baselines
sitcom_psnr = 29.93
sitcom_lpips = 0.172
sitcom_ssim = 0.846

# --- Plotting ---
fig, axes = plt.subplots(1, 3, figsize=(11, 3), dpi=500, sharex=True)
font_size = 11   # controls axis labels & legend
tick_size = 11    # controls tick label size

# PSNR
for d in diff_steps:
    axes[0].plot(opt_steps, df_psnr.loc[d], marker="o", label=f"NFE={d}")
axes[0].axhline(sitcom_psnr, color="black", linestyle="--", linewidth=1.2, label="SITCOM")
axes[0].set_xlabel("Optimization steps", fontsize=font_size)
axes[0].set_ylabel("PSNR (dB)", fontsize=font_size)
axes[0].tick_params(axis="both", labelsize=tick_size)
axes[0].grid(True, linestyle="--", alpha=0.4)

# LPIPS
for d in diff_steps:
    axes[1].plot(opt_steps, df_lpips.loc[d], marker="o", label=f"NFE={d}")
axes[1].axhline(sitcom_lpips, color="black", linestyle="--", linewidth=1.2, label="SITCOM")
axes[1].set_xlabel("Optimization steps", fontsize=font_size)
axes[1].set_ylabel("LPIPS ↓", fontsize=font_size)
axes[1].tick_params(axis="both", labelsize=tick_size)
axes[1].grid(True, linestyle="--", alpha=0.4)

# SSIM
for d in diff_steps:
    axes[2].plot(opt_steps, df_ssim.loc[d], marker="o", label=f"NFE={d}")
axes[2].axhline(sitcom_ssim, color="black", linestyle="--", linewidth=1.2, label="SITCOM")
axes[2].set_xlabel("Optimization steps", fontsize=font_size)
axes[2].set_ylabel("SSIM ↑", fontsize=font_size)
axes[2].tick_params(axis="both", labelsize=tick_size)
axes[2].grid(True, linestyle="--", alpha=0.4)

# Shared legend (top center)
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="upper center", ncol=6, fontsize=font_size, frameon=False)

plt.tight_layout(rect=[0, 0., 1, 0.92])  # leave space for legend
plt.savefig("exps/temp/metrics_ablation.png", dpi=500)
plt.show()
