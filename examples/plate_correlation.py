"""Correlate a 'test' modal model against an 'analysis' model of the same plate.

There is no measured data shipped with the repo, so this builds a small synthetic
case: an analysis mode set, and a test set that is the same modes reordered,
rescaled, sign-flipped, lightly noised, with frequencies shifted a few percent
and one extra spurious test mode. It then pairs the modes, prints the correlation
table, and plots the cross-MAC matrix.
"""

import numpy as np
import matplotlib.pyplot as plt

from modal_correlation import mac_matrix, correlation_table, format_table, comac

rng = np.random.default_rng(7)
n_dof, n_modes = 24, 6

analysis = rng.standard_normal((n_dof, n_modes))
f_analysis = np.array([48.0, 121.0, 133.0, 260.0, 305.0, 410.0])

perm = [1, 0, 3, 2, 5, 4]                       # modes come out reordered
scales = rng.uniform(-3, 3, n_modes)
test = analysis[:, perm] * scales
test += 0.03 * rng.standard_normal(test.shape)  # measurement noise
f_test = f_analysis[perm] * rng.uniform(0.97, 1.03, n_modes)

# One spurious test mode with no analysis partner.
test = np.column_stack([test, rng.standard_normal(n_dof)])
f_test = np.append(f_test, 175.0)

rows = correlation_table(test, f_test, analysis, f_analysis, mac_threshold=0.5)
print(format_table(rows))
print("\nspurious/unpaired test modes are dropped below the 0.5 MAC threshold")

fig, ax = plt.subplots(figsize=(4.6, 4.0))
im = ax.imshow(mac_matrix(test, analysis), vmin=0, vmax=1, cmap="viridis")
ax.set_xlabel("analysis mode")
ax.set_ylabel("test mode")
ax.set_title("cross-MAC matrix")
fig.colorbar(im, ax=ax, shrink=0.85, label="MAC")
fig.tight_layout()
fig.savefig("cross_mac.png", dpi=160)
print("wrote cross_mac.png")
