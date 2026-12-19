import matplotlib.pyplot as plt
import numpy as np

SEEDS = [0, 1, 2]
W = 20
colors = {"vanilla": "tab:orange", "baseline": "tab:blue"}
styles = ["-", "--", ":"]

plt.figure(figsize=(9, 5))
for kind in ["vanilla", "baseline"]:
    for seed, ls in zip(SEEDS, styles):
        lengths = np.load(f"runs/{kind}_seed{seed}.npy")
        smooth = np.convolve(lengths, np.ones(W) / W, mode="valid")
        plt.plot(range(W - 1, len(lengths)), smooth, color=colors[kind], ls=ls,
                 lw=1.6, label=f"{kind}, seed {seed}")
        first = np.argmax(smooth >= 475) + W if (smooth >= 475).any() else None
        print(f"{kind:8s} seed {seed}: mean len all={lengths.mean():6.1f} "
              f"last100={lengths[-100:].mean():6.1f} first 20-ep mean>=475 at ep {first}")
plt.xlabel("episode")
plt.ylabel(f"steps balanced, {W}-episode mean (max 500)")
plt.title("REINFORCE on CartPole-v1: with vs without a learned baseline V(s)")
plt.legend(ncol=2, fontsize=9, loc="upper center", bbox_to_anchor=(0.5, -0.13))
plt.grid(alpha=0.3)
plt.savefig("baseline_vs_vanilla.png", dpi=120, bbox_inches="tight")
print("saved baseline_vs_vanilla.png")
