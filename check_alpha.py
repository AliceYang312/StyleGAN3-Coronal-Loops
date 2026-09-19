import pickle
import torch

network_pkl = (
    "training-runs/"
    "00020-stylegan3-t-train-gpus1-batch4-gamma8/"
    "network-snapshot-000100.pkl"
)

device = torch.device("cuda")

print(f"Loading: {network_pkl}")

with open(network_pkl, "rb") as f:
    data = pickle.load(f)

G = data["G_ema"].to(device)

print("\nLearned mask-conditioning strengths")
print("-----------------------------------")

for idx in sorted(G.synthesis.mask_inject_layers):
    alpha_param = getattr(G.synthesis, f"mask_alpha_{idx}")

    raw = alpha_param.item()
    alpha = torch.sigmoid(alpha_param).item()

    print(
        f"L{idx:02d}: "
        f"raw parameter = {raw:8.4f}   "
        f"alpha = {alpha:.4f}"
    )