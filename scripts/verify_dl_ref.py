"""Generate PyTorch 2.11.0 reference values for ai/moondl differential tests."""
import json
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)

# 1. 2-layer MLP + CrossEntropy + 3 steps AdamW
x = torch.tensor([[1.0, 2.0], [-1.0, 0.5], [0.5, -1.5]], dtype=torch.float64)
y_idx = torch.tensor([0, 1, 0], dtype=torch.long)

w1 = torch.tensor([[0.1, -0.2, 0.3], [0.4, 0.5, -0.1]], dtype=torch.float64, requires_grad=True)
b1 = torch.tensor([0.0, 0.1, -0.1], dtype=torch.float64, requires_grad=True)
w2 = torch.tensor([[0.2, -0.3], [-0.4, 0.1], [0.5, 0.2]], dtype=torch.float64, requires_grad=True)
b2 = torch.tensor([0.05, -0.05], dtype=torch.float64, requires_grad=True)

h0 = F.relu(x @ w1 + b1)
logits0 = h0 @ w2 + b2
loss0 = F.cross_entropy(logits0, y_idx)
loss0.backward()
grad_w1_0 = w1.grad.clone()

opt = torch.optim.AdamW([w1, b1, w2, b2], lr=0.05, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
losses = [float(loss0.item())]
for step in range(3):
    opt.zero_grad()
    h = F.relu(x @ w1 + b1)
    lg = h @ w2 + b2
    ls = F.cross_entropy(lg, y_idx)
    ls.backward()
    opt.step()
    if step < 2:
        # record next loss
        with torch.no_grad():
            h_n = F.relu(x @ w1 + b1)
            losses.append(float(F.cross_entropy(h_n @ w2 + b2, y_idx).item()))

# 2. LayerNorm
ln_x = torch.tensor([[1.0, 2.0, 3.0, 4.0], [2.0, 0.0, -2.0, 4.0]], dtype=torch.float64)
ln = nn.LayerNorm(4, eps=1e-5, dtype=torch.float64)
with torch.no_grad():
    ln.weight.fill_(1.0)
    ln.bias.fill_(0.0)
    ln_out = ln(ln_x)

# 3. Conv2d (1, 1, 4, 4) with 2x2 kernel, stride=1, pad=0
conv_in = torch.arange(1.0, 17.0, dtype=torch.float64).reshape(1, 1, 4, 4)
conv_k = torch.tensor([[[[1.0, 0.5], [-0.5, 1.0]]]], dtype=torch.float64)
conv_out = F.conv2d(conv_in, conv_k, stride=1, padding=0)

print(json.dumps({
    "logits0": logits0.detach().flatten().tolist(),
    "loss0": float(loss0.item()),
    "grad_w1_0": grad_w1_0.flatten().tolist(),
    "losses_after_steps": losses,
    "w1_after_3": w1.detach().flatten().tolist(),
    "ln_out": ln_out.flatten().tolist(),
    "conv_out": conv_out.flatten().tolist(),
}, indent=2))
