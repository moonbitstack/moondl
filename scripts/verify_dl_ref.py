"""Generate PyTorch 2.11.0 reference values for ai/moondl differential tests."""
import json
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(42)

# 1. Conv1d (1, 2, 6) with (2, 2, 3), stride=1, pad=1, bias=[0.1, -0.2]
c1_x = torch.arange(1.0, 13.0, dtype=torch.float64).reshape(1, 2, 6)
c1_w = torch.arange(1.0, 13.0, dtype=torch.float64).reshape(2, 2, 3) * 0.1
c1_b = torch.tensor([0.1, -0.2], dtype=torch.float64)
c1_out = F.conv1d(c1_x, c1_w, bias=c1_b, stride=1, padding=1)

# 2. RMSNorm
rms_x = torch.tensor([[1.0, 2.0, 3.0, 4.0], [-1.0, 0.5, 2.0, -3.5]], dtype=torch.float64)
rms_ms = (rms_x * rms_x).mean(dim=1, keepdim=True)
rms_out = rms_x / torch.sqrt(rms_ms + 1e-6)

# 3. GroupNorm (2 groups, 4 channels, N=2)
gn_x = torch.tensor([[1.0, 3.0, 2.0, 6.0], [0.0, 4.0, -2.0, 2.0]], dtype=torch.float64)
gn = nn.GroupNorm(num_groups=2, num_channels=4, eps=1e-5, dtype=torch.float64)
with torch.no_grad():
    gn.weight.fill_(1.0)
    gn.bias.fill_(0.0)
    gn_out = gn(gn_x)

# 4. BatchNorm1d (eval & train single step)
bn_x = torch.tensor([[1.0, 2.0], [3.0, 6.0], [5.0, 10.0]], dtype=torch.float64)
bn = nn.BatchNorm1d(2, eps=1e-5, momentum=0.1, dtype=torch.float64)
bn.train()
with torch.no_grad():
    bn_train_out = bn(bn_x)
    bn_rm = bn.running_mean.clone()
    bn_rv = bn.running_var.clone()
bn.eval()
with torch.no_grad():
    bn_eval_out = bn(bn_x)

# 5. Activations: leaky_relu, elu, softplus, gelu, silu
act_x = torch.tensor([-2.0, -0.5, 0.0, 0.5, 2.0], dtype=torch.float64)
leaky_out = F.leaky_relu(act_x, negative_slope=0.1)
elu_out = F.elu(act_x, alpha=1.0)
sp_out = F.softplus(act_x, beta=1.0)
silu_out = F.silu(act_x)
gelu_tanh_out = F.gelu(act_x, approximate="tanh")

# 6. Huber & BCEWithLogits
pred = torch.tensor([0.0, 1.5, -3.0, 0.2], dtype=torch.float64)
targ = torch.tensor([0.5, 0.0, -1.0, 0.2], dtype=torch.float64)
huber_out = float(F.huber_loss(pred, targ, reduction="mean", delta=1.0).item())
bce_logits = torch.tensor([-2.0, 0.0, 1.5, 3.0], dtype=torch.float64)
bce_targ = torch.tensor([0.0, 1.0, 1.0, 0.0], dtype=torch.float64)
bce_out = float(F.binary_cross_entropy_with_logits(bce_logits, bce_targ).item())

# 7. RoPE (seq=3, dim=4, base=10000.0) interleaved pairs
rope_x = torch.tensor([[1.0, 2.0, 3.0, 4.0], [0.5, -1.0, 2.0, 0.5], [-1.0, 1.0, 0.0, 2.0]], dtype=torch.float64)
rope_out = []
for pos in range(3):
    row = []
    for i in range(0, 4, 2):
        theta = pos / (10000.0 ** (i / 4.0))
        c, s = math.cos(theta), math.sin(theta)
        x0, x1 = float(rope_x[pos, i]), float(rope_x[pos, i + 1])
        row.extend([x0 * c - x1 * s, x0 * s + x1 * c])
    rope_out.extend(row)

# 8. VAE ELBO loss
recon = torch.tensor([[0.5, 1.0], [2.0, 0.0]], dtype=torch.float64)
orig = torch.tensor([[1.0, 1.0], [1.0, 0.0]], dtype=torch.float64)
mu = torch.tensor([[0.2, -0.3], [0.1, 0.4]], dtype=torch.float64)
logvar = torch.tensor([[-0.5, 0.2], [0.0, -0.1]], dtype=torch.float64)
elbo_recon = ((recon - orig) ** 2).mean()
elbo_kl = -0.5 * (1.0 + logvar - mu * mu - torch.exp(logvar)).mean()
elbo_total = float((elbo_recon + 0.5 * elbo_kl).item())

# 9. Lion 1-step manual exact formula
g = torch.tensor([0.3, -0.4, 0.0, 0.8], dtype=torch.float64)
p = torch.tensor([1.0, -2.0, 0.5, 0.2], dtype=torch.float64)
m0 = torch.zeros_like(g)
lr, b1, b2, wd = 0.01, 0.9, 0.99, 0.1
c_lion = b1 * m0 + (1.0 - b1) * g
u_lion = -lr * (torch.sign(c_lion) + wd * p)
m1_lion = b2 * m0 + (1.0 - b2) * g

# 10. SGD with momentum 2 steps
w_s = torch.tensor([1.0, -1.0], dtype=torch.float64)
g_s1 = torch.tensor([0.5, -0.25], dtype=torch.float64)
g_s2 = torch.tensor([0.2, 0.4], dtype=torch.float64)
v_s = g_s1.clone()
w_s = w_s - 0.1 * v_s
v_s = 0.9 * v_s + g_s2
w_s = w_s - 0.1 * v_s

# 11. Warmup cosine schedule
def wcs(step, warm, total, peak):
    if step < warm and warm > 0:
        return peak * step / warm
    if step >= total:
        return 0.0
    prog = (step - warm) / (total - warm)
    return 0.5 * peak * (1.0 + math.cos(math.pi * prog))

print(json.dumps({
    "conv1d_out": c1_out.flatten().tolist(),
    "rms_out": rms_out.flatten().tolist(),
    "gn_out": gn_out.flatten().tolist(),
    "bn_train_out": bn_train_out.flatten().tolist(),
    "bn_rm": bn_rm.flatten().tolist(),
    "bn_rv": bn_rv.flatten().tolist(),
    "bn_eval_out": bn_eval_out.flatten().tolist(),
    "leaky_out": leaky_out.tolist(),
    "elu_out": elu_out.tolist(),
    "sp_out": sp_out.tolist(),
    "silu_out": silu_out.tolist(),
    "gelu_tanh_out": gelu_tanh_out.tolist(),
    "huber_out": huber_out,
    "bce_out": bce_out,
    "rope_out": rope_out,
    "elbo_total": elbo_total,
    "lion_u": u_lion.tolist(),
    "lion_m1": m1_lion.tolist(),
    "sgd_w_after_2": w_s.tolist(),
    "wcs": [wcs(0, 10, 100, 0.01), wcs(5, 10, 100, 0.01), wcs(10, 10, 100, 0.01), wcs(55, 10, 100, 0.01), wcs(100, 10, 100, 0.01)],
}, indent=2))
