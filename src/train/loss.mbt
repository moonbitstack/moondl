// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Differentiable Charbonnier robust L1 loss `mean(sqrt((pred - target)^2 + eps^2))`.
pub fn charbonnier_loss(
  pred : @jax_spec.Tensor,
  target : @jax_spec.Tensor,
  eps~ : Double = 1.0e-3,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let d = pred - target
  (d * d + @jax_spec.Tensor::scalar(eps * eps)).sqrt().mean()
}

///|
/// Anisotropic Total Variation regularization loss encouraging spatial smoothness.
pub fn tv_loss(
  x : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let n = x.shape()[0]
  if n <= 1 {
    return @jax_spec.Tensor::scalar(0.0)
  }
  let diff = x.slice_axis(start=1, end=n, axis=0) -
    x.slice_axis(start=0, end=n - 1, axis=0)
  diff.abs().mean()
}

///|
/// Binary Focal Loss down-weighting easy examples with factor `(1 - p_t)^gamma`.
pub fn focal_loss(
  logits : @jax_spec.Tensor,
  targets : @jax_spec.Tensor,
  gamma~ : Double = 2.0,
  alpha~ : Double = 0.25,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let p = logits.sigmoid()
  let eps = @jax_spec.Tensor::scalar(1.0e-7)
  let one = @jax_spec.Tensor::scalar(1.0)
  let pt = targets * p + (one - targets) * (one - p)
  let weight = (one - pt).pow_scalar(gamma)
  let bce = -(targets * (p + eps).log() +
    (one - targets) * (one - p + eps).log())
  (@jax_spec.Tensor::scalar(alpha) * weight * bce).mean()
}

///|
/// Soft Sørensen-Dice segmentation loss `1 - (2*I + smooth) / (|P| + |T| + smooth)`.
pub fn dice_loss(
  probs : @jax_spec.Tensor,
  targets : @jax_spec.Tensor,
  smooth~ : Double = 1.0e-5,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let s = @jax_spec.Tensor::scalar(smooth)
  let inter = (probs * targets).sum()
  let denom = probs.sum() + targets.sum() + s
  @jax_spec.Tensor::scalar(1.0) -
  (@jax_spec.Tensor::scalar(2.0) * inter + s) / denom
}

///|
/// Asymmetric Tversky segmentation loss weighting false positives (`alpha`) vs false negatives (`beta`).
pub fn tversky_loss(
  probs : @jax_spec.Tensor,
  targets : @jax_spec.Tensor,
  alpha~ : Double = 0.5,
  beta~ : Double = 0.5,
  smooth~ : Double = 1.0e-5,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let one = @jax_spec.Tensor::scalar(1.0)
  let tp = (probs * targets).sum()
  let fp = (probs * (one - targets)).sum()
  let fn_ = ((one - probs) * targets).sum()
  let s = @jax_spec.Tensor::scalar(smooth)
  one -
  (tp + s) /
  (
    tp +
    @jax_spec.Tensor::scalar(alpha) * fp +
    @jax_spec.Tensor::scalar(beta) * fn_ +
    s
  )
}

///|
/// Symmetric InfoNCE contrastive loss over similarity matrix `[N, N]`.
pub fn info_nce_loss(
  sim_matrix : @jax_spec.Tensor,
  temp~ : Double = 0.07,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let n = sim_matrix.shape()[0]
  let scaled = sim_matrix / @jax_spec.Tensor::scalar(temp)
  let log_probs = @nn.log_softmax(scaled)
  let eye = Array::make(n * n, 0.0)
  for i = 0; i < n; i = i + 1 {
    eye[i * n + i] = 1.0
  }
  let target = @jax_spec.Tensor::from_array(eye, shape=[n, n])
  -(target * log_probs).sum() / @jax_spec.Tensor::scalar(n.to_double())
}

///|
/// Kahneman-Tversky Optimization (`KTO`) unpaired preference alignment loss.
pub fn kto_loss(
  log_pi : @jax_spec.Tensor,
  log_ref : @jax_spec.Tensor,
  desirable : Bool,
  beta~ : Double = 0.1,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let margin = @jax_spec.Tensor::scalar(beta) * (log_pi - log_ref)
  let signed = if desirable { margin } else { -margin }
  (@jax_spec.Tensor::scalar(1.0) - signed.sigmoid()).mean()
}

///|
/// Mean absolute error (`L1`) loss `mean(|pred - target|)`.
pub fn l1_loss(
  pred : @jax_spec.Tensor,
  target : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  (pred - target).abs().mean()
}

///|
/// Smooth L1 (Huber-like) loss transitioning from quadratic below `beta` to linear above `beta`.
pub fn smooth_l1_loss(
  pred : @jax_spec.Tensor,
  target : @jax_spec.Tensor,
  beta~ : Double = 1.0,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let d = (pred - target).abs().to_doubles()
  let mut acc = 0.0
  let b = beta.max(1.0e-12)
  for v in d {
    acc = acc + (if v < b { 0.5 * v * v / b } else { v - 0.5 * b })
  }
  @jax_spec.Tensor::scalar(acc / d.length().to_double().max(1.0))
}

///|
/// Cross-entropy loss with label smoothing over `[N, C]` logits and class indices.
pub fn label_smoothing_ce(
  logits : @jax_spec.Tensor,
  targets : ArrayView[Int32],
  smoothing~ : Double = 0.1,
) -> Double raise @jax_spec.Refused {
  let sh = logits.shape()
  if sh.length() != 2 || sh[0] != targets.length() {
    raise @jax_spec.ShapeMismatch(
      "label_smoothing_ce: expected [N, C] matching targets length",
    )
  }
  let (n, c) = (sh[0], sh[1])
  let lp = @nn.log_softmax(logits).to_doubles()
  let eps = smoothing.max(0.0).min(1.0)
  let off = eps / c.to_double()
  let on = 1.0 - eps + off
  let mut acc = 0.0
  for i = 0; i < n; i = i + 1 {
    let t = targets[i]
    for j = 0; j < c; j = j + 1 {
      let w = if j == t { on } else { off }
      acc = acc - w * lp[i * c + j]
    }
  }
  acc / n.to_double().max(1.0)
}

///|
/// Global Structural Similarity (`1 - SSIM`) perceptual loss between `pred` and `target`.
pub fn ssim_loss(
  pred : @jax_spec.Tensor,
  target : @jax_spec.Tensor,
  c1~ : Double = 0.0001,
  c2~ : Double = 0.0009,
) -> Double raise @jax_spec.Refused {
  let x = pred.to_doubles()
  let y = target.to_doubles()
  let n = x.length()
  if n == 0 || n != y.length() {
    raise @jax_spec.ShapeMismatch("ssim_loss: shape mismatch")
  }
  let nf = n.to_double()
  let mut mx = 0.0
  let mut my = 0.0
  for i = 0; i < n; i = i + 1 {
    mx = mx + x[i]
    my = my + y[i]
  }
  mx = mx / nf
  my = my / nf
  let mut vx = 0.0
  let mut vy = 0.0
  let mut cov = 0.0
  for i = 0; i < n; i = i + 1 {
    let dx = x[i] - mx
    let dy = y[i] - my
    vx = vx + dx * dx
    vy = vy + dy * dy
    cov = cov + dx * dy
  }
  vx = vx / nf
  vy = vy / nf
  cov = cov / nf
  let num = (2.0 * mx * my + c1) * (2.0 * cov + c2)
  let den = (mx * mx + my * my + c1) * (vx + vy + c2)
  1.0 - num / den.max(1.0e-12)
}

///|
/// Complete IoU (`CIoU`) bounding-box regression loss over `[N, 4]` boxes `[x1, y1, x2, y2]`.
pub fn ciou_loss(
  pred_boxes : @jax_spec.Tensor,
  target_boxes : @jax_spec.Tensor,
) -> Double raise @jax_spec.Refused {
  let sp = pred_boxes.shape()
  let st = target_boxes.shape()
  if sp.length() != 2 || sp[1] != 4 || sp != st {
    raise @jax_spec.ShapeMismatch("ciou_loss: expected matching [N, 4] boxes")
  }
  let n = sp[0]
  let p = pred_boxes.to_doubles()
  let t = target_boxes.to_doubles()
  let eps = 1.0e-7
  let pi = @math.PI
  let mut acc = 0.0
  for i = 0; i < n; i = i + 1 {
    let b = i * 4
    let (px1, py1, px2, py2) = (p[b], p[b + 1], p[b + 2], p[b + 3])
    let (tx1, ty1, tx2, ty2) = (t[b], t[b + 1], t[b + 2], t[b + 3])
    let ix1 = px1.max(tx1)
    let iy1 = py1.max(ty1)
    let ix2 = px2.min(tx2)
    let iy2 = py2.min(ty2)
    let iw = (ix2 - ix1).max(0.0)
    let ih = (iy2 - iy1).max(0.0)
    let inter = iw * ih
    let pw = (px2 - px1).max(eps)
    let ph = (py2 - py1).max(eps)
    let tw = (tx2 - tx1).max(eps)
    let th = (ty2 - ty1).max(eps)
    let union = (pw * ph + tw * th - inter).max(eps)
    let iou = inter / union
    let pcx = 0.5 * (px1 + px2)
    let pcy = 0.5 * (py1 + py2)
    let tcx = 0.5 * (tx1 + tx2)
    let tcy = 0.5 * (ty1 + ty2)
    let rho2 = (pcx - tcx) * (pcx - tcx) + (pcy - tcy) * (pcy - tcy)
    let cw = px2.max(tx2) - px1.min(tx1)
    let ch = py2.max(ty2) - py1.min(ty1)
    let c2 = (cw * cw + ch * ch).max(eps)
    let d_atan = @math.atan(tw / th) - @math.atan(pw / ph)
    let v = 4.0 / (pi * pi) * d_atan * d_atan
    let alpha = v / (1.0 - iou + v + eps)
    acc = acc + (1.0 - iou + rho2 / c2 + alpha * v)
  }
  acc / n.to_double().max(1.0)
}

///|
/// Binary Lovász-Hinge surrogate IoU loss over flattened `logits` and `{0, 1}` `targets`.
pub fn lovasz_hinge_loss(
  logits : @jax_spec.Tensor,
  targets : @jax_spec.Tensor,
) -> Double raise @jax_spec.Refused {
  let ld = logits.to_doubles()
  let td = targets.to_doubles()
  let n = ld.length()
  if n == 0 || n != td.length() {
    raise @jax_spec.ShapeMismatch("lovasz_hinge_loss: shape mismatch")
  }
  let pairs : Array[(Double, Double)] = []
  for i = 0; i < n; i = i + 1 {
    let sign = if td[i] > 0.5 { 1.0 } else { -1.0 }
    let err = 1.0 - ld[i] * sign
    pairs.push((err, td[i]))
  }
  pairs.sort_by((a, b) => b.0.compare(a.0))
  let mut gts = 0.0
  for p in pairs {
    gts = gts + p.1
  }
  let mut inter = gts
  let mut union = gts
  let mut prev_j = 0.0
  let mut loss = 0.0
  for p in pairs {
    inter = inter - p.1
    union = union + (1.0 - p.1)
    let j = if union > 0.0 { 1.0 - inter / union } else { 0.0 }
    let grad = j - prev_j
    prev_j = j
    if p.0 > 0.0 {
      loss = loss + p.0 * grad
    }
  }
  loss
}

///|
fn log_add_exp(a : Double, b : Double) -> Double {
  if a <= -1.0e200 {
    b
  } else if b <= -1.0e200 {
    a
  } else if a > b {
    a + @math.ln(1.0 + @math.exp(b - a))
  } else {
    b + @math.ln(1.0 + @math.exp(a - b))
  }
}

///|
/// Exact Connectionist Temporal Classification (`CTC`) negative log-likelihood loss.
/// `log_probs` has shape `[T, C]` (already log-softmaxed along axis 1).
pub fn ctc_loss(
  log_probs : @jax_spec.Tensor,
  targets : ArrayView[Int32],
  blank~ : Int32 = 0,
) -> Double raise @jax_spec.Refused {
  let sh = log_probs.shape()
  if sh.length() != 2 {
    raise @jax_spec.ShapeMismatch("ctc_loss: expected [T, C] log_probs")
  }
  let (t_len, c_len) = (sh[0], sh[1])
  let lp = log_probs.to_doubles()
  let ext_len = 2 * targets.length() + 1
  let ext = Array::make(ext_len, blank)
  for i = 0; i < targets.length(); i = i + 1 {
    ext[2 * i + 1] = targets[i]
  }
  let neg_inf = -1.0e300
  let mut alpha = Array::make(ext_len, neg_inf)
  alpha[0] = lp[blank]
  if ext_len > 1 {
    alpha[1] = lp[ext[1]]
  }
  for t = 1; t < t_len; t = t + 1 {
    let next = Array::make(ext_len, neg_inf)
    for s = 0; s < ext_len; s = s + 1 {
      let mut acc = alpha[s]
      if s >= 1 {
        acc = log_add_exp(acc, alpha[s - 1])
      }
      if s >= 2 && ext[s] != blank && ext[s] != ext[s - 2] {
        acc = log_add_exp(acc, alpha[s - 2])
      }
      next[s] = acc + lp[t * c_len + ext[s]]
    }
    alpha = next
  }
  let final_ll = if ext_len == 1 {
    alpha[0]
  } else {
    log_add_exp(alpha[ext_len - 1], alpha[ext_len - 2])
  }
  -final_ll
}
