///|
/// Direct Preference Optimization (DPO) loss `-log sigmoid(beta * ((pi_w - ref_w) - (pi_l - ref_l)))`.
pub fn dpo_loss(
  policy_chosen_logp : @jax_spec.Tensor,
  policy_rejected_logp : @jax_spec.Tensor,
  ref_chosen_logp : @jax_spec.Tensor,
  ref_rejected_logp : @jax_spec.Tensor,
  beta~ : Double = 0.1,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let margin = policy_chosen_logp -
    ref_chosen_logp -
    (policy_rejected_logp - ref_rejected_logp)
  @jax_spec.softplus(-(margin * @jax_spec.Tensor::scalar(beta))).mean()
}

///|
/// Identity Preference Optimization (IPO) squared margin loss.
pub fn ipo_loss(
  policy_chosen_logp : @jax_spec.Tensor,
  policy_rejected_logp : @jax_spec.Tensor,
  ref_chosen_logp : @jax_spec.Tensor,
  ref_rejected_logp : @jax_spec.Tensor,
  beta~ : Double = 0.1,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let margin = policy_chosen_logp -
    ref_chosen_logp -
    (policy_rejected_logp - ref_rejected_logp)
  let diff = margin - @jax_spec.Tensor::scalar(0.5 / beta)
  (diff * diff).mean()
}

///|
/// Odds Ratio Preference Optimization (ORPO) reference-free loss.
pub fn orpo_loss(
  chosen_logp : @jax_spec.Tensor,
  rejected_logp : @jax_spec.Tensor,
  beta~ : Double = 0.1,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let log_odds = chosen_logp - rejected_logp
  @jax_spec.softplus(-log_odds).mean() * @jax_spec.Tensor::scalar(beta) -
  chosen_logp.mean()
}

///|
/// Reference-free SimPO margin loss.
pub fn simpo_loss(
  chosen_avg_logp : @jax_spec.Tensor,
  rejected_avg_logp : @jax_spec.Tensor,
  beta~ : Double = 2.0,
  gamma~ : Double = 0.5,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let margin = (chosen_avg_logp - rejected_avg_logp) *
    @jax_spec.Tensor::scalar(beta) -
    @jax_spec.Tensor::scalar(gamma)
  @jax_spec.softplus(-margin).mean()
}

///|
/// SigLIP pairwise sigmoid contrastive loss on similarity matrix `logits : [B, B]`.
pub fn siglip_loss(
  logits : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let n = logits.shape()[0]
  let labels = Array::makei(n * n, fn(idx) {
    let r = idx / n
    let c = idx % n
    if r == c {
      1.0
    } else {
      -1.0
    }
  })
  let y = @jax_spec.Tensor::from_array(labels, shape=[n, n])
  @jax_spec.softplus(-(y * logits)).mean()
}

///|
/// Delegate binary ROC-AUC metric directly to `@moonstat/metrics`.
pub fn roc_auc_metric(
  y_true : ArrayView[Int32],
  y_score : ArrayView[Double],
) -> Double raise @jax_spec.Refused {
  @stat_metrics.roc_auc_binary(y_true, y_score) catch {
    err => raise @jax_spec.InvalidArgument(err.message())
  }
}

///|
/// Delegate F1 metric directly to `@moonstat/metrics`.
pub fn f1_metric(
  y_true : ArrayView[Int32],
  y_pred : ArrayView[Int32],
) -> Double raise @jax_spec.Refused {
  @stat_metrics.f1_score(y_true, y_pred, average=Macro) catch {
    err => raise @jax_spec.InvalidArgument(err.message())
  }
}

///|
/// Delegate Expected Calibration Error directly to `@moonstat/metrics`.
pub fn ece_metric(
  y_true : ArrayView[Int32],
  probs : ArrayView[Double],
  n_bins~ : Int32 = 10,
) -> Double raise @jax_spec.Refused {
  @stat_metrics.ece(y_true, probs, n_bins~) catch {
    err => raise @jax_spec.InvalidArgument(err.message())
  }
}

///|
/// NEFTune noisy embedding regularization: adds uniform noise scaled by `alpha / sqrt(L * d)`
/// during training and acts as strict identity during evaluation.
pub fn neftune_embed(
  embed : @jax_spec.Tensor,
  alpha~ : Double = 5.0,
  training~ : Bool = true,
  seed~ : UInt64 = 42UL,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  if !training || alpha <= 0.0 {
    return embed
  }
  let ev = embed.to_doubles()
  let n = ev.length()
  if n == 0 {
    return embed
  }
  let mag = alpha / n.to_double().sqrt()
  let rng = @moonrand.seeded(Bytes::make(32, seed.to_byte())[:])
  let out = Array::makei(n, i => {
    let u = @moonrand.random(rng) * 2.0 - 1.0
    ev[i] + u * mag
  })
  @jax_spec.Tensor::from_array(out, shape=embed.shape())
}
