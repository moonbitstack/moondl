///|
/// Convert a `@moondata/dataset.TrajectoryDataset` into `(obs, act, reward, next_obs)` tensor rows.
pub fn trajectory_rewards_tensor(
  ds : @dataset.TrajectoryDataset,
) -> Array[Double] {
  ds.transitions.map(fn(tr) { tr.reward })
}

///|
/// Mixup batch augmentation `lam * x1 + (1 - lam) * x2`.
pub fn mixup(
  x1 : @jax_spec.Tensor,
  x2 : @jax_spec.Tensor,
  lam~ : Double = 0.5,
) -> @jax_spec.Tensor {
  x1 * @jax_spec.Tensor::scalar(lam) + x2 * @jax_spec.Tensor::scalar(1.0 - lam)
}

///|
/// Time/frequency masking spectrogram augmentation (`SpecAugment`).
pub fn spec_augment(
  spec : @jax_spec.Tensor,
  mask_start~ : Int32,
  mask_len~ : Int32,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let sh = spec.shape()
  let d = spec.to_doubles().copy()
  let cols = sh[sh.length() - 1]
  let rows = d.length() / cols
  for r = 0; r < rows; r = r + 1 {
    for c = mask_start; c < mask_start + mask_len && c < cols; c = c + 1 {
      if c >= 0 {
        d[r * cols + c] = 0.0
      }
    }
  }
  @jax_spec.Tensor::from_array(d, shape=sh)
}
