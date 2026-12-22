// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Constant learning-rate schedule.
pub fn const_lr(base_lr : Double, _step : Int32) -> Double {
  base_lr
}

///|
/// Linear decay schedule from `base_lr` down to `end_lr` over `total_steps`.
pub fn linear_decay_lr(
  base_lr : Double,
  step : Int32,
  total_steps : Int32,
  end_lr~ : Double = 0.0,
) -> Double {
  if total_steps <= 0 || step >= total_steps {
    return end_lr
  }
  if step <= 0 {
    return base_lr
  }
  let frac = step.to_double() / total_steps.to_double()
  base_lr + (end_lr - base_lr) * frac
}

///|
/// Polynomial decay schedule `end_lr + (base_lr - end_lr) * (1 - t)^power`.
pub fn poly_decay_lr(
  base_lr : Double,
  step : Int32,
  total_steps : Int32,
  power~ : Double = 1.0,
  end_lr~ : Double = 0.0,
) -> Double {
  if total_steps <= 0 || step >= total_steps {
    return end_lr
  }
  if step <= 0 {
    return base_lr
  }
  let rem = 1.0 - step.to_double() / total_steps.to_double()
  end_lr + (base_lr - end_lr) * @math.pow(rem, power)
}

///|
/// OneCycle triangular-cosine learning-rate schedule peaking at `pct_start * total_steps`.
pub fn one_cycle_lr(
  max_lr : Double,
  step : Int32,
  total_steps : Int32,
  pct_start~ : Double = 0.3,
  div_factor~ : Double = 25.0,
) -> Double {
  if total_steps <= 0 {
    return max_lr
  }
  let min_lr = max_lr / div_factor
  let t = step.to_double() / total_steps.to_double()
  if t <= pct_start {
    let p = t / pct_start
    min_lr + (max_lr - min_lr) * p
  } else {
    let p = (t - pct_start) / (1.0 - pct_start)
    0.5 * (max_lr - min_lr) * (1.0 + @math.cos(@math.PI * p)) + min_lr
  }
}

///|
/// Cosine annealing with periodic warm restarts (`SGDR`).
pub fn cosine_restarts_lr(
  max_lr : Double,
  step : Int32,
  period : Int32,
  min_lr~ : Double = 0.0,
) -> Double {
  if period <= 0 {
    return max_lr
  }
  let pos = (step % period).to_double() / period.to_double()
  min_lr + 0.5 * (max_lr - min_lr) * (1.0 + @math.cos(@math.PI * pos))
}
