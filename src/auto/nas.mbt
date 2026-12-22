///|
/// Result of AutoDL learning-rate optimization via `moonopt/bo::solve_pso`.
pub(all) struct HpoResult {
  best_lr : Double
  best_loss : Double
  iterations : Int32
}

///|
/// Tunes learning rate in `[lr_min, lr_max]` (log10 space) using
/// `moonopt/bo::solve_pso`.
pub fn tune_lr_pso(
  eval_lr : (Double) -> Double,
  lr_min~ : Double = 1.0e-4,
  lr_max~ : Double = 1.0,
  n_particles~ : Int32 = 8,
  max_iter~ : Int32 = 12,
  seed~ : UInt64 = 42UL,
) -> HpoResult raise @jax_spec.Refused {
  if lr_min <= 0.0 || lr_min >= lr_max {
    raise @jax_spec.InvalidArgument("tune_lr_pso: require 0 < lr_min < lr_max")
  }
  let log_min = @math.log10(lr_min)
  let log_max = @math.log10(lr_max)
  let obj = fn(params : Array[Double]) -> Double {
    let lr = @math.pow(10.0, params[0])
    eval_lr(lr)
  }
  let res = @swarm.solve_pso(
    obj,
    [log_min],
    [log_max],
    n_particles~,
    max_iter~,
    seed~,
  )
  let raw = @math.pow(10.0, res.x[0])
  let best_lr = if raw < lr_min {
    lr_min
  } else if raw > lr_max {
    lr_max
  } else {
    raw
  }
  { best_lr, best_loss: res.objective, iterations: res.iterations, }
}
