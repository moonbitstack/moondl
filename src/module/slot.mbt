///|
/// Mutable runtime execution context carrying training/tracing flags and accumulated auxiliary losses.
pub struct TrainCtx {
  mut training : Bool
  mut tracing : Bool
  aux_losses : Array[(String, @jax_spec.Tensor)]
  sown : Map[String, Array[@jax_spec.Tensor]]
}

///|
/// Create a training context carrying training/tracing flags and auxiliary losses.
pub fn TrainCtx::new(
  training~ : Bool = true,
  tracing~ : Bool = false,
) -> TrainCtx {
  { training, tracing, aux_losses: [], sown: Map([]), }
}

///|
/// Harvest an intermediate activation or metric tensor under `name` (Flax Linen `sow`).
pub fn TrainCtx::sow(
  self : TrainCtx,
  name : String,
  value : @jax_spec.Tensor,
) -> Unit {
  match self.sown.get(name) {
    Some(arr) => arr.push(value)
    None => self.sown[name] = [value]
  }
}

///|
/// Retrieve all tensors previously sown under `name`.
pub fn TrainCtx::get_sown(
  self : TrainCtx,
  name : String,
) -> Array[@jax_spec.Tensor] {
  self.sown.get(name).unwrap_or([])
}

///|
/// Clear all sown intermediate collections.
pub fn TrainCtx::clear_sown(self : TrainCtx) -> Unit {
  self.sown.clear()
}

///|
/// Set whether layers should run in training mode.
pub fn TrainCtx::set_training(self : TrainCtx, value : Bool) -> Unit {
  self.training = value
}

///|
/// Set whether symbolic tracing is active in this context.
pub fn TrainCtx::set_tracing(self : TrainCtx, value : Bool) -> Unit {
  self.tracing = value
}

///|
/// Accumulate an auxiliary loss term for the current step.
pub fn TrainCtx::add_aux_loss(
  self : TrainCtx,
  name : String,
  loss : @jax_spec.Tensor,
) -> Unit {
  self.aux_losses.push((name, loss))
}

///|
/// Reset the accumulated auxiliary losses.
pub fn TrainCtx::clear_aux_losses(self : TrainCtx) -> Unit {
  self.aux_losses.clear()
}

///|
/// Return the scalar sum of accumulated auxiliary losses.
pub fn TrainCtx::total_aux_loss(self : TrainCtx) -> @jax_spec.Tensor {
  if self.aux_losses.is_empty() {
    return @jax_spec.Tensor::scalar(0.0)
  }
  let mut acc = self.aux_losses[0].1
  for i = 1; i < self.aux_losses.length(); i = i + 1 {
    acc = acc + self.aux_losses[i].1
  }
  acc
}
