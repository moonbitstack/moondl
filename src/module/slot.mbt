///|
/// Role of a state slot: trainable `Param`, mutable `State` or random-number `Rng`.
#derive(Eq, @debug.Debug)
pub(all) enum Role {
  Param
  State
  Rng
  AuxLoss
}

///|
/// A named tensor entry with its role and path in a module state dictionary.
pub(all) struct Slot {
  path : String
  role : Role
  value : @jax_spec.Tensor
}

///|
/// Create a state slot at `path` with a role and tensor value.
pub fn Slot::new(path : String, role : Role, value : @jax_spec.Tensor) -> Slot {
  { path, role, value, }
}

///|
/// Ordered map from stable parameter paths to `Slot` values.
pub struct StateDict {
  entries : Map[String, Slot]
}

///|
/// Create an empty state dictionary.
pub fn StateDict::empty() -> StateDict {
  { entries: Map([]), }
}

///|
/// Insert or replace a slot at `path` with `role` and `value`.
pub fn StateDict::insert(
  self : StateDict,
  path : String,
  role : Role,
  value : @jax_spec.Tensor,
) -> Unit {
  self.entries[path] = { path, role, value, }
}

///|
/// Look up the tensor stored at `path`, if present.
#alias("_[_]")
pub fn StateDict::get(self : StateDict, path : String) -> @jax_spec.Tensor? {
  match self.entries.get(path) {
    Some(s) => Some(s.value)
    None => None
  }
}

///|
/// Return all `Param` entries sorted by path.
pub fn StateDict::params(self : StateDict) -> Array[(String, @jax_spec.Tensor)] {
  let out : Array[(String, @jax_spec.Tensor)] = []
  for k, s in self.entries {
    if s.role == Param {
      out.push((k, s.value))
    }
  }
  out.sort_by((a, b) => a.0.compare(b.0))
  out
}

///|
/// Return the total number of elements across all `Param` tensors.
pub fn StateDict::param_count(self : StateDict) -> Int32 {
  let mut tot : Int32 = 0
  for _, s in self.entries {
    if s.role == Param {
      tot = tot + s.value.size()
    }
  }
  tot
}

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
