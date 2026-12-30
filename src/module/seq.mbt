///|
/// Keyed polymorphic inference cache unifying KV attention caches, SSM states, LNN states, and SNN potentials.
pub struct InferenceCache {
  kv : Map[String, (@jax_spec.Tensor, @jax_spec.Tensor)]
  states : Map[String, @jax_spec.Tensor]
}

///|
/// Create an empty autoregressive inference cache.
pub fn InferenceCache::new() -> InferenceCache {
  { kv: Map([]), states: Map([]), }
}

///|
/// Read the cached recurrent state at a layer index.
pub fn InferenceCache::get_state(
  self : InferenceCache,
  key : String,
) -> @jax_spec.Tensor? {
  self.states.get(key)
}

///|
/// Store a recurrent state for a layer index.
pub fn InferenceCache::set_state(
  self : InferenceCache,
  key : String,
  value : @jax_spec.Tensor,
) -> Unit {
  self.states[key] = value
}

///|
/// Read the cached key/value tensors for a layer index.
pub fn InferenceCache::get_kv(
  self : InferenceCache,
  key : String,
) -> (@jax_spec.Tensor, @jax_spec.Tensor)? {
  self.kv.get(key)
}

///|
/// Append new key/value tensors to a layer cache.
pub fn InferenceCache::append_kv(
  self : InferenceCache,
  key : String,
  k : @jax_spec.Tensor,
  v : @jax_spec.Tensor,
) -> (@jax_spec.Tensor, @jax_spec.Tensor) raise @jax_spec.Refused {
  match self.kv.get(key) {
    None => {
      self.kv[key] = (k, v)
      (k, v)
    }
    Some((prev_k, prev_v)) => {
      let nk = @jax_spec.concat([prev_k, k], axis=0)
      let nv = @jax_spec.concat([prev_v, v], axis=0)
      self.kv[key] = (nk, nv)
      (nk, nv)
    }
  }
}

///|
/// Clear all cached states and key/value tensors.
pub fn InferenceCache::clear(self : InferenceCache) -> Unit {
  self.kv.clear()
  self.states.clear()
}

///|
/// Cross-cutting causal stateful sequence contract unifying attention, RNN, SSM, LNN, and SNN layers.
pub(open) trait SequenceLayer {
  fn init_state(Self, batch : Int32) -> @jax_spec.Tensor raise @jax_spec.Refused
  fn step(Self, x : @jax_spec.Tensor, state : @jax_spec.Tensor) -> (
    @jax_spec.Tensor,
    @jax_spec.Tensor,
  ) raise @jax_spec.Refused
  fn forward_seq(Self, xs : Array[@jax_spec.Tensor], init : @jax_spec.Tensor) -> (
    Array[@jax_spec.Tensor],
    @jax_spec.Tensor,
  ) raise @jax_spec.Refused
}
