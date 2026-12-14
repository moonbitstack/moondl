///|
/// Leaky Integrate-and-Fire spiking neuron with surrogate gradient and STDP update.
pub struct LifNeuron {
  beta : Double
  threshold : Double
}

///|
pub fn LifNeuron::new(
  beta~ : Double = 0.9,
  threshold~ : Double = 1.0,
) -> LifNeuron {
  { beta, threshold, }
}

///|
pub fn LifNeuron::step(
  self : LifNeuron,
  v_mem : @jax_spec.Tensor,
  i_in : @jax_spec.Tensor,
) -> (@jax_spec.Tensor, @jax_spec.Tensor) raise @jax_spec.Refused {
  let v_raw = v_mem * @jax_spec.Tensor::scalar(self.beta) + i_in
  let thr = @jax_spec.Tensor::scalar(self.threshold)
  // Smooth fast-sigmoid surrogate spike
  let diff = v_raw - thr
  let spike = (diff * @jax_spec.Tensor::scalar(10.0)).sigmoid()
  let v_next = v_raw - spike * thr
  (v_next, spike)
}

///|
pub fn stdp_update(
  weight : Double,
  pre_spike : Bool,
  post_spike : Bool,
  a_plus~ : Double = 0.01,
  a_minus~ : Double = 0.012,
) -> Double {
  if pre_spike && post_spike {
    weight + a_plus
  } else if pre_spike && !post_spike {
    weight - a_minus
  } else {
    weight
  }
}
