///|
/// Leaky Integrate-and-Fire spiking neuron with surrogate gradient and STDP update.
pub struct LifNeuron {
  beta : Double
  threshold : Double
}

///|
/// Create a leaky integrate-and-fire neuron with decay `beta` and `threshold`.
pub fn LifNeuron::new(
  beta~ : Double = 0.9,
  threshold~ : Double = 1.0,
) -> LifNeuron {
  { beta, threshold, }
}

///|
/// Advance the membrane potential by one step and return `(v_next, spike)`.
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
/// Apply a spike-timing-dependent plasticity update to a scalar weight.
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

///|
/// Trainable spiking layer combining a `Linear` synaptic projection with a `LifNeuron`
/// unrolled over `steps`, returning the mean firing rate tensor.
pub struct LifLayer {
  synapse : @nn.Linear
  neuron : LifNeuron
  steps : Int32
}

///|
/// Create a leaky integrate-and-fire spiking layer with the given decay and threshold.
pub fn LifLayer::new(
  in_features : Int32,
  out_features : Int32,
  steps~ : Int32 = 4,
  beta~ : Double = 0.9,
  threshold~ : Double = 1.0,
  seed~ : UInt64 = 42UL,
) -> LifLayer raise @jax_spec.Refused {
  if steps <= 0 {
    raise @jax_spec.InvalidArgument("LifLayer::new: steps must be > 0")
  }
  {
    synapse: @nn.Linear::new(in_features, out_features, seed~),
    neuron: LifNeuron::new(beta~, threshold~),
    steps,
  }
}

///|
pub impl @dl_mod.Module for LifLayer with fn forward(self, x) {
  let i_in = @dl_mod.Module::forward(self.synapse, x)
  let mut v = @jax_spec.Tensor::zeros(i_in.shape())
  let mut rate = @jax_spec.Tensor::zeros(i_in.shape())
  for _s = 0; _s < self.steps.to_int(); _s = _s + 1 {
    let (vn, spk) = self.neuron.step(v, i_in)
    v = vn
    rate = rate + spk
  }
  rate / @jax_spec.Tensor::scalar(self.steps.to_double())
}

///|
pub impl @dl_mod.Module for LifLayer with fn split(self, prefix~) {
  @dl_mod.Module::split(self.synapse, prefix~)
}

///|
pub impl @dl_mod.Module for LifLayer with fn merge(self, sd, prefix~) {
  {
    synapse: @dl_mod.Module::merge(self.synapse, sd, prefix~),
    neuron: self.neuron,
    steps: self.steps,
  }
}

///|
pub impl @dl_mod.Module for LifLayer with fn summary_name(self) {
  "LifLayer(\{self.synapse.in_features} -> \{self.synapse.out_features}, steps=\{self.steps})"
}
