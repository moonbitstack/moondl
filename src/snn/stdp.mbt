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
/// Reward-modulated STDP (R-STDP) eligibility trace synaptic update.
pub fn r_stdp_update(
  weight : Double,
  pre_spike : Bool,
  post_spike : Bool,
  reward : Double,
  a_plus~ : Double = 0.01,
  a_minus~ : Double = 0.01,
) -> Double {
  let elig = (if post_spike && pre_spike { a_plus } else { 0.0 }) -
    (if !post_spike && pre_spike { a_minus } else { 0.0 })
  weight + reward * elig
}

///|
/// Online STDP plasticity stepper maintaining pre- and post-synaptic exponential traces.
pub struct StdpTrace {
  n_pre : Int32
  n_post : Int32
  decay_pre : Double
  decay_post : Double
  a_plus : Double
  a_minus : Double
  w_min : Double
  w_max : Double
  pre_trace : Array[Double]
  post_trace : Array[Double]
}

///|
/// Create a dual-trace STDP updater for a `[n_pre, n_post]` synaptic weight matrix.
pub fn StdpTrace::new(
  n_pre : Int32,
  n_post : Int32,
  decay_pre~ : Double = 0.9,
  decay_post~ : Double = 0.9,
  a_plus~ : Double = 0.01,
  a_minus~ : Double = 0.012,
  w_min~ : Double = 0.0,
  w_max~ : Double = 1.0,
) -> StdpTrace {
  {
    n_pre,
    n_post,
    decay_pre,
    decay_post,
    a_plus,
    a_minus,
    w_min,
    w_max,
    pre_trace: Array::make(n_pre, 0.0),
    post_trace: Array::make(n_post, 0.0),
  }
}

///|
/// Zero both pre- and post-synaptic eligibility traces.
pub fn StdpTrace::reset(self : StdpTrace) -> Unit {
  for i = 0; i < self.n_pre; i = i + 1 {
    self.pre_trace[i] = 0.0
  }
  for j = 0; j < self.n_post; j = j + 1 {
    self.post_trace[j] = 0.0
  }
}

///|
/// Advance traces by one step and update `weights` (`[n_pre, n_post]` row-major).
/// Pre-before-post spikes drive LTP (`+a_plus * pre_trace`), post-before-pre drive LTD (`-a_minus * post_trace`).
pub fn StdpTrace::step(
  self : StdpTrace,
  weights : Array[Double],
  pre_spikes : ArrayView[Double],
  post_spikes : ArrayView[Double],
) -> Unit {
  for i = 0; i < self.n_pre; i = i + 1 {
    self.pre_trace[i] = self.pre_trace[i] * self.decay_pre + pre_spikes[i]
  }
  for j = 0; j < self.n_post; j = j + 1 {
    self.post_trace[j] = self.post_trace[j] * self.decay_post + post_spikes[j]
  }
  for i = 0; i < self.n_pre; i = i + 1 {
    for j = 0; j < self.n_post; j = j + 1 {
      let idx = i * self.n_post + j
      let dw = self.a_plus * self.pre_trace[i] * post_spikes[j] -
        self.a_minus * self.post_trace[j] * pre_spikes[i]
      let w = weights[idx] + dw
      weights[idx] = if w < self.w_min {
        self.w_min
      } else if w > self.w_max {
        self.w_max
      } else {
        w
      }
    }
  }
}

///|
/// Dopamine reward-modulated STDP (`R-STDP`) stepper maintaining a decaying synaptic eligibility buffer.
pub struct RStdpTrace {
  stdp : StdpTrace
  decay_elig : Double
  elig : Array[Double]
}

///|
/// Create an `RStdpTrace` updater over `[n_pre, n_post]` synapses.
pub fn RStdpTrace::new(
  n_pre : Int32,
  n_post : Int32,
  decay_pre~ : Double = 0.9,
  decay_post~ : Double = 0.9,
  decay_elig~ : Double = 0.95,
  a_plus~ : Double = 0.01,
  a_minus~ : Double = 0.012,
  w_min~ : Double = 0.0,
  w_max~ : Double = 1.0,
) -> RStdpTrace {
  {
    stdp: StdpTrace::new(
      n_pre,
      n_post,
      decay_pre~,
      decay_post~,
      a_plus~,
      a_minus~,
      w_min~,
      w_max~,
    ),
    decay_elig,
    elig: Array::make(n_pre * n_post, 0.0),
  }
}

///|
/// Advance STDP traces, accumulate eligibility, and apply `reward`-modulated weight updates.
pub fn RStdpTrace::step(
  self : RStdpTrace,
  weights : Array[Double],
  pre_spikes : ArrayView[Double],
  post_spikes : ArrayView[Double],
  reward : Double,
) -> Unit {
  let s = self.stdp
  for i = 0; i < s.n_pre; i = i + 1 {
    s.pre_trace[i] = s.pre_trace[i] * s.decay_pre + pre_spikes[i]
  }
  for j = 0; j < s.n_post; j = j + 1 {
    s.post_trace[j] = s.post_trace[j] * s.decay_post + post_spikes[j]
  }
  for i = 0; i < s.n_pre; i = i + 1 {
    for j = 0; j < s.n_post; j = j + 1 {
      let idx = i * s.n_post + j
      let delta = s.a_plus * s.pre_trace[i] * post_spikes[j] -
        s.a_minus * s.post_trace[j] * pre_spikes[i]
      self.elig[idx] = self.elig[idx] * self.decay_elig + delta
      let w = weights[idx] + reward * self.elig[idx]
      weights[idx] = if w < s.w_min {
        s.w_min
      } else if w > s.w_max {
        s.w_max
      } else {
        w
      }
    }
  }
}
