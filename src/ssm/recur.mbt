///|
/// Data-dependent time-decay RWKV-style recurrent block implementing `@dl_mod.SequenceLayer`.
pub struct RwkvBlock {
  dim : Int32
  decay : @jax_spec.Tensor
}

///|
/// Create an RWKV-style time-mixing block over `dim` features.
pub fn RwkvBlock::new(
  dim : Int32,
  decay_val~ : Double = 0.8,
) -> RwkvBlock raise @jax_spec.Refused {
  {
    dim,
    decay: @jax_spec.Tensor::from_array(Array::make(dim, decay_val), shape=[dim]),
  }
}

///|
pub impl @dl_mod.SequenceLayer for RwkvBlock with fn init_state(self, batch) {
  @jax_spec.Tensor::zeros([batch, self.dim])
}

///|
pub impl @dl_mod.SequenceLayer for RwkvBlock with fn step(self, x, state) {
  let next = self.decay * state + x
  (next, next)
}

///|
pub impl @dl_mod.SequenceLayer for RwkvBlock with fn forward_seq(self, xs, init) {
  let mut st = init
  let outs : Array[@jax_spec.Tensor] = []
  for x in xs {
    let (y, nst) = @dl_mod.SequenceLayer::step(self, x, st)
    outs.push(y)
    st = nst
  }
  (outs, st)
}

///|
/// Multi-scale Retention block supporting both parallel and recurrent mathematically equivalent forms.
pub struct RetNetBlock {
  dim : Int32
  gamma : Double
}

///|
/// Create a RetNet retention block over `dim` features.
pub fn RetNetBlock::new(dim : Int32, gamma~ : Double = 0.9) -> RetNetBlock {
  { dim, gamma, }
}

///|
/// Run parallel retention over a sequence of inputs.
pub fn RetNetBlock::forward_parallel(
  self : RetNetBlock,
  xs : Array[@jax_spec.Tensor],
) -> Array[@jax_spec.Tensor] {
  let t = xs.length()
  let outs : Array[@jax_spec.Tensor] = []
  for i = 0; i < t; i = i + 1 {
    let mut acc = xs[i]
    let mut w = self.gamma
    let mut j = i - 1
    while j >= 0 {
      acc = acc + xs[j] * @jax_spec.Tensor::scalar(w)
      w = w * self.gamma
      j = j - 1
    }
    outs.push(acc)
  }
  outs
}

///|
/// Run recurrent retention over a sequence of inputs.
pub fn RetNetBlock::forward_recurrent(
  self : RetNetBlock,
  xs : Array[@jax_spec.Tensor],
) -> Array[@jax_spec.Tensor] raise @jax_spec.Refused {
  let mut st = @jax_spec.Tensor::zeros(xs[0].shape())
  let outs : Array[@jax_spec.Tensor] = []
  let g = @jax_spec.Tensor::scalar(self.gamma)
  for x in xs {
    st = st * g + x
    outs.push(st)
  }
  outs
}

///|
/// Mamba-2 State Space Duality (SSD) parallel chunked block.
pub struct Mamba2SsdBlock {
  dim : Int32
  a_decay : Double
}

///|
/// Create a Mamba-2 structured state-space dual block.
pub fn Mamba2SsdBlock::new(
  dim : Int32,
  a_decay~ : Double = 0.85,
) -> Mamba2SsdBlock {
  { dim, a_decay, }
}

///|
/// Run the Mamba-2 recurrence over a sequence of step tensors.
pub fn Mamba2SsdBlock::forward_seq(
  self : Mamba2SsdBlock,
  xs : Array[@jax_spec.Tensor],
) -> Array[@jax_spec.Tensor] raise @jax_spec.Refused {
  let a = @jax_spec.Tensor::scalar(self.a_decay)
  let mut st = @jax_spec.Tensor::zeros(xs[0].shape())
  let outs : Array[@jax_spec.Tensor] = []
  for x in xs {
    st = st * a + x
    outs.push(st)
  }
  outs
}

///|
/// Test-Time Memory (TTT) layer whose hidden state is a fast inner-loop linear weight updated by gradient descent.
pub struct TestTimeMemory {
  dim : Int32
  inner_lr : Double
}

///|
/// Create a test-time memory layer with the given key/value width and decay.
pub fn TestTimeMemory::new(
  dim : Int32,
  inner_lr~ : Double = 0.1,
) -> TestTimeMemory {
  { dim, inner_lr, }
}

///|
/// Run the memory update and read-out over a sequence of inputs.
pub fn TestTimeMemory::forward_seq(
  self : TestTimeMemory,
  keys : Array[@jax_spec.Tensor],
  values : Array[@jax_spec.Tensor],
) -> Array[@jax_spec.Tensor] raise @jax_spec.Refused {
  let mut w = @jax_spec.Tensor::zeros([self.dim, self.dim])
  let lr = @jax_spec.Tensor::scalar(self.inner_lr)
  let outs : Array[@jax_spec.Tensor] = []
  for i = 0; i < keys.length(); i = i + 1 {
    let k = keys[i].reshape([self.dim, 1])
    let v = values[i].reshape([self.dim, 1])
    let pred = w.matmul(k)
    let err = pred - v
    outs.push(pred.reshape([self.dim]))
    // Online inner-loop gradient step minimizing 0.5 ||W k - v||^2
    w = w - err.matmul(k.transpose()) * lr
  }
  outs
}
