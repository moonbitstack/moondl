// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Open continuous-to-discrete state-space discretization contract (`Zoh`, `Bilinear`, `Trapezoidal`).
pub(open) trait Discretize {
  fn discretize(Self, Double, Double, Double) -> (Double, Double)
}

///|
/// Built-in state-space discretization schemes.
pub(all) enum Discretizer {
  Zoh
  Bilinear
  Trapezoidal
}

///|
/// Discretizes scalar continuous pair `(a, b)` with step `dt` under scheme `self`.
pub impl Discretize for Discretizer with fn discretize(self, a, b, dt) {
  match self {
    Zoh => {
      let ad = @math.exp(a * dt)
      let bd = if a.abs() < 1.0e-12 { b * dt } else { (ad - 1.0) / a * b }
      (ad, bd)
    }
    Bilinear => {
      let half = 0.5 * a * dt
      let ad = (1.0 + half) / (1.0 - half)
      let bd = b * dt / (1.0 - half)
      (ad, bd)
    }
    Trapezoidal => {
      let ad = @math.exp(a * dt)
      let bd = 0.5 * dt * (1.0 + ad) * b
      (ad, bd)
    }
  }
}

///|
/// Diagonal structured state-space layer (`S4D`) implementing `@dl_mod.SequenceLayer`.
/// Supports exact equivalence between sequential state recurrence and causal convolution mode.
pub struct S4d {
  dim : Int32
  a_bar : @jax_spec.Tensor
  b_bar : @jax_spec.Tensor
  c : @jax_spec.Tensor
  d : @jax_spec.Tensor
}

///|
/// Creates an `S4d` layer with diagonal HiPPO-inspired stable poles `Re(a) < 0`.
pub fn S4d::new(
  dim : Int32,
  dt~ : Double = 0.1,
  scheme~ : Discretizer = Bilinear,
) -> S4d raise @jax_spec.Refused {
  let a_vals : Array[Double] = []
  let b_vals : Array[Double] = []
  for i = 0; i < dim; i = i + 1 {
    let a = -(0.5 + i.to_double() * 0.25)
    let (ad, bd) = Discretize::discretize(scheme, a, 1.0, dt)
    a_vals.push(ad)
    b_vals.push(bd)
  }
  {
    dim,
    a_bar: @jax_spec.Tensor::from_array(a_vals, shape=[dim]),
    b_bar: @jax_spec.Tensor::from_array(b_vals, shape=[dim]),
    c: @jax_spec.Tensor::ones([dim]),
    d: @jax_spec.Tensor::zeros([dim]),
  }
}

///|
pub impl @dl_mod.SequenceLayer for S4d with fn init_state(self, batch) {
  @jax_spec.Tensor::zeros([batch, self.dim])
}

///|
pub impl @dl_mod.SequenceLayer for S4d with fn step(self, x, state) {
  let next = self.a_bar * state + self.b_bar * x
  let y = self.c * next + self.d * x
  (y, next)
}

///|
pub impl @dl_mod.SequenceLayer for S4d with fn forward_seq(self, xs, init) {
  let mut st = init
  let outs : Array[@jax_spec.Tensor] = []
  for x in xs {
    let (y, nst) = @dl_mod.SequenceLayer::step(self, x, st)
    outs.push(y)
    st = nst
  }
  (outs, st)
}
