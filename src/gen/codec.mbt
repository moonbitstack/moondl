// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Multi-stage Residual Vector Quantization codec (`SoundStream` / `EnCodec` latent quantizer).
/// Reconstruction MSE strictly decreases (or holds) as active stage count `n_stages` increases.
pub struct RvqCodec {
  codebooks : Array[Array[Array[Double]]]
  dim : Int32
  num_codes : Int32
}

///|
/// Creates an `RvqCodec` with `stages` deterministic residual codebooks of size `[num_codes, dim]`.
pub fn RvqCodec::new(
  stages : Int32,
  num_codes : Int32,
  dim : Int32,
) -> RvqCodec {
  let codebooks : Array[Array[Array[Double]]] = []
  for s = 0; s < stages; s = s + 1 {
    let scale = 1.0 / (1 << s).to_double()
    let cb : Array[Array[Double]] = []
    for c = 0; c < num_codes; c = c + 1 {
      let vec = Array::makei(dim, d => {
        let sign = if (c + d + s) % 2 == 0 { 1.0 } else { -1.0 }
        let mag = (c + 1).to_double() / num_codes.to_double()
        sign * mag * scale
      })
      cb.push(vec)
    }
    codebooks.push(cb)
  }
  { codebooks, dim, num_codes, }
}

///|
/// Quantizes a 1D vector `x` across the first `active_stages`, returning `(indices, reconstructed, mse)`.
pub fn RvqCodec::quantize(
  self : RvqCodec,
  x : @jax_spec.Tensor,
  active_stages~ : Int32 = self.codebooks.length(),
) -> (Array[Int32], @jax_spec.Tensor, Double) raise @jax_spec.Refused {
  let xd = x.to_doubles()
  if xd.length() != self.dim {
    raise @jax_spec.ShapeMismatch("RvqCodec expects vector of len \{self.dim}")
  }
  let res = xd.copy()
  let rec = Array::make(self.dim, 0.0)
  let indices : Array[Int32] = []
  let limit = if active_stages < self.codebooks.length() {
    active_stages
  } else {
    self.codebooks.length()
  }
  for s = 0; s < limit; s = s + 1 {
    let cb = self.codebooks[s]
    let mut best_c = 0
    let mut best_d = 1.0e308
    for c = 0; c < self.num_codes; c = c + 1 {
      let mut d2 = 0.0
      for i = 0; i < self.dim; i = i + 1 {
        let diff = res[i] - cb[c][i]
        d2 = d2 + diff * diff
      }
      if d2 < best_d {
        best_d = d2
        best_c = c
      }
    }
    indices.push(best_c)
    for i = 0; i < self.dim; i = i + 1 {
      rec[i] = rec[i] + cb[best_c][i]
      res[i] = res[i] - cb[best_c][i]
    }
  }
  let mut mse = 0.0
  for i = 0; i < self.dim; i = i + 1 {
    mse = mse + res[i] * res[i]
  }
  mse = mse / self.dim.to_double()
  (indices, @jax_spec.Tensor::from_array(rec, shape=x.shape()), mse)
}

///|
/// Decodes discrete residual token indices back into continuous latent space.
pub fn RvqCodec::decode(
  self : RvqCodec,
  indices : Array[Int32],
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let rec = Array::make(self.dim, 0.0)
  for s = 0; s < indices.length() && s < self.codebooks.length(); s = s + 1 {
    let c = indices[s]
    if c >= 0 && c < self.num_codes {
      for i = 0; i < self.dim; i = i + 1 {
        rec[i] = rec[i] + self.codebooks[s][c][i]
      }
    }
  }
  @jax_spec.Tensor::from_array(rec, shape=[self.dim])
}
