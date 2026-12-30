///|
/// Affine layer `x * weight + bias` with optional bias.
pub struct Linear {
  in_features : Int32
  out_features : Int32
  weight : @jax_spec.Tensor
  bias : @jax_spec.Tensor?
}

///|
/// Create a linear layer with Xavier-initialised weights and optional zero bias.
pub fn Linear::new(
  in_features : Int32,
  out_features : Int32,
  bias~ : Bool = true,
  seed~ : UInt64 = 42UL,
) -> Linear raise @jax_spec.Refused {
  let weight = xavier_uniform(in_features, out_features, seed~)
  let b : @jax_spec.Tensor? = if bias {
    Some(@jax_spec.Tensor::zeros([1, out_features]))
  } else {
    None
  }
  { in_features, out_features, weight, bias: b, }
}

///|
/// Build a linear layer from explicit weight and optional bias tensors.
pub fn Linear::from_weights(
  weight : @jax_spec.Tensor,
  bias? : @jax_spec.Tensor,
) -> Linear {
  let sh = weight.shape()
  { in_features: sh[0], out_features: sh[1], weight, bias, }
}

///|
pub impl @dl_mod.Module for Linear with fn forward(self, x) {
  let y = x.matmul(self.weight)
  match self.bias {
    Some(b) => y + b.reshape([1, self.out_features]).broadcast_to(y.shape())
    None => y
  }
}

///|
pub impl @dl_mod.Module for Linear with fn split(self, prefix~) {
  let sd = @dl_mod.StateDict::empty()
  let wp = if prefix.length() == 0 { "weight" } else { "\{prefix}.weight" }
  sd.insert(wp, @dl_mod.Param, self.weight)
  match self.bias {
    Some(b) => {
      let bp = if prefix.length() == 0 { "bias" } else { "\{prefix}.bias" }
      sd.insert(bp, @dl_mod.Param, b)
    }
    None => ()
  }
  sd
}

///|
pub impl @dl_mod.Module for Linear with fn merge(self, sd, prefix~) {
  let wp = if prefix.length() == 0 { "weight" } else { "\{prefix}.weight" }
  let w = sd.get(wp).unwrap_or(self.weight)
  let b = match self.bias {
    Some(old_b) => {
      let bp = if prefix.length() == 0 { "bias" } else { "\{prefix}.bias" }
      Some(sd.get(bp).unwrap_or(old_b))
    }
    None => None
  }
  {
    in_features: self.in_features,
    out_features: self.out_features,
    weight: w,
    bias: b,
  }
}

///|
pub impl @dl_mod.Module for Linear with fn summary_name(self) {
  "Linear(\{self.in_features} -> \{self.out_features})"
}
