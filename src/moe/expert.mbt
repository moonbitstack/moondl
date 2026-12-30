///|
/// Three-axis orthogonal heterogeneous Mixture-of-Experts and multi-branch container.
pub struct MoeContainer {
  experts : Array[@dl_mod.Layer]
  gate : @nn.Linear
  input_mode : InputMode
  router_spec : RouterSpec
  combine_mode : CombineMode
  aux_weight : Double
}

///|
/// Create a mixture-of-experts container with the chosen routing and combine modes.
pub fn MoeContainer::new(
  in_dim : Int32,
  experts : Array[@dl_mod.Layer],
  input_mode~ : InputMode = Shared,
  router_spec~ : RouterSpec = Dense,
  combine_mode~ : CombineMode = Fuse(rule=WeightedSum),
  aux_weight~ : Double = 0.01,
  seed~ : UInt64 = 42UL,
) -> MoeContainer raise @jax_spec.Refused {
  if experts.is_empty() {
    raise @jax_spec.InvalidArgument("MoeContainer requires at least one expert")
  }
  let gate_in = match input_mode {
    SemiDynamic(static_channels~) => in_dim - static_channels
    _ => in_dim
  }
  let gate = @nn.Linear::new(gate_in, experts.length(), bias=false, seed~)
  { experts, gate, input_mode, router_spec, combine_mode, aux_weight, }
}

///|
/// Context-aware forward pass supporting tracing guards, dynamic pruning, and aux-loss collection.
pub fn MoeContainer::forward_with_ctx(
  self : MoeContainer,
  x : @jax_spec.Tensor,
  ctx : @dl_mod.TrainCtx,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let n_exp = self.experts.length()
  let sh = x.shape()
  let last_ax = sh.length() - 1
  let c_in = sh[last_ax]
  let (gate_in, expert_inputs) : (@jax_spec.Tensor, Array[@jax_spec.Tensor]) = match
    self.input_mode {
    Shared => (x, Array::make(n_exp, x))
    PositionalSplit(sizes) => {
      if sizes.length() != n_exp {
        raise @jax_spec.ShapeMismatch(
          "PositionalSplit length must match expert count",
        )
      }
      let mut sum = 0
      for s in sizes {
        sum = sum + s
      }
      if sum != c_in {
        raise @jax_spec.ShapeMismatch(
          "PositionalSplit sum \{sum} != input dim \{c_in}",
        )
      }
      let slices : Array[@jax_spec.Tensor] = []
      let mut off = 0
      for s in sizes {
        slices.push(x.slice_axis(start=off, end=off + s, axis=last_ax))
        off = off + s
      }
      (x, slices)
    }
    SemiDynamic(static_channels~) => {
      if static_channels <= 0 || static_channels >= c_in {
        raise @jax_spec.ShapeMismatch("invalid SemiDynamic static_channels")
      }
      let dyn_part = x.slice_axis(start=static_channels, end=c_in, axis=last_ax)
      (dyn_part, Array::make(n_exp, dyn_part))
    }
  }
  let logits = @dl_mod.Module::forward(self.gate, gate_in)
  let ws = route_weights(logits, self.router_spec, ctx, self.aux_weight)
  let outs : Array[@jax_spec.Tensor] = []
  let active_ws : Array[Double] = []
  for i = 0; i < n_exp; i = i + 1 {
    if ws[i] > 0.0 || matches_dense(self.router_spec) || ctx.tracing {
      outs.push(@dl_mod.Module::forward(self.experts[i], expert_inputs[i]))
      active_ws.push(ws[i])
    }
  }
  let combined = match self.combine_mode {
    Fuse(rule~) =>
      match rule {
        WeightedSum | GatedResidual => {
          let mut acc = outs[0] * @jax_spec.Tensor::scalar(active_ws[0])
          for i = 1; i < outs.length(); i = i + 1 {
            acc = acc + outs[i] * @jax_spec.Tensor::scalar(active_ws[i])
          }
          match rule {
            GatedResidual => x + acc
            _ => acc
          }
        }
        Mean => {
          let mut acc = outs[0]
          for i = 1; i < outs.length(); i = i + 1 {
            acc = acc + outs[i]
          }
          acc * @jax_spec.Tensor::scalar(1.0 / outs.length().to_double())
        }
        Max => {
          let d0 = outs[0].to_doubles().copy()
          for i = 1; i < outs.length(); i = i + 1 {
            let di = outs[i].to_doubles()
            for j = 0; j < d0.length(); j = j + 1 {
              if di[j] > d0[j] {
                d0[j] = di[j]
              }
            }
          }
          @jax_spec.Tensor::from_array(d0, shape=outs[0].shape())
        }
      }
    Concat(axis~, gate_scale~) => {
      let scaled : Array[@jax_spec.Tensor] = []
      for i = 0; i < outs.length(); i = i + 1 {
        scaled.push(
          if gate_scale {
            outs[i] * @jax_spec.Tensor::scalar(active_ws[i])
          } else {
            outs[i]
          },
        )
      }
      @jax_spec.concat(scaled, axis~)
    }
  }
  let _ = @math.exp(0.0)
  combined
}

///|
fn matches_dense(spec : RouterSpec) -> Bool {
  match spec {
    Dense => true
    _ => false
  }
}

///|
pub impl @dl_mod.Module for MoeContainer with fn forward(self, x) {
  self.forward_with_ctx(x, @dl_mod.TrainCtx::new(training=false, tracing=false))
}

///|
pub impl @dl_mod.Module for MoeContainer with fn split(self, prefix~) {
  let sd = @dl_mod.StateDict::empty()
  for k, s in @dl_mod.Module::split(self.gate, prefix="\{prefix}.gate").entries {
    sd.entries[k] = s
  }
  for i = 0; i < self.experts.length(); i = i + 1 {
    for
      k, s in @dl_mod.Module::split(self.experts[i], prefix="\{prefix}.e\{i}").entries {
      sd.entries[k] = s
    }
  }
  sd
}

///|
pub impl @dl_mod.Module for MoeContainer with fn merge(self, sd, prefix~) {
  let gate = @dl_mod.Module::merge(self.gate, sd, prefix="\{prefix}.gate")
  let experts : Array[@dl_mod.Layer] = []
  for i = 0; i < self.experts.length(); i = i + 1 {
    experts.push(
      @dl_mod.Module::merge(self.experts[i], sd, prefix="\{prefix}.e\{i}"),
    )
  }
  {
    experts,
    gate,
    input_mode: self.input_mode,
    router_spec: self.router_spec,
    combine_mode: self.combine_mode,
    aux_weight: self.aux_weight,
  }
}

///|
pub impl @dl_mod.Module for MoeContainer with fn summary_name(_self) {
  "MoeContainer"
}

///|
/// Sparse mixture-of-experts block with a gate and parallel expert projections.
pub struct SparseMoE {
  gate : @nn.Linear
  experts : Array[@nn.Linear]
}

///|
/// Create a sparse MoE block with `num_experts` experts.
pub fn SparseMoE::new(
  dim : Int32,
  num_experts~ : Int32 = 4,
  seed~ : UInt64 = 42UL,
) -> SparseMoE raise @jax_spec.Refused {
  let experts : Array[@nn.Linear] = []
  for i = 0; i < num_experts.to_int(); i = i + 1 {
    experts.push(@nn.Linear::new(dim, dim, seed=seed + i.to_uint64() + 1UL))
  }
  { gate: @nn.Linear::new(dim, num_experts, bias=false, seed~), experts, }
}

///|
pub impl @dl_mod.Module for SparseMoE with fn forward(self, x) {
  let weights = @nn.softmax(@dl_mod.Module::forward(self.gate, x))
  let wv = weights.to_doubles()
  let n_exp = self.experts.length()
  let mut acc = @jax_spec.Tensor::zeros(x.shape())
  for e = 0; e < n_exp; e = e + 1 {
    let gw = @jax_spec.Tensor::scalar(wv[e])
    acc = acc + @dl_mod.Module::forward(self.experts[e], x) * gw
  }
  acc
}

///|
pub impl @dl_mod.Module for SparseMoE with fn split(self, prefix~) {
  let sd = @dl_mod.StateDict::empty()
  let p = if prefix.length() == 0 { "" } else { "\{prefix}." }
  for k, s in @dl_mod.Module::split(self.gate, prefix="\{p}gate").entries {
    sd.entries[k] = s
  }
  for i = 0; i < self.experts.length(); i = i + 1 {
    for
      k, s in @dl_mod.Module::split(self.experts[i], prefix="\{p}exp.\{i}").entries {
      sd.entries[k] = s
    }
  }
  sd
}

///|
pub impl @dl_mod.Module for SparseMoE with fn merge(self, sd, prefix~) {
  let p = if prefix.length() == 0 { "" } else { "\{prefix}." }
  let next : Array[@nn.Linear] = []
  for i = 0; i < self.experts.length(); i = i + 1 {
    next.push(@dl_mod.Module::merge(self.experts[i], sd, prefix="\{p}exp.\{i}"))
  }
  {
    gate: @dl_mod.Module::merge(self.gate, sd, prefix="\{p}gate"),
    experts: next,
  }
}

///|
pub impl @dl_mod.Module for SparseMoE with fn summary_name(self) {
  "SparseMoE(experts=\{self.experts.length()})"
}
