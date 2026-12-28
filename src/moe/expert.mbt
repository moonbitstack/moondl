///|
/// Input dispatch axis for `MoeContainer`.
pub(all) enum InputMode {
  Shared
  PositionalSplit(Array[Int32])
  SemiDynamic(static_channels~ : Int32)
}

///|
/// Load-balancing auxiliary loss rule for `TopK` routers.
pub(all) enum BalanceKind {
  Switch
  GShardGate
  UniformMse
  RouterZLoss
  Custom((@jax_spec.Tensor) -> @jax_spec.Tensor raise @jax_spec.Refused)
}

///|
/// Routing and load-balancing axis for `MoeContainer`.
pub(all) enum RouterSpec {
  Dense
  TopK(
    k~ : Int32,
    clamp_logit~ : Double,
    dynamic_threshold~ : Double,
    dense_training~ : Bool,
    sparse_inference~ : Bool,
    balance~ : BalanceKind,
  )
}

///|
/// Same-shape expert output fusion rule.
pub(all) enum FusionKind {
  WeightedSum
  Mean
  Max
  GatedResidual
}

///|
/// Feature combination axis (`Fuse` requires identical expert shapes; `Concat` allows heterogeneous sizes).
pub(all) enum CombineMode {
  Fuse(rule~ : FusionKind)
  Concat(axis~ : Int32, gate_scale~ : Bool)
}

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
fn clamp_logits(
  t : @jax_spec.Tensor,
  lim : Double,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let vals = t
    .to_doubles()
    .map(fn(v) { if v > lim { lim } else if v < -lim { -lim } else { v } })
  @jax_spec.Tensor::from_array(vals, shape=t.shape())
}

///|
fn compute_balance_loss(
  logits : @jax_spec.Tensor,
  probs : @jax_spec.Tensor,
  kind : BalanceKind,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let e = probs.shape()[probs.ndim() - 1].to_double()
  match kind {
    Switch => {
      let mean_p = probs.mean(axis=0)
      (mean_p * mean_p).sum() * @jax_spec.Tensor::scalar(e)
    }
    GShardGate => {
      let u = probs.mean(axis=0)
      (u * u).sum() * @jax_spec.Tensor::scalar(e)
    }
    UniformMse => {
      let target = @jax_spec.Tensor::scalar(1.0 / e)
      let diff = probs.mean(axis=0) - target
      (diff * diff).mean()
    }
    RouterZLoss => {
      let lse = @jax_spec.logsumexp(logits, axis=logits.ndim() - 1)
      (lse * lse).mean()
    }
    Custom(f) => f(probs)
  }
}

///|
fn route_weights(
  logits_raw : @jax_spec.Tensor,
  spec : RouterSpec,
  ctx : @dl_mod.TrainCtx,
  aux_weight : Double,
) -> Array[Double] raise @jax_spec.Refused {
  let n_exp = logits_raw.shape()[logits_raw.ndim() - 1]
  match spec {
    Dense => Array::make(n_exp, 1.0 / n_exp.to_double())
    TopK(
      k~,
      clamp_logit~,
      dynamic_threshold~,
      dense_training~,
      sparse_inference~,
      balance~,
    ) => {
      let clamped = clamp_logits(logits_raw, clamp_logit)
      let probs = @nn.softmax(clamped)
      let bal = compute_balance_loss(clamped, probs, balance)
      ctx.add_aux_loss(
        "moe_balance",
        bal * @jax_spec.Tensor::scalar(aux_weight),
      )
      let mean_p = probs.mean(axis=0).to_doubles()
      // Tracing guard: prevent baking a single batch's sparse selection into static/ONNX graphs
      if ctx.tracing ||
        (ctx.training && dense_training) ||
        (!ctx.training && !sparse_inference) {
        return mean_p
      }
      let eff_k = if k < 1 { 1 } else if k > n_exp { n_exp } else { k }
      let order = Array::makei(n_exp, fn(i) { i })
      order.sort_by(fn(a, b) {
        if mean_p[b] < mean_p[a] {
          -1
        } else if mean_p[b] > mean_p[a] {
          1
        } else {
          0
        }
      })
      let weights = Array::make(n_exp, 0.0)
      let mut sum_w = 0.0
      for r = 0; r < eff_k; r = r + 1 {
        let idx = order[r]
        weights[idx] = mean_p[idx]
        sum_w = sum_w + mean_p[idx]
      }
      if sum_w > 0.0 {
        for i = 0; i < n_exp; i = i + 1 {
          weights[i] = weights[i] / sum_w
        }
      }
      // Dynamic threshold pruning always preserves the top-1 expert
      if !ctx.training && dynamic_threshold > 0.0 {
        let top1 = order[0]
        let mut rsum = 0.0
        for i = 0; i < n_exp; i = i + 1 {
          if i != top1 && weights[i] < dynamic_threshold {
            weights[i] = 0.0
          }
          rsum = rsum + weights[i]
        }
        if rsum > 0.0 {
          for i = 0; i < n_exp; i = i + 1 {
            weights[i] = weights[i] / rsum
          }
        }
      }
      weights
    }
  }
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
