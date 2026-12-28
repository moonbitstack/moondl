///|
/// Parallel axes of a hybrid mesh: data, ZeRO, tensor, sequence, pipeline and expert parallelism.
#derive(Eq, @debug.Debug)
pub(all) enum ShardAxis {
  DataParallel
  ZeroShard
  TensorParallel
  SequenceParallel
  PipelineParallel
  ExpertParallel
}

///|
/// Sizes of the data, tensor, pipeline and expert parallel axes.
#derive(Eq, @debug.Debug)
pub(all) struct MeshSpec {
  dp : Int32
  tp : Int32
  pp : Int32
  ep : Int32
}

///|
/// Create a parallel mesh specification; every axis defaults to one.
pub fn MeshSpec::new(
  dp~ : Int32 = 1,
  tp~ : Int32 = 1,
  pp~ : Int32 = 1,
  ep~ : Int32 = 1,
) -> MeshSpec {
  { dp, tp, pp, ep, }
}

///|
/// Total number of ranks in the mesh (`dp * tp * pp * ep`).
pub fn MeshSpec::world_size(self : MeshSpec) -> Int32 {
  self.dp * self.tp * self.pp * self.ep
}

///|
/// Return the element-wise mean of per-rank gradient tensors.
pub fn all_reduce_mean(
  grads : Array[@jax_spec.Tensor],
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  if grads.length() == 0 {
    raise @jax_spec.InvalidArgument("all_reduce_mean requires >= 1 rank")
  }
  let mut acc = grads[0]
  for i = 1; i < grads.length(); i = i + 1 {
    acc = acc + grads[i]
  }
  acc / @jax_spec.Tensor::scalar(grads.length().to_double())
}

///|
/// Round-robin a flat parameter vector into `num_ranks` shards.
pub fn zero_shard_params(
  flat : Array[Double],
  num_ranks : Int32,
) -> Array[Array[Double]] {
  let r = num_ranks.to_int()
  let out : Array[Array[Double]] = Array::makei(r, _ => [])
  for i = 0; i < flat.length(); i = i + 1 {
    out[i % r].push(flat[i])
  }
  out
}

///|
/// Return `(stage, microbatch, phase)` events for a 1F1B pipeline schedule; phase is `F` or `B`.
pub fn pp_1f1b_schedule(
  num_stages : Int32,
  num_microbatches : Int32,
) -> Array[(Int32, Int32, String)] {
  let events : Array[(Int32, Int32, String)] = []
  for mb = 0; mb < num_microbatches.to_int(); mb = mb + 1 {
    for st = 0; st < num_stages.to_int(); st = st + 1 {
      events.push((st, mb, "F"))
    }
    for st = num_stages.to_int() - 1; st >= 0; st = st - 1 {
      events.push((st, mb, "B"))
    }
  }
  events
}

///|
/// Exact inverse of `zero_shard_params` reconstructing the flattened parameter vector.
pub fn zero_unshard_params(shards : Array[Array[Double]]) -> Array[Double] {
  let r = shards.length()
  if r == 0 {
    return []
  }
  let mut total = 0
  for s in shards {
    total = total + s.length()
  }
  let out = Array::make(total, 0.0)
  for rank = 0; rank < r; rank = rank + 1 {
    let sh = shards[rank]
    for j = 0; j < sh.length(); j = j + 1 {
      let idx = j * r + rank
      if idx < total {
        out[idx] = sh[j]
      }
    }
  }
  out
}

///|
/// True per-stage 1F1B pipeline schedule (warmup F, steady-state alternating F/B, cooldown B).
pub fn pp_1f1b_stage_schedule(
  stage : Int32,
  num_stages : Int32,
  num_microbatches : Int32,
) -> Array[(Int32, String)] raise @jax_spec.Refused {
  if num_stages <= 0 || stage < 0 || stage >= num_stages {
    raise @jax_spec.InvalidArgument("pp_1f1b_stage_schedule: invalid stage")
  }
  if num_microbatches < num_stages {
    raise @jax_spec.InvalidArgument(
      "pp_1f1b_stage_schedule: require num_microbatches >= num_stages",
    )
  }
  let warmup = (num_stages - stage - 1).to_int()
  let steady = (num_microbatches - warmup).to_int()
  let events : Array[(Int32, String)] = []
  let mut next_f = 0
  let mut next_b = 0
  for _w = 0; _w < warmup; _w = _w + 1 {
    events.push((next_f, "F"))
    next_f = next_f + 1
  }
  for _s = 0; _s < steady; _s = _s + 1 {
    events.push((next_f, "F"))
    next_f = next_f + 1
    events.push((next_b, "B"))
    next_b = next_b + 1
  }
  while next_b < num_microbatches.to_int() {
    events.push((next_b, "B"))
    next_b = next_b + 1
  }
  events
}

///|
/// Data-parallel StateDict averaging across worker ranks.
pub fn dp_average_state_dicts(
  dicts : Array[@dl_mod.StateDict],
) -> @dl_mod.StateDict raise @jax_spec.Refused {
  if dicts.length() == 0 {
    raise @jax_spec.InvalidArgument("dp_average_state_dicts: empty dicts")
  }
  let out = @dl_mod.StateDict::empty()
  for k, slot in dicts[0].entries {
    if slot.role == @dl_mod.Param {
      let acc : Array[@jax_spec.Tensor] = []
      for d in dicts {
        match d.get(k) {
          Some(t) => acc.push(t)
          None =>
            raise @jax_spec.InvalidArgument(
              "dp_average_state_dicts: missing key \{k}",
            )
        }
      }
      out.insert(k, @dl_mod.Param, all_reduce_mean(acc))
    } else {
      out.insert(k, slot.role, slot.value)
    }
  }
  out
}

///|
/// Megatron-style column-parallel + row-parallel MLP forward returning the all-reduced output.
pub fn tp_column_row_forward(
  x : @jax_spec.Tensor,
  w_col_shards : Array[@jax_spec.Tensor],
  w_row_shards : Array[@jax_spec.Tensor],
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  if w_col_shards.length() == 0 ||
    w_col_shards.length() != w_row_shards.length() {
    raise @jax_spec.InvalidArgument(
      "tp_column_row_forward: mismatched shard counts",
    )
  }
  let mut acc = x.matmul(w_col_shards[0]).relu().matmul(w_row_shards[0])
  for i = 1; i < w_col_shards.length(); i = i + 1 {
    acc = acc + x.matmul(w_col_shards[i]).relu().matmul(w_row_shards[i])
  }
  acc
}
