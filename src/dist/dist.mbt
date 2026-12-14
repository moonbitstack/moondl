///|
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
#derive(Eq, @debug.Debug)
pub(all) struct MeshSpec {
  dp : Int32
  tp : Int32
  pp : Int32
  ep : Int32
}

///|
pub fn MeshSpec::new(
  dp~ : Int32 = 1,
  tp~ : Int32 = 1,
  pp~ : Int32 = 1,
  ep~ : Int32 = 1,
) -> MeshSpec {
  { dp, tp, pp, ep, }
}

///|
pub fn MeshSpec::world_size(self : MeshSpec) -> Int32 {
  self.dp * self.tp * self.pp * self.ep
}

///|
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
