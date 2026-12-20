///|
/// ZeRO-style gradient shard partitioning across `world_size` ranks.
pub fn zero_shard_grads(
  grads : Array[Double],
  rank~ : Int32,
  world_size~ : Int32,
) -> Array[Double] {
  let shard_sz = (grads.length() + world_size - 1) / world_size
  let start = rank * shard_sz
  let end = if start + shard_sz < grads.length() {
    start + shard_sz
  } else {
    grads.length()
  }
  if start >= grads.length() {
    []
  } else {
    grads[start:end].to_owned()
  }
}

///|
/// Expert-Parallel (EP) capacity-bounded token dispatch index builder.
pub fn ep_dispatch_indices(
  expert_ids : Array[Int32],
  num_experts~ : Int32,
  capacity~ : Int32,
) -> Array[Array[Int32]] {
  let buckets : Array[Array[Int32]] = Array::makei(num_experts, fn(_e) { [] })
  for i = 0; i < expert_ids.length(); i = i + 1 {
    let e = expert_ids[i]
    if e >= 0 && e < num_experts && buckets[e].length() < capacity {
      buckets[e].push(i)
    }
  }
  buckets
}
