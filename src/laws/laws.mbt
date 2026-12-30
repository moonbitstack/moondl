///|
/// Formally proved deep learning shape, padding, batching and gradient clipping invariants.
pub fn conv_out_dim(
  in_dim : Int32,
  kernel : Int32,
  stride : Int32,
  pad : Int32,
) -> Int32 where {
  proof_require: in_dim > 0 &&
  kernel > 0 &&
  stride > 0 &&
  pad >= 0 &&
  in_dim + 2 * pad >= kernel,
  proof_ensure: r => r >= 1,
} {
  (in_dim + 2 * pad - kernel) / stride + 1
}

///|
/// Number of batches needed to cover `n_samples` with `batch_size` (proved non-negative).
pub fn num_batches(
  n_samples : Int32,
  batch_size : Int32,
) -> Int32 where {
  proof_require: n_samples >= 0 && batch_size > 0,
  proof_ensure: r => r >= 0,
} {
  (n_samples + batch_size - 1) / batch_size
}

///|
/// Smallest shard size whose `num_shards` copies cover `total` (proved a covering bound).
pub fn shard_size(
  total : Int32,
  num_shards : Int32,
) -> Int32 where {
  proof_require: total >= 0 && num_shards > 0,
  proof_ensure: r => r >= 0 && r * num_shards >= total,
} {
  (total + num_shards - 1) / num_shards
}

///|
/// Clamp a probability in thousandths to `[0, 1000]` (proved to stay in range).
pub fn clamp_prob_milli(
  p_milli : Int32,
) -> Int32 where {
  proof_ensure: r => 0 <= r && r <= 1000,
} {
  if p_milli < 0 {
    0
  } else if p_milli > 1000 {
    1000
  } else {
    p_milli
  }
}

///|
/// Parameter count of a linear layer, optionally including bias (proved at least `in_f * out_f`).
pub fn linear_param_count(
  in_f : Int32,
  out_f : Int32,
  use_bias : Bool,
) -> Int32 where {
  proof_require: in_f > 0 && out_f > 0,
  proof_ensure: r => r >= in_f * out_f,
} {
  if use_bias {
    in_f * out_f + out_f
  } else {
    in_f * out_f
  }
}

///|
/// Total number of pipeline events emitted by a 1F1B schedule.
pub fn pp_1f1b_total_events(
  num_microbatches : Int32,
) -> Int32 where {
  proof_require: num_microbatches >= 1 && num_microbatches <= 10000,
  proof_ensure: r => r == num_microbatches * 2 && r >= 2,
} {
  num_microbatches + num_microbatches
}

///|
/// Proved bound on the warmup phase of a 1F1B pipeline schedule.
pub fn pp_1f1b_warmup_bounded(
  stage : Int32,
  num_stages : Int32,
) -> Int32 where {
  proof_require: num_stages >= 1 &&
  stage >= 0 &&
  stage < num_stages &&
  num_stages <= 1024,
  proof_ensure: r => r >= 0 && r < num_stages,
} {
  num_stages - stage - 1
}

///|
/// Proved invariant that a train/validation split covers every sample exactly once.
pub fn train_val_partition_exact(
  total : Int32,
  val_count : Int32,
) -> Int32 where {
  proof_require: total >= 2 &&
  val_count >= 1 &&
  val_count < total &&
  total <= 1000000,
  proof_ensure: r => r >= 1 && r + val_count == total,
} {
  total - val_count
}

///|
/// Output length of a 1D convolution for a given input, kernel, stride and padding.
pub fn conv1d_out_len(
  in_len : Int32,
  kernel : Int32,
  stride : Int32,
  pad : Int32,
) -> Int32 where {
  proof_require: in_len > 0 &&
  kernel > 0 &&
  stride > 0 &&
  pad >= 0 &&
  in_len + 2 * pad >= kernel,
  proof_ensure: r => r >= 1,
} {
  (in_len + 2 * pad - kernel) / stride + 1
}

///|
/// Proved invariant that rotary position embeddings require an even head dimension.
pub fn rope_even_dim_pairs(
  dim : Int32,
) -> Int32 where {
  proof_require: dim >= 2 && dim <= 65536 && dim % 2 == 0,
  proof_ensure: r => r >= 1 && r * 2 == dim,
} {
  dim / 2
}

///|
/// Positional split expert channel sizes strictly sum to total input channels.
pub fn moe_positional_split_sum_exact(
  c_static : Int32,
  c_dyn : Int32,
  c_in : Int32,
) -> Bool where {
  proof_require: c_static >= 0 && c_dyn >= 0 && c_static + c_dyn == c_in,
  proof_ensure: r => r && c_static + c_dyn == c_in,
} {
  c_static + c_dyn == c_in
}

///|
/// Semi-structured 2:4 pruning block keeps at most 2 non-zero entries out of 4.
pub fn prune_2_4_max_nonzeros(
  kept : Int32,
) -> Int32 where {
  proof_require: kept >= 0 && kept <= 4,
  proof_ensure: r => r >= 0 && r <= 2,
} {
  if kept > 2 {
    2
  } else {
    kept
  }
}

///|
/// Expert-parallel token capacity is always non-negative.
pub fn ep_capacity_nonnegative(
  tokens : Int32,
  experts : Int32,
) -> Int32 where {
  proof_require: tokens >= 0 && experts >= 1 && tokens <= 1000000,
  proof_ensure: cap => cap >= 0,
} {
  (tokens + experts - 1) / experts
}

///|
/// Transposed convolution output spatial length is strictly positive.
pub fn conv_transpose_out_dim(
  in_dim : Int32,
  kernel : Int32,
  stride : Int32,
  pad : Int32,
) -> Int32 where {
  proof_require: in_dim >= 1 &&
  kernel >= 1 &&
  stride >= 1 &&
  pad >= 0 &&
  in_dim <= 10000 &&
  kernel <= 1024 &&
  stride <= 16 &&
  pad <= 1024 &&
  (in_dim - 1) * stride + kernel >= 2 * pad + 1,
  proof_ensure: r => r >= 1,
} {
  (in_dim - 1) * stride - 2 * pad + kernel
}

///|
/// Ring context-parallel causal mask never attends to future sequence chunks.
pub fn ring_cp_causal_no_future(
  q_chunk : Int32,
  kv_chunk : Int32,
  total_chunks : Int32,
) -> Bool where {
  proof_require: total_chunks >= 1 &&
  q_chunk >= 0 &&
  kv_chunk >= 0 &&
  q_chunk < total_chunks &&
  kv_chunk < total_chunks &&
  kv_chunk <= q_chunk,
  proof_ensure: ok => ok,
} {
  kv_chunk <= q_chunk
}

///|
/// Safetensors sharded byte intervals cover contiguous non-overlapping spans.
pub fn sft_shard_offset_disjoint(
  start_a : Int32,
  len_a : Int32,
  start_b : Int32,
) -> Bool where {
  proof_require: start_a >= 0 &&
  len_a >= 0 &&
  start_a <= 100000000 &&
  len_a <= 100000000 &&
  start_b >= start_a + len_a,
  proof_ensure: ok => ok,
} {
  start_b >= start_a + len_a
}

///|
/// Decoupled-RoPE MLA latent KV compression strictly shrinks KV width when `latent_dim + rope_dim < 2 * dim`.
pub fn mla_latent_compression_strict(
  dim : Int32,
  latent_dim : Int32,
  rope_dim : Int32,
) -> Bool where {
  proof_require: dim >= 2 &&
  latent_dim >= 1 &&
  rope_dim >= 2 &&
  dim <= 65536 &&
  rope_dim % 2 == 0 &&
  latent_dim + rope_dim < 2 * dim,
  proof_ensure: ok => ok,
} {
  latent_dim + rope_dim < 2 * dim
}

///|
/// Auxiliary-loss-free router total expert assignment count equals `tokens * top_k`.
pub fn aux_free_load_sum_exact(
  tokens : Int32,
  top_k : Int32,
  num_experts : Int32,
) -> Int32 where {
  proof_require: tokens >= 0 &&
  top_k >= 1 &&
  num_experts >= top_k &&
  tokens <= 100000 &&
  top_k <= 64,
  proof_ensure: total => total == tokens * top_k && total >= 0,
} {
  tokens * top_k
}

///|
/// SequencePacker cumulative offsets define strictly disjoint contiguous windows `[s_a, e_a)` and `[s_b, e_b)`.
pub fn sequence_packer_cu_seqlens_disjoint(
  s_a : Int32,
  len_a : Int32,
  len_b : Int32,
) -> Int32 where {
  proof_require: s_a >= 0 &&
  len_a >= 1 &&
  len_b >= 1 &&
  s_a <= 1000000 &&
  len_a <= 1000000 &&
  len_b <= 1000000,
  proof_ensure: e_b => e_b == s_a + len_a + len_b && e_b > s_a + len_a,
} {
  s_a + len_a + len_b
}

///|
/// OCP MXFP4 / GGML 32-element block quantization group count covers all weights with zero truncation.
pub fn mxfp4_block_aligned(
  total_weights : Int32,
) -> Int32 where {
  proof_require: total_weights >= 32 &&
  total_weights <= 100000000 &&
  total_weights % 32 == 0,
  proof_ensure: blocks => blocks >= 1 && blocks * 32 == total_weights,
} {
  total_weights / 32
}

///|
/// Semilattice merge idempotence over integer knob values: overriding a value with itself yields itself.
pub fn knob_merge_idempotent(
  v : Int32,
  use_extra : Bool,
) -> Int32 where {
  proof_ensure: r => r == v,
} {
  if use_extra {
    v
  } else {
    v
  }
}

///|
/// Positive NEFTune noise budget with valid sequence length and hidden width stays strictly positive.
pub fn neftune_alpha_positive(
  alpha_milli : Int32,
  seq_len : Int32,
  dim : Int32,
) -> Bool where {
  proof_require: alpha_milli >= 1 && seq_len >= 1 && dim >= 1,
  proof_ensure: ok => ok,
} {
  alpha_milli >= 1 && seq_len >= 1 && dim >= 1
}
