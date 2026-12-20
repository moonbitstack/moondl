///|
/// Convert a `@moondata/dataset.TrajectoryDataset` into `(obs, act, reward, next_obs)` tensor rows.
pub fn trajectory_rewards_tensor(
  ds : @dataset.TrajectoryDataset,
) -> Array[Double] {
  ds.transitions.map(fn(tr) { tr.reward })
}

///|
/// Mixup batch augmentation `lam * x1 + (1 - lam) * x2`.
pub fn mixup(
  x1 : @jax_spec.Tensor,
  x2 : @jax_spec.Tensor,
  lam~ : Double = 0.5,
) -> @jax_spec.Tensor {
  x1 * @jax_spec.Tensor::scalar(lam) + x2 * @jax_spec.Tensor::scalar(1.0 - lam)
}

///|
/// Time/frequency masking spectrogram augmentation (`SpecAugment`).
pub fn spec_augment(
  spec : @jax_spec.Tensor,
  mask_start~ : Int32,
  mask_len~ : Int32,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let sh = spec.shape()
  let d = spec.to_doubles().copy()
  let cols = sh[sh.length() - 1]
  let rows = d.length() / cols
  for r = 0; r < rows; r = r + 1 {
    for c = mask_start; c < mask_start + mask_len && c < cols; c = c + 1 {
      if c >= 0 {
        d[r * cols + c] = 0.0
      }
    }
  }
  @jax_spec.Tensor::from_array(d, shape=sh)
}

///|
/// Encode a tensor's values as contiguous 8-byte IEEE-754 little-endian doubles.
pub fn encode_tensor_shard(
  t : @jax_spec.Tensor,
) -> Bytes raise @jax_spec.Refused {
  let vals = t.to_doubles()
  let buf = Buffer(capacity=vals.length() * 8)
  for v in vals {
    @fixed.write_u64(buf, v.reinterpret_as_uint64(), order=@fixed.Order::Little)
  }
  buf.to_bytes()
}

///|
/// Decode contiguous 8-byte IEEE-754 little-endian doubles into a shaped tensor.
pub fn decode_tensor_shard(
  raw : Bytes,
  shape : Array[Int32],
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let mut elems = 1
  for d in shape {
    if d < 0 {
      raise @jax_spec.InvalidArgument("decode_tensor_shard: negative dimension")
    }
    elems = elems * d
  }
  let expected = elems * 8
  if raw.length() != expected {
    raise @jax_spec.InvalidArgument(
      "decode_tensor_shard: expected \{expected} bytes, got \{raw.length()}",
    )
  }
  let vals = Array::make(elems, 0.0)
  for i = 0; i < elems; i = i + 1 {
    match @fixed.read_u64(raw[:], at=i * 8, order=@fixed.Order::Little) {
      Some(bits) => vals[i] = bits.reinterpret_as_double()
      None =>
        raise @jax_spec.InvalidArgument(
          "decode_tensor_shard: truncated shard at index \{i}",
        )
    }
  }
  @jax_spec.Tensor::from_array(vals, shape~)
}

///|
/// Read a byte range at a 64-bit offset from a `@moonvar/slice.ByteSource` (>2 GiB safe).
pub fn read_shard_bytes(
  source : &@slice.ByteSource,
  offset : Int64,
  length : Int32,
) -> Bytes raise @jax_spec.Refused {
  @slice.read_bytes_at(source, offset, length) catch {
    e => raise @jax_spec.InvalidArgument(Show::to_string(e))
  }
}

///|
/// Paged tensor dataset backed by `@moondata/dataset.ShardedDataset` and `@moonvar/slice.ByteSource`.
pub struct ShardedTensorDataset {
  inner : @dataset.ShardedDataset[@jax_spec.Tensor]
  shape : Array[Int32]
}

///|
/// Construct a `ShardedTensorDataset` from any 64-bit `@moonvar/slice.ByteSource`.
pub fn ShardedTensorDataset::from_source(
  source : &@slice.ByteSource,
  entries : Array[@dataset.ShardEntry],
  shape : Array[Int32],
  policy~ : @dataset.LoadPolicy = @dataset.LoadPolicy::OnDemand,
) -> ShardedTensorDataset raise @jax_spec.Refused {
  let sh = shape.copy()
  let inner = @dataset.ShardedDataset::new(
    source,
    entries,
    raw => {
      decode_tensor_shard(raw, sh) catch {
        e => raise @col.Malformed(Show::to_string(e))
      }
    },
    policy~,
  ) catch {
    e => raise @jax_spec.InvalidArgument(e.message())
  }
  { inner, shape: sh, }
}

///|
/// Construct a `ShardedTensorDataset` over an in-memory `BytesView`.
pub fn ShardedTensorDataset::from_bytes(
  blob : BytesView,
  entries : Array[@dataset.ShardEntry],
  shape : Array[Int32],
  policy~ : @dataset.LoadPolicy = @dataset.LoadPolicy::OnDemand,
) -> ShardedTensorDataset raise @jax_spec.Refused {
  let src = @slice.BytesSource::of(blob)
  ShardedTensorDataset::from_source(src, entries, shape, policy~)
}

///|
/// Load shard `idx` according to the configured `LoadPolicy`.
#alias("_[_]")
pub fn ShardedTensorDataset::at(
  self : ShardedTensorDataset,
  idx : Int32,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  self.inner.at(idx) catch {
    e => raise @jax_spec.InvalidArgument(e.message())
  }
}

///|
pub fn ShardedTensorDataset::length(self : ShardedTensorDataset) -> Int32 {
  self.inner.length()
}

///|
pub fn ShardedTensorDataset::load_count(self : ShardedTensorDataset) -> Int32 {
  self.inner.load_count()
}

///|
pub fn ShardedTensorDataset::cached_count(self : ShardedTensorDataset) -> Int32 {
  self.inner.cached_count()
}

///|
pub fn ShardedTensorDataset::evict_cache(self : ShardedTensorDataset) -> Unit {
  self.inner.evict_cache()
}

///|
pub fn ShardedTensorDataset::source_length(
  self : ShardedTensorDataset,
) -> Int64 {
  self.inner.source_length()
}
