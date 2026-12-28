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
/// Total number of rows across all dataset shards.
pub fn ShardedTensorDataset::length(self : ShardedTensorDataset) -> Int32 {
  self.inner.length()
}

///|
/// Number of shards loaded into the cache so far.
pub fn ShardedTensorDataset::load_count(self : ShardedTensorDataset) -> Int32 {
  self.inner.load_count()
}

///|
/// Number of shards currently held in the cache.
pub fn ShardedTensorDataset::cached_count(self : ShardedTensorDataset) -> Int32 {
  self.inner.cached_count()
}

///|
/// Drop cached shards to release memory.
pub fn ShardedTensorDataset::evict_cache(self : ShardedTensorDataset) -> Unit {
  self.inner.evict_cache()
}

///|
/// Number of raw rows exposed by a shard source.
pub fn ShardedTensorDataset::source_length(
  self : ShardedTensorDataset,
) -> Int64 {
  self.inner.source_length()
}

///|
/// CutMix rectangular region replacement returning `(mixed_tensor, area_lam)` with `lam` matching untouched area.
pub fn cutmix(
  x1 : @jax_spec.Tensor,
  x2 : @jax_spec.Tensor,
  y0~ : Int32,
  x0~ : Int32,
  y1~ : Int32,
  x1_end~ : Int32,
) -> (@jax_spec.Tensor, Double) raise @jax_spec.Refused {
  let sh = x1.shape()
  if sh.length() != 3 || x2.shape() != sh {
    raise @jax_spec.ShapeMismatch("cutmix expects matching [C, H, W] tensors")
  }
  let (c, h, w) = (sh[0], sh[1], sh[2])
  let r0 = if y0 < 0 { 0 } else if y0 > h { h } else { y0 }
  let r1 = if y1 < r0 { r0 } else if y1 > h { h } else { y1 }
  let c0 = if x0 < 0 { 0 } else if x0 > w { w } else { x0 }
  let c1 = if x1_end < c0 { c0 } else if x1_end > w { w } else { x1_end }
  let d1 = x1.to_doubles().copy()
  let d2 = x2.to_doubles()
  for ch = 0; ch < c; ch = ch + 1 {
    for r = r0; r < r1; r = r + 1 {
      for col = c0; col < c1; col = col + 1 {
        let idx = (ch * h + r) * w + col
        d1[idx] = d2[idx]
      }
    }
  }
  let box_area = (r1 - r0).to_double() * (c1 - c0).to_double()
  let total_area = (h * w).to_double()
  let lam = if total_area > 0.0 { 1.0 - box_area / total_area } else { 1.0 }
  (@jax_spec.Tensor::from_array(d1, shape=sh), lam)
}

///|
/// Stitch four `[C, H, W]` images into a 2x2 Mosaic `[C, 2H, 2W]` tensor.
pub fn mosaic_batch(
  tl : @jax_spec.Tensor,
  tr : @jax_spec.Tensor,
  bl : @jax_spec.Tensor,
  br : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let sh = tl.shape()
  if sh.length() != 3 ||
    tr.shape() != sh ||
    bl.shape() != sh ||
    br.shape() != sh {
    raise @jax_spec.ShapeMismatch(
      "mosaic_batch expects four matching [C, H, W] tensors",
    )
  }
  let (c, h, w) = (sh[0], sh[1], sh[2])
  let (oh, ow) = (h * 2, w * 2)
  let out = Array::make(c * oh * ow, 0.0)
  let quads = [
    (tl.to_doubles(), 0, 0),
    (tr.to_doubles(), 0, w),
    (bl.to_doubles(), h, 0),
    (br.to_doubles(), h, w),
  ]
  for q in quads {
    let (src, oy, ox) = q
    for ch = 0; ch < c; ch = ch + 1 {
      for r = 0; r < h; r = r + 1 {
        for col = 0; col < w; col = col + 1 {
          out[(ch * oh + oy + r) * ow + ox + col] = src[(ch * h + r) * w + col]
        }
      }
    }
  }
  @jax_spec.Tensor::from_array(out, shape=[c, oh, ow])
}
