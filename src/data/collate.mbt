///|
/// In-memory supervised dataset holding feature rows and numeric targets.
pub struct TensorDataset {
  features : Array[Array[Double]]
  targets : Array[Double]
  num_classes : Int32
}

///|
/// Create a dataset from `features` rows and `targets`; `num_classes` records the label count.
pub fn TensorDataset::new(
  features : Array[Array[Double]],
  targets : Array[Double],
  num_classes~ : Int32 = 2,
) -> TensorDataset {
  { features, targets, num_classes, }
}

///|
/// Select `feature_cols` and `target_col` from a `@moondata.DataFrame` into a dataset.
pub fn TensorDataset::from_dataframe(
  df : @col.DataFrame,
  feature_cols : Array[String],
  target_col : String,
  num_classes~ : Int32 = 2,
) -> TensorDataset raise @jax_spec.Refused {
  let n = df.height().to_int()
  let features : Array[Array[Double]] = Array::makei(n, _ => [])
  for cname in feature_cols {
    let s = df.column(cname) catch {
      _ => raise @jax_spec.InvalidArgument("missing column \{cname}")
    }
    for i = 0; i < n; i = i + 1 {
      features[i].push(s.get(i).as_f64().unwrap_or(0.0))
    }
  }
  let ts = df.column(target_col) catch {
    _ => raise @jax_spec.InvalidArgument("missing target \{target_col}")
  }
  let targets : Array[Double] = []
  for i = 0; i < n; i = i + 1 {
    targets.push(ts.get(i).as_f64().unwrap_or(0.0))
  }
  { features, targets, num_classes, }
}

///|
/// Return the number of rows in the dataset.
pub fn TensorDataset::len(self : TensorDataset) -> Int32 {
  self.features.length()
}

///|
/// Apply a pure feature transform across every sample row.
pub fn TensorDataset::map_features(
  self : TensorDataset,
  f : (Array[Double]) -> Array[Double],
) -> TensorDataset {
  let mapped : Array[Array[Double]] = []
  for row in self.features {
    mapped.push(f(row))
  }
  {
    features: mapped,
    targets: self.targets.copy(),
    num_classes: self.num_classes,
  }
}

///|
/// Deterministic seeded train/validation split delegating directly to `@moondata/split.train_val_test_split`.
pub fn TensorDataset::train_val_split(
  self : TensorDataset,
  val_ratio~ : Double = 0.2,
  seed~ : UInt64 = 42UL,
) -> (TensorDataset, TensorDataset) raise @jax_spec.Refused {
  let n = self.len()
  if val_ratio <= 0.0 || val_ratio >= 1.0 || n < 2 {
    raise @jax_spec.InvalidArgument(
      "train_val_split: require 0 < val_ratio < 1 and len >= 2",
    )
  }
  let (tr_idx, va_idx, _te) = @split.train_val_test_split(
    n,
    val_ratio~,
    test_ratio=0.0,
    seed~,
  ) catch {
    e => raise @jax_spec.InvalidArgument(e.message())
  }
  let tr_f : Array[Array[Double]] = []
  let tr_t : Array[Double] = []
  for idx in tr_idx {
    tr_f.push(self.features[idx].copy())
    tr_t.push(self.targets[idx])
  }
  let va_f : Array[Array[Double]] = []
  let va_t : Array[Double] = []
  for idx in va_idx {
    va_f.push(self.features[idx].copy())
    va_t.push(self.targets[idx])
  }
  (
    { features: tr_f, targets: tr_t, num_classes: self.num_classes, },
    { features: va_f, targets: va_t, num_classes: self.num_classes, },
  )
}

///|
/// Convert this `TensorDataset` into a generic `@moondata/dataset.Dataset`.
pub fn TensorDataset::to_dataset(
  self : TensorDataset,
) -> @dataset.Dataset[(Array[Double], Int32)] raise @jax_spec.Refused {
  @dataset.Dataset::new(self.len(), i => {
    (self.features[i], self.targets[i].to_int())
  }) catch {
    e => raise @jax_spec.InvalidArgument(e.message())
  }
}

///|
/// Batch iterator over a `TensorDataset` delegating directly to `PipeLoader` (`@moondata/pipe.DataLoader`).
pub struct DataLoader {
  dataset : TensorDataset
  batch_size : Int32
  shuffle : Bool
  seed : UInt64
}

///|
/// Create a loader with a batch size, shuffle flag and shuffle seed.
pub fn DataLoader::new(
  dataset : TensorDataset,
  batch_size~ : Int32 = 32,
  shuffle~ : Bool = false,
  seed~ : UInt64 = 42UL,
) -> DataLoader {
  { dataset, batch_size, shuffle, seed, }
}

///|
/// Split the dataset into `(features, targets)` batches via `@moondata/pipe.DataLoader`.
pub fn DataLoader::batches(
  self : DataLoader,
) -> Array[(@jax_spec.Tensor, Array[Int32])] raise @jax_spec.Refused {
  if self.dataset.len() == 0 {
    return []
  }
  let pipe = PipeLoader::new(
    self.dataset,
    batch_size=self.batch_size,
    shuffle=self.shuffle,
    seed=self.seed,
  )
  let out : Array[(@jax_spec.Tensor, Array[Int32])] = []
  while true {
    match pipe.next_batch() {
      Some(b) => out.push(b)
      None => break
    }
  }
  out
}

///|
/// Resumable tensor batch loader backed directly by `@moondata/pipe.DataLoader`.
pub struct PipeLoader {
  inner : @pipe.DataLoader[
    (Array[Double], Int32),
    (@jax_spec.Tensor, Array[Int32]),
  ]
}

///|
/// Build a `PipeLoader` delegating sampling, prefetch, and `LoaderState` checkpointing to `@moondata/pipe`.
pub fn PipeLoader::new(
  dataset : TensorDataset,
  batch_size~ : Int32 = 32,
  shuffle~ : Bool = false,
  drop_last~ : Bool = false,
  seed~ : UInt64 = 42UL,
  load_policy~ : @dataset.LoadPolicy = @dataset.LoadPolicy::Eager,
) -> PipeLoader raise @jax_spec.Refused {
  let ds = dataset.to_dataset()
  let sampler : &@sample.Sampler = if shuffle {
    let rs : &@sample.Sampler = @sample.RandomSampler::new(dataset.len(), seed~) catch {
      e => raise @jax_spec.InvalidArgument(e.message())
    }
    rs
  } else {
    let ss : &@sample.Sampler = @sample.SequentialSampler::new(dataset.len()) catch {
      e => raise @jax_spec.InvalidArgument(e.message())
    }
    ss
  }
  let collate : @pipe.Collate[
    (Array[Double], Int32),
    (@jax_spec.Tensor, Array[Int32]),
  ] = @pipe.Collate::new(items => {
    let fdim = if items.is_empty() { 0 } else { items[0].0.length() }
    let rows : Array[Double] = []
    let labels : Array[Int32] = []
    for it in items {
      for v in it.0 {
        rows.push(v)
      }
      labels.push(it.1)
    }
    let xt = @jax_spec.Tensor::from_array(rows, shape=[items.length(), fdim]) catch {
      e => raise @col.Malformed(Show::to_string(e))
    }
    (xt, labels)
  })
  let cfg = @pipe.LoaderConfig::resolve(
    batch_size~,
    drop_last~,
    load_policy~,
    seed~,
  )
  let inner = @pipe.DataLoader::new(ds, sampler, collate, config=cfg) catch {
    e => raise @jax_spec.InvalidArgument(e.message())
  }
  { inner, }
}

///|
/// Pull the next collated `(features, labels)` batch, or `None` at epoch end.
pub fn PipeLoader::next_batch(
  self : PipeLoader,
) -> (@jax_spec.Tensor, Array[Int32])? raise @jax_spec.Refused {
  self.inner.next_batch() catch {
    e => raise @jax_spec.InvalidArgument(e.message())
  }
}

///|
/// Snapshot the current `@moondata/pipe.LoaderState` cursor for exact mid-epoch resumption.
pub fn PipeLoader::state(self : PipeLoader) -> @pipe.LoaderState {
  self.inner.state()
}

///|
/// Restore cursor state from a previously captured `@moondata/pipe.LoaderState`.
pub fn PipeLoader::resume_from(
  self : PipeLoader,
  st : @pipe.LoaderState,
) -> Unit raise @jax_spec.Refused {
  self.inner.resume_from(st) catch {
    e => raise @jax_spec.InvalidArgument(e.message())
  }
}

///|
/// Reset loader cursor to the start of `epoch`.
pub fn PipeLoader::reset_epoch(
  self : PipeLoader,
  epoch : Int32,
) -> Unit raise @jax_spec.Refused {
  self.inner.reset_epoch(epoch) catch {
    e => raise @jax_spec.InvalidArgument(e.message())
  }
}

///|
/// Right-pad variable-length token/feature sequences to the batch maximum returning `(padded, mask)`.
pub fn pad_seq_collate(
  seqs : Array[Array[Double]],
  pad_value~ : Double = 0.0,
) -> (@jax_spec.Tensor, @jax_spec.Tensor) raise @jax_spec.Refused {
  let n = seqs.length()
  let mut max_len = 0
  for s in seqs {
    if s.length() > max_len {
      max_len = s.length()
    }
  }
  let data = Array::make(n * max_len, pad_value)
  let mask = Array::make(n * max_len, 0.0)
  for i = 0; i < n; i = i + 1 {
    let s = seqs[i]
    for j = 0; j < s.length(); j = j + 1 {
      data[i * max_len + j] = s[j]
      mask[i * max_len + j] = 1.0
    }
  }
  (
    @jax_spec.Tensor::from_array(data, shape=[n, max_len]),
    @jax_spec.Tensor::from_array(mask, shape=[n, max_len]),
  )
}

///|
/// Zero-padding variable-length sequence packer emitting contiguous tokens, `cu_seqlens`, and per-segment `position_ids`.
pub struct SequencePacker {
  tokens : Array[Double]
  cu_seqlens : Array[Int32]
  position_ids : Array[Int32]
}

///|
/// Pack multiple variable-length sequences into a flat stream with zero padding for block-diagonal `flash_attn_varlen`.
pub fn SequencePacker::pack(seqs : ArrayView[Array[Double]]) -> SequencePacker {
  let tokens : Array[Double] = []
  let cu_seqlens : Array[Int32] = [0]
  let position_ids : Array[Int32] = []
  let mut offset = 0
  for s in seqs {
    for j = 0; j < s.length(); j = j + 1 {
      tokens.push(s[j])
      position_ids.push(j)
    }
    offset = offset + s.length()
    cu_seqlens.push(offset)
  }
  { tokens, cu_seqlens, position_ids, }
}

///|
/// Total number of packed tokens across all segments.
pub fn SequencePacker::total_len(self : SequencePacker) -> Int32 {
  self.tokens.length()
}

///|
/// Per-segment lengths derived from `cu_seqlens`.
pub fn SequencePacker::segment_lengths(self : SequencePacker) -> Array[Int32] {
  let out : Array[Int32] = []
  for i = 1; i < self.cu_seqlens.length(); i = i + 1 {
    out.push(self.cu_seqlens[i] - self.cu_seqlens[i - 1])
  }
  out
}

///|
/// Pairwise preference sample for DPO/IPO/ORPO/SimPO alignment training.
pub struct PrefSample {
  chosen : Array[Double]
  rejected : Array[Double]
}

///|
/// Construct a pairwise preference sample.
pub fn PrefSample::new(
  chosen : Array[Double],
  rejected : Array[Double],
) -> PrefSample {
  { chosen, rejected, }
}

///|
/// Collate a batch of `PrefSample` rows into padded `(chosen, rejected)` tensors and their masks.
pub fn pref_collate(
  samples : ArrayView[PrefSample],
  pad_value~ : Double = 0.0,
) -> (@jax_spec.Tensor, @jax_spec.Tensor, @jax_spec.Tensor, @jax_spec.Tensor) raise @jax_spec.Refused {
  let chosen_seqs : Array[Array[Double]] = []
  let rejected_seqs : Array[Array[Double]] = []
  for s in samples {
    chosen_seqs.push(s.chosen)
    rejected_seqs.push(s.rejected)
  }
  let (c_t, c_m) = pad_seq_collate(chosen_seqs, pad_value~)
  let (r_t, r_m) = pad_seq_collate(rejected_seqs, pad_value~)
  (c_t, c_m, r_t, r_m)
}
