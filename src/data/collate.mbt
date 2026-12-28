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
/// Deterministic seeded train/validation split preserving sample/target pairing.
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
  let idxs : Array[Int32] = Array::makei(n, i => i)
  let rng = @moonrand.seeded(Bytes::make(32, seed.to_byte())[:])
  @moonrand.shuffle(rng, idxs)
  let mut val_n = (n.to_double() * val_ratio).to_int()
  if val_n < 1 {
    val_n = 1
  }
  if val_n >= n {
    val_n = n - 1
  }
  let tr_f : Array[Array[Double]] = []
  let tr_t : Array[Double] = []
  let va_f : Array[Array[Double]] = []
  let va_t : Array[Double] = []
  for i = 0; i < n; i = i + 1 {
    let idx = idxs[i]
    if i < val_n {
      va_f.push(self.features[idx].copy())
      va_t.push(self.targets[idx])
    } else {
      tr_f.push(self.features[idx].copy())
      tr_t.push(self.targets[idx])
    }
  }
  (
    { features: tr_f, targets: tr_t, num_classes: self.num_classes, },
    { features: va_f, targets: va_t, num_classes: self.num_classes, },
  )
}

///|
/// Batch iterator over a `TensorDataset` with optional deterministic shuffling.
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
/// Split the dataset into `(features, targets)` batches; features have shape `[batch, features]`.
pub fn DataLoader::batches(
  self : DataLoader,
) -> Array[(@jax_spec.Tensor, Array[Int32])] raise @jax_spec.Refused {
  let n = self.dataset.len()
  let idxs : Array[Int32] = Array::makei(n, i => i)
  if self.shuffle && n > 1 {
    let rng = @moonrand.seeded(Bytes::make(32, self.seed.to_byte())[:])
    @moonrand.shuffle(rng, idxs)
  }
  let out : Array[(@jax_spec.Tensor, Array[Int32])] = []
  let mut start = 0
  while start < n {
    let end_ = if start + self.batch_size < n {
      start + self.batch_size
    } else {
      n
    }
    let rows : Array[Double] = []
    let labels : Array[Int32] = []
    let fdim = if n > 0 { self.dataset.features[0].length() } else { 0 }
    for k = start; k < end_; k = k + 1 {
      let row = self.dataset.features[idxs[k]]
      for v in row {
        rows.push(v)
      }
      labels.push(self.dataset.targets[idxs[k]].to_int())
    }
    let x_t = @jax_spec.Tensor::from_array(rows, shape=[end_ - start, fdim])
    out.push((x_t, labels))
    start = end_
  }
  out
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
