///|
pub struct TensorDataset {
  features : Array[Array[Double]]
  targets : Array[Double]
  num_classes : Int32
}

///|
pub fn TensorDataset::new(
  features : Array[Array[Double]],
  targets : Array[Double],
  num_classes~ : Int32 = 2,
) -> TensorDataset {
  { features, targets, num_classes, }
}

///|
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
pub struct DataLoader {
  dataset : TensorDataset
  batch_size : Int32
  shuffle : Bool
  seed : UInt64
}

///|
pub fn DataLoader::new(
  dataset : TensorDataset,
  batch_size~ : Int32 = 32,
  shuffle~ : Bool = false,
  seed~ : UInt64 = 42UL,
) -> DataLoader {
  { dataset, batch_size, shuffle, seed, }
}

///|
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
