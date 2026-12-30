///|
/// CLIP / SigLIP dual-encoder projecting image and text embeddings into a shared normalized space.
pub struct ClipDualEncoder {
  img_proj : @nn.Linear
  txt_proj : @nn.Linear
  log_temp : Double
}

///|
/// Create the paired image and text encoders used for contrastive alignment.
pub fn ClipDualEncoder::new(
  img_dim : Int32,
  txt_dim : Int32,
  embed_dim~ : Int32,
  log_temp~ : Double = 0.0,
  seed~ : UInt64 = 99UL,
) -> ClipDualEncoder raise @jax_spec.Refused {
  {
    img_proj: @nn.Linear::new(img_dim, embed_dim, bias=false, seed=seed + 1UL),
    txt_proj: @nn.Linear::new(txt_dim, embed_dim, bias=false, seed=seed + 2UL),
    log_temp,
  }
}

///|
fn l2_normalize_rows(
  x : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let sh = x.shape()
  if sh.length() != 2 {
    return x
  }
  let (n, d) = (sh[0], sh[1])
  let xd = x.to_doubles()
  let out = Array::make(n * d, 0.0)
  for i = 0; i < n; i = i + 1 {
    let mut sq = 0.0
    for j = 0; j < d; j = j + 1 {
      let v = xd[i * d + j]
      sq = sq + v * v
    }
    let inv = 1.0 / sq.sqrt().max(1.0e-12)
    for j = 0; j < d; j = j + 1 {
      out[i * d + j] = xd[i * d + j] * inv
    }
  }
  @jax_spec.Tensor::from_array(out, shape=[n, d])
}

///|
/// Project and L2-normalize image feature vectors.
pub fn ClipDualEncoder::encode_image(
  self : ClipDualEncoder,
  img : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  l2_normalize_rows(@dl_mod.Module::forward(self.img_proj, img))
}

///|
/// Project and L2-normalize text feature vectors.
pub fn ClipDualEncoder::encode_text(
  self : ClipDualEncoder,
  txt : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  l2_normalize_rows(@dl_mod.Module::forward(self.txt_proj, txt))
}

///|
/// Compute image-text similarity logits for a batch.
pub fn ClipDualEncoder::similarity_logits(
  self : ClipDualEncoder,
  img : @jax_spec.Tensor,
  txt : @jax_spec.Tensor,
  logit_scale~ : Double = 1.0,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let ei = @dl_mod.Module::forward(self.img_proj, img)
  let et = @dl_mod.Module::forward(self.txt_proj, txt)
  ei.matmul(et.transpose()) * @jax_spec.Tensor::scalar(logit_scale)
}

///|
/// Compute symmetric InfoNCE contrastive loss over paired `(img, txt)` batches using `exp(log_temp)`.
pub fn ClipDualEncoder::info_nce_loss(
  self : ClipDualEncoder,
  img : @jax_spec.Tensor,
  txt : @jax_spec.Tensor,
) -> Double raise @jax_spec.Refused {
  let ei = self.encode_image(img)
  let et = self.encode_text(txt)
  let scale = @math.exp(self.log_temp)
  let logits = ei.matmul(et.transpose()) * @jax_spec.Tensor::scalar(scale)
  let n = logits.shape()[0]
  let ld = logits.to_doubles()
  let mut loss_i = 0.0
  let mut loss_t = 0.0
  for i = 0; i < n; i = i + 1 {
    let mut max_r = -1.0e308
    let mut max_c = -1.0e308
    for j = 0; j < n; j = j + 1 {
      let vr = ld[i * n + j]
      let vc = ld[j * n + i]
      if vr > max_r {
        max_r = vr
      }
      if vc > max_c {
        max_c = vc
      }
    }
    let mut sum_r = 0.0
    let mut sum_c = 0.0
    for j = 0; j < n; j = j + 1 {
      sum_r = sum_r + @math.exp(ld[i * n + j] - max_r)
      sum_c = sum_c + @math.exp(ld[j * n + i] - max_c)
    }
    loss_i = loss_i - (ld[i * n + i] - max_r - @math.ln(sum_r))
    loss_t = loss_t - (ld[i * n + i] - max_c - @math.ln(sum_c))
  }
  0.5 * (loss_i + loss_t) / n.to_double().max(1.0)
}

///|
/// Compute pairwise sigmoid contrastive (`SigLIP`) loss over paired `(img, txt)` batches.
pub fn ClipDualEncoder::siglip_loss(
  self : ClipDualEncoder,
  img : @jax_spec.Tensor,
  txt : @jax_spec.Tensor,
  bias~ : Double = 0.0,
) -> Double raise @jax_spec.Refused {
  let ei = self.encode_image(img)
  let et = self.encode_text(txt)
  let scale = @math.exp(self.log_temp)
  let logits = ei.matmul(et.transpose()) * @jax_spec.Tensor::scalar(scale)
  let n = logits.shape()[0]
  let ld = logits.to_doubles()
  let mut acc = 0.0
  for i = 0; i < n; i = i + 1 {
    for j = 0; j < n; j = j + 1 {
      let y = if i == j { 1.0 } else { -1.0 }
      let margin = y * (ld[i * n + j] + bias)
      let sp = if margin > 30.0 {
        0.0
      } else if margin < -30.0 {
        -margin
      } else {
        @math.ln(1.0 + @math.exp(-margin))
      }
      acc = acc + sp
    }
  }
  acc / (n * n).to_double().max(1.0)
}
