///|
/// Open Backbone -> Neck -> Head architectural kit contracts.
pub(open) trait Backbone {
  fn extract_features(Self, @jax_spec.Tensor) -> @jax_spec.Tensor raise @jax_spec.Refused
}

///|
/// Feature neck configuration that fuses multi-scale backbone outputs.
pub(open) trait Neck {
  fn fuse_neck(Self, Array[@jax_spec.Tensor]) -> Array[@jax_spec.Tensor] raise @jax_spec.Refused
}

///|
/// Task head configuration consuming neck features.
pub(open) trait Head {
  fn predict_head(Self, @jax_spec.Tensor) -> @jax_spec.Tensor raise @jax_spec.Refused
}

///|
/// Feature Pyramid Network (FPN) top-down lateral fusion neck.
pub fn fpn_fuse(levels : Array[@jax_spec.Tensor]) -> Array[@jax_spec.Tensor] {
  if levels.is_empty() {
    return []
  }
  let out = levels.copy()
  let mut i = out.length() - 2
  while i >= 0 {
    out[i] = out[i] + out[i + 1]
    i = i - 1
  }
  out
}

///|
/// Residual block implementing `@dl_mod.Module` and `Backbone`.
pub struct ResNetBlock {
  fc1 : @nn.Linear
  fc2 : @nn.Linear
  norm : @nn.LayerNorm
}

///|
/// Create a residual block with the given channel counts and stride.
pub fn ResNetBlock::new(
  dim : Int32,
  seed~ : UInt64 = 11UL,
) -> ResNetBlock raise @jax_spec.Refused {
  {
    fc1: @nn.Linear::new(dim, dim, seed=seed + 1UL),
    fc2: @nn.Linear::new(dim, dim, seed=seed + 2UL),
    norm: @nn.LayerNorm::new(dim),
  }
}

///|
pub impl @dl_mod.Module for ResNetBlock with fn forward(self, x) {
  let h = @nn.relu(
    @dl_mod.Module::forward(self.fc1, @dl_mod.Module::forward(self.norm, x)),
  )
  x + @dl_mod.Module::forward(self.fc2, h)
}

///|
pub impl @dl_mod.Module for ResNetBlock with fn split(self, prefix~) {
  let sd = @dl_mod.StateDict::empty()
  for k, s in @dl_mod.Module::split(self.fc1, prefix="\{prefix}.fc1").entries {
    sd.entries[k] = s
  }
  for k, s in @dl_mod.Module::split(self.fc2, prefix="\{prefix}.fc2").entries {
    sd.entries[k] = s
  }
  for k, s in @dl_mod.Module::split(self.norm, prefix="\{prefix}.norm").entries {
    sd.entries[k] = s
  }
  sd
}

///|
pub impl @dl_mod.Module for ResNetBlock with fn merge(self, sd, prefix~) {
  {
    fc1: @dl_mod.Module::merge(self.fc1, sd, prefix="\{prefix}.fc1"),
    fc2: @dl_mod.Module::merge(self.fc2, sd, prefix="\{prefix}.fc2"),
    norm: @dl_mod.Module::merge(self.norm, sd, prefix="\{prefix}.norm"),
  }
}

///|
pub impl @dl_mod.Module for ResNetBlock with fn summary_name(_self) {
  "ResNetBlock"
}

///|
pub impl Backbone for ResNetBlock with fn extract_features(self, x) {
  @dl_mod.Module::forward(self, x)
}

///|
/// Spiking residual block coupling surrogate LIF spikes with residual addition.
pub struct SpikingResNetBlock {
  syn : @nn.Linear
  threshold : Double
}

///|
/// Create a spiking residual block over the given channel count.
pub fn SpikingResNetBlock::new(
  dim : Int32,
  threshold~ : Double = 0.5,
  seed~ : UInt64 = 22UL,
) -> SpikingResNetBlock raise @jax_spec.Refused {
  { syn: @nn.Linear::new(dim, dim, seed~), threshold, }
}

///|
/// Forward a spiking feature map through the residual block.
pub fn SpikingResNetBlock::forward(
  self : SpikingResNetBlock,
  x : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let h = @dl_mod.Module::forward(self.syn, x)
  x + @snn.spike_fn(h, threshold=self.threshold)
}

///|
/// ConvNeXt-V2 block with Global Response Normalization (GRN).
pub fn global_response_norm(
  x : @jax_spec.Tensor,
  gamma : Double,
  beta : Double,
  eps~ : Double = 1.0e-6,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let gx = (x * x).sum(axis=x.ndim() - 1).sqrt()
  let mean_gx = gx.mean() + @jax_spec.Tensor::scalar(eps)
  let nx = gx / mean_gx
  let nx_b = nx.reshape([x.shape()[0], 1]).broadcast_to(x.shape())
  x * (@jax_spec.Tensor::scalar(gamma) * nx_b + @jax_spec.Tensor::scalar(1.0)) +
  @jax_spec.Tensor::scalar(beta)
}

///|
/// Compact Vision Transformer (ViT) encoder stack.
pub struct ViT {
  patch_proj : @nn.Linear
  block : @attn.TransformerEncoderLayer
  head : @nn.Linear
}

///|
/// Create a Vision Transformer over image patches with the given width and depth.
pub fn ViT::new(
  patch_dim : Int32,
  dim~ : Int32,
  num_classes~ : Int32,
  seed~ : UInt64 = 44UL,
) -> ViT raise @jax_spec.Refused {
  {
    patch_proj: @nn.Linear::new(patch_dim, dim, seed=seed + 1UL),
    block: @attn.TransformerEncoderLayer::new(
      dim,
      ff_dim=dim * 2,
      seed=seed + 2UL,
    ),
    head: @nn.Linear::new(dim, num_classes, seed=seed + 3UL),
  }
}

///|
/// Encode an image batch with the Vision Transformer.
pub fn ViT::forward(
  self : ViT,
  patches : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let h = @dl_mod.Module::forward(self.patch_proj, patches)
  let enc = @dl_mod.Module::forward(self.block, h)
  let cls = enc.mean(axis=0).reshape([1, enc.shape()[1]])
  @dl_mod.Module::forward(self.head, cls)
}

///|
/// Minimal autoregressive GPT language model block.
pub struct GptLM {
  ln : @nn.LayerNorm
  attn : @attn.SelfAttn
  ff : @nn.SwiGLU
  lm_head : @nn.Linear
}

///|
/// Create a decoder-only language model with the given vocabulary and width.
pub fn GptLM::new(
  dim : Int32,
  vocab_size~ : Int32,
  seed~ : UInt64 = 88UL,
) -> GptLM raise @jax_spec.Refused {
  {
    ln: @nn.LayerNorm::new(dim),
    attn: @attn.SelfAttn::new(dim, causal=true, seed=seed + 1UL),
    ff: @nn.SwiGLU::new(dim, hidden_dim=dim * 2, seed=seed + 2UL),
    lm_head: @nn.Linear::new(dim, vocab_size, bias=false, seed=seed + 3UL),
  }
}

///|
/// Run the decoder-only language model on a token batch.
pub fn GptLM::forward(
  self : GptLM,
  x : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let h1 = x +
    @dl_mod.Module::forward(self.attn, @dl_mod.Module::forward(self.ln, x))
  let h2 = h1 + @dl_mod.Module::forward(self.ff, h1)
  @dl_mod.Module::forward(self.lm_head, h2)
}

///|
/// CLIP dual-encoder projecting image and text embeddings into a shared normalized space.
pub struct ClipDualEncoder {
  img_proj : @nn.Linear
  txt_proj : @nn.Linear
}

///|
/// Create the paired image and text encoders used for contrastive alignment.
pub fn ClipDualEncoder::new(
  img_dim : Int32,
  txt_dim : Int32,
  embed_dim~ : Int32,
  seed~ : UInt64 = 99UL,
) -> ClipDualEncoder raise @jax_spec.Refused {
  {
    img_proj: @nn.Linear::new(img_dim, embed_dim, bias=false, seed=seed + 1UL),
    txt_proj: @nn.Linear::new(txt_dim, embed_dim, bias=false, seed=seed + 2UL),
  }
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
/// DETR bipartite Hungarian minimum-cost assignment reusing `@moongraph/matching.kuhn_munkres`.
/// Given `cost[i][j]` (`N x N` or rectangular), returns matched `(pred_idx, target_idx)` pairs.
pub fn detr_bipartite_match(
  cost : Array[Array[Double]],
) -> Array[(Int32, Int32)] raise @jax_spec.Refused {
  let n_rows = cost.length()
  if n_rows == 0 {
    return []
  }
  let n_cols = cost[0].length()
  let g : @moongraph.Graph[Int32, Double] = @moongraph.Graph::new(
    directed=false,
  )
  for u = 0; u < n_rows + n_cols; u = u + 1 {
    let _ = g.add_node(u)
  }
  let weights : Array[Double] = []
  let mut max_c = 0.0
  for row in cost {
    for v in row {
      if v > max_c {
        max_c = v
      }
    }
  }
  for i = 0; i < n_rows; i = i + 1 {
    for j = 0; j < n_cols; j = j + 1 {
      let w = max_c + 1.0 - cost[i][j]
      let _ = g.add_edge(i, n_rows + j, w)
      weights.push(w)
    }
  }
  let m = @matching.kuhn_munkres(g, weight=fn(e) { weights[e] }) catch {
    _ => raise @jax_spec.InvalidArgument("bipartite matching failed")
  }
  let pairs : Array[(Int32, Int32)] = []
  for pair in m.pairs {
    let (u, v) = pair
    if u < n_rows && v >= n_rows {
      pairs.push((u, v - n_rows))
    } else if v < n_rows && u >= n_rows {
      pairs.push((v, u - n_rows))
    }
  }
  pairs.sort_by((a, b) => a.0.compare(b.0))
  pairs
}
