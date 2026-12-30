// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Anchor-free decoupled detection head (`YoloDet`: classification logits + 4 box coords).
pub struct YoloDet {
  cls_head : @nn.Linear
  reg_head : @nn.Linear
}

///|
/// Creates a `YoloDet` head predicting `num_classes` scores and 4 LTRB box offsets.
pub fn YoloDet::new(
  in_dim : Int32,
  num_classes : Int32,
  seed~ : UInt64 = 51UL,
) -> YoloDet raise @jax_spec.Refused {
  {
    cls_head: @nn.Linear::new(in_dim, num_classes, seed=seed + 1UL),
    reg_head: @nn.Linear::new(in_dim, 4, seed=seed + 2UL),
  }
}

///|
/// Runs decoupled classification and box regression heads returning `(cls_logits, box_preds)`.
pub fn YoloDet::forward(
  self : YoloDet,
  feat : @jax_spec.Tensor,
) -> (@jax_spec.Tensor, @jax_spec.Tensor) raise @jax_spec.Refused {
  (
    @dl_mod.Module::forward(self.cls_head, feat),
    @dl_mod.Module::forward(self.reg_head, feat),
  )
}

///|
/// Prototype-mask instance segmentation detector (`YoloSeg`).
pub struct YoloSeg {
  det : YoloDet
  mask_coef : @nn.Linear
  num_protos : Int32
}

///|
/// Creates a `YoloSeg` head with `num_protos` mask prototype coefficients.
pub fn YoloSeg::new(
  in_dim : Int32,
  num_classes : Int32,
  num_protos~ : Int32 = 8,
  seed~ : UInt64 = 61UL,
) -> YoloSeg raise @jax_spec.Refused {
  {
    det: YoloDet::new(in_dim, num_classes, seed~),
    mask_coef: @nn.Linear::new(in_dim, num_protos, seed=seed + 10UL),
    num_protos,
  }
}

///|
/// Returns `(cls_logits, box_preds, mask_coefficients)`.
pub fn YoloSeg::forward(
  self : YoloSeg,
  feat : @jax_spec.Tensor,
) -> (@jax_spec.Tensor, @jax_spec.Tensor, @jax_spec.Tensor) raise @jax_spec.Refused {
  let (c, b) = self.det.forward(feat)
  let m = @dl_mod.Module::forward(self.mask_coef, feat)
  (c, b, m)
}

///|
/// Real-time end-to-end set-prediction detector (`RtDetr`) with Hungarian matching
/// delegated directly to `@moongraph/matching.kuhn_munkres`.
pub struct RtDetr {
  det : YoloDet
}

///|
/// Creates an `RtDetr` head.
pub fn RtDetr::new(
  in_dim : Int32,
  num_classes : Int32,
  seed~ : UInt64 = 71UL,
) -> RtDetr raise @jax_spec.Refused {
  { det: YoloDet::new(in_dim, num_classes, seed~), }
}

///|
/// Matches predicted queries to ground-truth targets via `detr_bipartite_match` (`@moongraph/matching.kuhn_munkres`).
pub fn RtDetr::match_queries(
  _self : RtDetr,
  cost : Array[Array[Double]],
) -> Array[(Int32, Int32)] raise @jax_spec.Refused {
  detr_bipartite_match(cost)
}

///|
/// Predicts `(cls_logits, box_preds)` for query embeddings.
pub fn RtDetr::forward(
  self : RtDetr,
  queries : @jax_spec.Tensor,
) -> (@jax_spec.Tensor, @jax_spec.Tensor) raise @jax_spec.Refused {
  self.det.forward(queries)
}

///|
/// Two-stage `FasterRcnn` detector combining RPN proposals, `@nn.roi_align` pooling, and box/class heads.
pub struct FasterRcnn {
  rpn_cls : @nn.Linear
  rpn_reg : @nn.Linear
  roi_cls : @nn.Linear
  roi_reg : @nn.Linear
  pool_h : Int32
  pool_w : Int32
}

///|
/// Create a `FasterRcnn` detector operating on feature maps with `in_ch` channels.
pub fn FasterRcnn::new(
  in_ch : Int32,
  num_classes : Int32,
  pool_h~ : Int32 = 2,
  pool_w~ : Int32 = 2,
  seed~ : UInt64 = 81UL,
) -> FasterRcnn raise @jax_spec.Refused {
  let flat_dim = in_ch * pool_h * pool_w
  {
    rpn_cls: @nn.Linear::new(in_ch, 1, seed=seed + 1UL),
    rpn_reg: @nn.Linear::new(in_ch, 4, seed=seed + 2UL),
    roi_cls: @nn.Linear::new(flat_dim, num_classes, seed=seed + 3UL),
    roi_reg: @nn.Linear::new(flat_dim, 4, seed=seed + 4UL),
    pool_h,
    pool_w,
  }
}

///|
/// Pool candidate `boxes` (`[batch_idx, x1, y1, x2, y2]`) from `[N, C, H, W]` via `@nn.roi_align`
/// and return `(cls_logits, box_deltas)`.
pub fn FasterRcnn::forward_rois(
  self : FasterRcnn,
  feat : @jax_spec.Tensor,
  boxes : Array[Array[Double]],
  spatial_scale~ : Double = 1.0,
) -> (@jax_spec.Tensor, @jax_spec.Tensor) raise @jax_spec.Refused {
  let pooled = @nn.roi_align(
    feat,
    boxes,
    self.pool_h,
    self.pool_w,
    spatial_scale~,
  )
  let sh = pooled.shape()
  let flat = pooled.reshape([sh[0], sh[1] * sh[2] * sh[3]])
  (
    @dl_mod.Module::forward(self.roi_cls, flat),
    @dl_mod.Module::forward(self.roi_reg, flat),
  )
}

///|
/// End-to-end set-prediction `Detr` head with query projection and Hungarian bipartite matching.
pub struct Detr {
  query_proj : @nn.Linear
  det : YoloDet
}

///|
/// Create a `Detr` head mapping query embeddings of width `in_dim` to `num_classes` and 4 box coordinates.
pub fn Detr::new(
  in_dim : Int32,
  num_classes : Int32,
  seed~ : UInt64 = 91UL,
) -> Detr raise @jax_spec.Refused {
  {
    query_proj: @nn.Linear::new(in_dim, in_dim, seed=seed + 1UL),
    det: YoloDet::new(in_dim, num_classes, seed=seed + 2UL),
  }
}

///|
/// Predict `(cls_logits, box_preds)` for a batch of object queries.
pub fn Detr::forward(
  self : Detr,
  queries : @jax_spec.Tensor,
) -> (@jax_spec.Tensor, @jax_spec.Tensor) raise @jax_spec.Refused {
  let h = @dl_mod.Module::forward(self.query_proj, queries).relu()
  self.det.forward(h)
}

///|
/// Compute optimal minimum-cost assignment between predicted queries and ground-truth targets.
pub fn Detr::match_targets(
  _self : Detr,
  cost : Array[Array[Double]],
) -> Array[(Int32, Int32)] raise @jax_spec.Refused {
  detr_bipartite_match(cost)
}
