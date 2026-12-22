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
