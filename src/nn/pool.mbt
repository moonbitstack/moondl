///|
/// 2D max pooling over `[N, C, H, W]` tensors.
pub fn max_pool_2d(
  x : @jax_spec.Tensor,
  kernel~ : Int32 = 2,
  stride~ : Int32 = 2,
  pad~ : Int32 = 0,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let sh = x.shape()
  if sh.length() != 4 || kernel <= 0 || stride <= 0 || pad < 0 {
    raise @jax_spec.InvalidArgument("max_pool_2d: expected [N, C, H, W]")
  }
  let (n, c, h, w) = (sh[0], sh[1], sh[2], sh[3])
  let oh = (h + 2 * pad - kernel) / stride + 1
  let ow = (w + 2 * pad - kernel) / stride + 1
  let xv = x.to_doubles()
  let out = Array::make(n * c * oh * ow, 0.0)
  for bi = 0; bi < n; bi = bi + 1 {
    for ci = 0; ci < c; ci = ci + 1 {
      for oy = 0; oy < oh; oy = oy + 1 {
        for ox = 0; ox < ow; ox = ox + 1 {
          let mut best = -1.0e308
          let mut any = false
          for ky = 0; ky < kernel; ky = ky + 1 {
            let iy = oy * stride - pad + ky
            if iy >= 0 && iy < h {
              for kx = 0; kx < kernel; kx = kx + 1 {
                let ix = ox * stride - pad + kx
                if ix >= 0 && ix < w {
                  let v = xv[((bi * c + ci) * h + iy) * w + ix]
                  if !any || v > best {
                    best = v
                    any = true
                  }
                }
              }
            }
          }
          out[((bi * c + ci) * oh + oy) * ow + ox] = if any {
            best
          } else {
            0.0
          }
        }
      }
    }
  }
  @jax_spec.Tensor::from_array(out, shape=[n, c, oh, ow])
}

///|
/// 2D average pooling over `[N, C, H, W]` tensors.
pub fn avg_pool_2d(
  x : @jax_spec.Tensor,
  kernel~ : Int32 = 2,
  stride~ : Int32 = 2,
  pad~ : Int32 = 0,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let sh = x.shape()
  if sh.length() != 4 || kernel <= 0 || stride <= 0 || pad < 0 {
    raise @jax_spec.InvalidArgument("avg_pool_2d: expected [N, C, H, W]")
  }
  let (n, c, h, w) = (sh[0], sh[1], sh[2], sh[3])
  let oh = (h + 2 * pad - kernel) / stride + 1
  let ow = (w + 2 * pad - kernel) / stride + 1
  let xv = x.to_doubles()
  let out = Array::make(n * c * oh * ow, 0.0)
  for bi = 0; bi < n; bi = bi + 1 {
    for ci = 0; ci < c; ci = ci + 1 {
      for oy = 0; oy < oh; oy = oy + 1 {
        for ox = 0; ox < ow; ox = ox + 1 {
          let mut acc = 0.0
          let mut cnt = 0
          for ky = 0; ky < kernel; ky = ky + 1 {
            let iy = oy * stride - pad + ky
            if iy >= 0 && iy < h {
              for kx = 0; kx < kernel; kx = kx + 1 {
                let ix = ox * stride - pad + kx
                if ix >= 0 && ix < w {
                  acc = acc + xv[((bi * c + ci) * h + iy) * w + ix]
                  cnt = cnt + 1
                }
              }
            }
          }
          out[((bi * c + ci) * oh + oy) * ow + ox] = if cnt > 0 {
            acc / cnt.to_double()
          } else {
            0.0
          }
        }
      }
    }
  }
  @jax_spec.Tensor::from_array(out, shape=[n, c, oh, ow])
}

///|
/// Adaptive 1D average pooling reducing `[N, C, L]` to `[N, C, out_len]`.
pub fn adaptive_avg_pool_1d(
  x : @jax_spec.Tensor,
  out_len : Int32,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let sh = x.shape()
  if sh.length() != 3 || out_len <= 0 {
    raise @jax_spec.InvalidArgument(
      "adaptive_avg_pool_1d: expected [N, C, L] and out_len > 0",
    )
  }
  let (n, c, l) = (sh[0], sh[1], sh[2])
  let xv = x.to_doubles()
  let out = Array::make(n * c * out_len, 0.0)
  for bi = 0; bi < n; bi = bi + 1 {
    for ci = 0; ci < c; ci = ci + 1 {
      for ol = 0; ol < out_len; ol = ol + 1 {
        let start = ol * l / out_len
        let end = ((ol + 1) * l + out_len - 1) / out_len
        let mut acc = 0.0
        for il = start; il < end; il = il + 1 {
          acc = acc + xv[(bi * c + ci) * l + il]
        }
        out[(bi * c + ci) * out_len + ol] = acc / (end - start).to_double()
      }
    }
  }
  @jax_spec.Tensor::from_array(out, shape=[n, c, out_len])
}

///|
/// Adaptive 2D average pooling reducing `[N, C, H, W]` to `[N, C, out_h, out_w]`.
pub fn adaptive_avg_pool_2d(
  x : @jax_spec.Tensor,
  out_h : Int32,
  out_w : Int32,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let sh = x.shape()
  if sh.length() != 4 || out_h <= 0 || out_w <= 0 {
    raise @jax_spec.InvalidArgument(
      "adaptive_avg_pool_2d: expected [N, C, H, W] and positive output size",
    )
  }
  let (n, c, h, w) = (sh[0], sh[1], sh[2], sh[3])
  let xv = x.to_doubles()
  let out = Array::make(n * c * out_h * out_w, 0.0)
  for bi = 0; bi < n; bi = bi + 1 {
    for ci = 0; ci < c; ci = ci + 1 {
      for oy = 0; oy < out_h; oy = oy + 1 {
        let ys = oy * h / out_h
        let ye = ((oy + 1) * h + out_h - 1) / out_h
        for ox = 0; ox < out_w; ox = ox + 1 {
          let xs = ox * w / out_w
          let xe = ((ox + 1) * w + out_w - 1) / out_w
          let mut acc = 0.0
          for iy = ys; iy < ye; iy = iy + 1 {
            for ix = xs; ix < xe; ix = ix + 1 {
              acc = acc + xv[((bi * c + ci) * h + iy) * w + ix]
            }
          }
          let area = ((ye - ys) * (xe - xs)).to_double()
          out[((bi * c + ci) * out_h + oy) * out_w + ox] = acc / area
        }
      }
    }
  }
  @jax_spec.Tensor::from_array(out, shape=[n, c, out_h, out_w])
}

///|
/// Rearrange `[N, C*r*r, H, W]` into `[N, C, H*r, W*r]` (sub-pixel upsampling).
pub fn pixel_shuffle(
  x : @jax_spec.Tensor,
  r : Int32,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let sh = x.shape()
  if sh.length() != 4 || r <= 0 || sh[1] % (r * r) != 0 {
    raise @jax_spec.ShapeMismatch(
      "pixel_shuffle: expected [N, C*r*r, H, W] with r > 0",
    )
  }
  let (n, c_in, h, w) = (sh[0], sh[1], sh[2], sh[3])
  let c = c_in / (r * r)
  let (oh, ow) = (h * r, w * r)
  let xv = x.to_doubles()
  let out = Array::make(n * c * oh * ow, 0.0)
  for bi = 0; bi < n; bi = bi + 1 {
    for ci = 0; ci < c; ci = ci + 1 {
      for ry = 0; ry < r; ry = ry + 1 {
        for rx = 0; rx < r; rx = rx + 1 {
          let ic = (ci * r + ry) * r + rx
          for iy = 0; iy < h; iy = iy + 1 {
            for ix = 0; ix < w; ix = ix + 1 {
              let v = xv[((bi * c_in + ic) * h + iy) * w + ix]
              let oy = iy * r + ry
              let ox = ix * r + rx
              out[((bi * c + ci) * oh + oy) * ow + ox] = v
            }
          }
        }
      }
    }
  }
  @jax_spec.Tensor::from_array(out, shape=[n, c, oh, ow])
}

///|
/// Inverse of `pixel_shuffle`: rearrange `[N, C, H*r, W*r]` into `[N, C*r*r, H, W]`.
pub fn pixel_unshuffle(
  x : @jax_spec.Tensor,
  r : Int32,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let sh = x.shape()
  if sh.length() != 4 || r <= 0 || sh[2] % r != 0 || sh[3] % r != 0 {
    raise @jax_spec.ShapeMismatch(
      "pixel_unshuffle: expected [N, C, H*r, W*r] with r > 0",
    )
  }
  let (n, c, h, w) = (sh[0], sh[1], sh[2], sh[3])
  let (oh, ow, oc) = (h / r, w / r, c * r * r)
  let xv = x.to_doubles()
  let out = Array::make(n * oc * oh * ow, 0.0)
  for bi = 0; bi < n; bi = bi + 1 {
    for ci = 0; ci < c; ci = ci + 1 {
      for ry = 0; ry < r; ry = ry + 1 {
        for rx = 0; rx < r; rx = rx + 1 {
          let o_c = (ci * r + ry) * r + rx
          for oy = 0; oy < oh; oy = oy + 1 {
            for ox = 0; ox < ow; ox = ox + 1 {
              let iy = oy * r + ry
              let ix = ox * r + rx
              out[((bi * oc + o_c) * oh + oy) * ow + ox] = xv[(
                  (bi * c + ci) * h + iy
                ) *
                w +
                ix]
            }
          }
        }
      }
    }
  }
  @jax_spec.Tensor::from_array(out, shape=[n, oc, oh, ow])
}

///|
/// Spatial Pyramid Pooling Fast (`SPPF`): concatenates input and 3 cascaded max-pools along channels.
pub fn sppf(
  x : @jax_spec.Tensor,
  kernel~ : Int32 = 5,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let pad = kernel / 2
  let y1 = max_pool_2d(x, kernel~, stride=1, pad~)
  let y2 = max_pool_2d(y1, kernel~, stride=1, pad~)
  let y3 = max_pool_2d(y2, kernel~, stride=1, pad~)
  let sh = x.shape()
  let (n, c, h, w) = (sh[0], sh[1], sh[2], sh[3])
  let parts = [
    x.to_doubles(),
    y1.to_doubles(),
    y2.to_doubles(),
    y3.to_doubles(),
  ]
  let out = Array::make(n * 4 * c * h * w, 0.0)
  let plane = c * h * w
  for bi = 0; bi < n; bi = bi + 1 {
    for p = 0; p < 4; p = p + 1 {
      let src = parts[p]
      for idx = 0; idx < plane; idx = idx + 1 {
        out[bi * 4 * plane + p * plane + idx] = src[bi * plane + idx]
      }
    }
  }
  @jax_spec.Tensor::from_array(out, shape=[n, c * 4, h, w])
}

///|
/// Bilinear RoI-Align pooling extracting `[num_rois, C, out_h, out_w]` from `[N, C, H, W]`.
/// Each box is `[batch_idx, x1, y1, x2, y2]` in input feature coordinates.
pub fn roi_align(
  feat : @jax_spec.Tensor,
  boxes : Array[Array[Double]],
  out_h : Int32,
  out_w : Int32,
  spatial_scale~ : Double = 1.0,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let sh = feat.shape()
  if sh.length() != 4 || out_h <= 0 || out_w <= 0 {
    raise @jax_spec.InvalidArgument(
      "roi_align: expected [N, C, H, W] and positive output size",
    )
  }
  let (n, c, h, w) = (sh[0], sh[1], sh[2], sh[3])
  let num_rois = boxes.length()
  let fv = feat.to_doubles()
  let out = Array::make(num_rois * c * out_h * out_w, 0.0)
  for r = 0; r < num_rois; r = r + 1 {
    let b = boxes[r]
    let bi = b[0].to_int()
    if bi < 0 || bi >= n || b.length() < 5 {
      raise @jax_spec.InvalidArgument("roi_align: invalid box entry")
    }
    let x1 = b[1] * spatial_scale
    let y1 = b[2] * spatial_scale
    let x2 = b[3] * spatial_scale
    let y2 = b[4] * spatial_scale
    let bw = (x2 - x1).max(1.0)
    let bh = (y2 - y1).max(1.0)
    for ci = 0; ci < c; ci = ci + 1 {
      let base = (bi * c + ci) * h * w
      for oy = 0; oy < out_h; oy = oy + 1 {
        let cy = y1 + (oy.to_double() + 0.5) * bh / out_h.to_double()
        let y0 = cy.floor().to_int().max(0).min(h - 1)
        let y1i = (y0 + 1).min(h - 1)
        let ly = (cy - y0.to_double()).max(0.0).min(1.0)
        for ox = 0; ox < out_w; ox = ox + 1 {
          let cx = x1 + (ox.to_double() + 0.5) * bw / out_w.to_double()
          let x0 = cx.floor().to_int().max(0).min(w - 1)
          let x1i = (x0 + 1).min(w - 1)
          let lx = (cx - x0.to_double()).max(0.0).min(1.0)
          let v00 = fv[base + y0 * w + x0]
          let v01 = fv[base + y0 * w + x1i]
          let v10 = fv[base + y1i * w + x0]
          let v11 = fv[base + y1i * w + x1i]
          let val = v00 * (1.0 - ly) * (1.0 - lx) +
            v01 * (1.0 - ly) * lx +
            v10 * ly * (1.0 - lx) +
            v11 * ly * lx
          out[((r * c + ci) * out_h + oy) * out_w + ox] = val
        }
      }
    }
  }
  @jax_spec.Tensor::from_array(out, shape=[num_rois, c, out_h, out_w])
}
