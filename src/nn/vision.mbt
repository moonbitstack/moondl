// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
/// Differentiable 2D spatial soft-argmax (DSNT subpixel keypoint coordinate expectation).
pub fn soft_argmax2d(
  heatmaps : @jax_spec.Tensor,
) -> (@jax_spec.Tensor, @jax_spec.Tensor) raise @jax_spec.Refused {
  let sh = heatmaps.shape()
  if sh.length() != 4 {
    raise @jax_spec.RankMismatch("soft_argmax2d expects [N, K, H, W]")
  }
  let (n, k, h, w) = (sh[0], sh[1], sh[2], sh[3])
  let flat = heatmaps.reshape([n * k, h * w])
  let probs = softmax(flat).reshape([n, k, h, w])
  let xs = Array::makei(w, i => {
    if w > 1 {
      2.0 * i.to_double() / (w - 1).to_double() - 1.0
    } else {
      0.0
    }
  })
  let ys = Array::makei(h, i => {
    if h > 1 {
      2.0 * i.to_double() / (h - 1).to_double() - 1.0
    } else {
      0.0
    }
  })
  let gx = @jax_spec.Tensor::from_array(xs, shape=[1, 1, 1, w]).broadcast_to(sh)
  let gy = @jax_spec.Tensor::from_array(ys, shape=[1, 1, h, 1]).broadcast_to(sh)
  let ex = (probs * gx).sum(axis=3).sum(axis=2)
  let ey = (probs * gy).sum(axis=3).sum(axis=2)
  (ex, ey)
}

///|
/// Differentiable 2D spatial affine warping wrapper backed by `@jax_spec.grid_sample`.
pub fn warp_affine_2d(
  input : @jax_spec.Tensor,
  theta : @jax_spec.Tensor,
  out_h : Int32,
  out_w : Int32,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let sh = input.shape()
  if sh.length() != 4 || theta.shape() != [sh[0], 2, 3] {
    raise @jax_spec.ShapeMismatch(
      "warp_affine_2d expects [N,C,H,W] and [N,2,3]",
    )
  }
  let n = sh[0]
  let grid_data = Array::make(n * out_h * out_w * 2, 0.0)
  let td = theta.to_doubles()
  for b = 0; b < n; b = b + 1 {
    let base = b * 6
    let (a00, a01, a02) = (td[base], td[base + 1], td[base + 2])
    let (a10, a11, a12) = (td[base + 3], td[base + 4], td[base + 5])
    for oh = 0; oh < out_h; oh = oh + 1 {
      let ny = if out_h > 1 {
        2.0 * oh.to_double() / (out_h - 1).to_double() - 1.0
      } else {
        0.0
      }
      for ow = 0; ow < out_w; ow = ow + 1 {
        let nx = if out_w > 1 {
          2.0 * ow.to_double() / (out_w - 1).to_double() - 1.0
        } else {
          0.0
        }
        let idx = ((b * out_h + oh) * out_w + ow) * 2
        grid_data[idx] = a00 * nx + a01 * ny + a02
        grid_data[idx + 1] = a10 * nx + a11 * ny + a12
      }
    }
  }
  let grid = @jax_spec.Tensor::from_array(grid_data, shape=[n, out_h, out_w, 2])
  @jax_spec.grid_sample(input, grid)
}

///|
/// Differentiable 2D Sobel gradient magnitude filter layer.
pub fn diff_sobel(
  x : @jax_spec.Tensor,
) -> (@jax_spec.Tensor, @jax_spec.Tensor) raise @jax_spec.Refused {
  let c = x.shape()[1]
  let kx_row = [-1.0, 0.0, 1.0, -2.0, 0.0, 2.0, -1.0, 0.0, 1.0]
  let ky_row = [-1.0, -2.0, -1.0, 0.0, 0.0, 0.0, 1.0, 2.0, 1.0]
  let wx_data = Array::make(c * 9, 0.0)
  let wy_data = Array::make(c * 9, 0.0)
  for ch = 0; ch < c; ch = ch + 1 {
    for i = 0; i < 9; i = i + 1 {
      wx_data[ch * 9 + i] = kx_row[i]
      wy_data[ch * 9 + i] = ky_row[i]
    }
  }
  let wx = @jax_spec.Tensor::from_array(wx_data, shape=[c, 1, 3, 3])
  let wy = @jax_spec.Tensor::from_array(wy_data, shape=[c, 1, 3, 3])
  let gx = @jax_spec.conv2d_general(x, wx, pad_h=1, pad_w=1, groups=c)
  let gy = @jax_spec.conv2d_general(x, wy, pad_h=1, pad_w=1, groups=c)
  (gx, gy)
}

///|
/// Differentiable 3x3 Gaussian blur layer applied depthwise per channel.
pub fn diff_gaussian(
  x : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let c = x.shape()[1]
  let k = [
    1.0 / 16.0,
    2.0 / 16.0,
    1.0 / 16.0,
    2.0 / 16.0,
    4.0 / 16.0,
    2.0 / 16.0,
    1.0 / 16.0,
    2.0 / 16.0,
    1.0 / 16.0,
  ]
  let w_data = Array::make(c * 9, 0.0)
  for ch = 0; ch < c; ch = ch + 1 {
    for i = 0; i < 9; i = i + 1 {
      w_data[ch * 9 + i] = k[i]
    }
  }
  let w = @jax_spec.Tensor::from_array(w_data, shape=[c, 1, 3, 3])
  @jax_spec.conv2d_general(x, w, pad_h=1, pad_w=1, groups=c)
}

///|
/// Differentiable soft morphological dilation approximated by sliding-window LSE pooling.
pub fn soft_dilate(
  x : @jax_spec.Tensor,
  window~ : Int32 = 3,
  stride~ : Int32 = 1,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  @jax_spec.reduce_window_1d(
    x,
    kind=@jax_spec.Max,
    window~,
    stride~,
    padding=window / 2,
  )
}
