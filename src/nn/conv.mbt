///|
/// 2D convolution layer with square kernels, stride and padding.
pub struct Conv2d {
  in_ch : Int32
  out_ch : Int32
  kh : Int32
  kw : Int32
  stride : Int32
  pad : Int32
  weight : @jax_spec.Tensor
}

///|
/// Build a 2D convolution from a `[out_ch, in_ch, kh, kw]` kernel tensor.
pub fn Conv2d::from_weight(
  weight : @jax_spec.Tensor,
  stride~ : Int32 = 1,
  pad~ : Int32 = 0,
) -> Conv2d {
  let sh = weight.shape()
  { out_ch: sh[0], in_ch: sh[1], kh: sh[2], kw: sh[3], stride, pad, weight, }
}

///|
/// Create a 2D convolution with the given kernel size, stride and padding.
pub fn Conv2d::new(
  in_ch : Int32,
  out_ch : Int32,
  kh : Int32,
  kw : Int32,
  stride~ : Int32 = 1,
  pad~ : Int32 = 0,
  seed~ : UInt64 = 42UL,
) -> Conv2d raise @jax_spec.Refused {
  if in_ch <= 0 || out_ch <= 0 || kh <= 0 || kw <= 0 || stride <= 0 || pad < 0 {
    raise @jax_spec.InvalidArgument("Conv2d::new: invalid dimensions")
  }
  let fan_in = in_ch * kh * kw
  let rng = @moonrand.seeded(Bytes::make(32, seed.to_byte())[:])
  let std = (2.0 / fan_in.to_double()).sqrt()
  let total = (out_ch * in_ch * kh * kw).to_int()
  let vals : Array[Double] = []
  for _i = 0; _i < total; _i = _i + 1 {
    vals.push(@moonrand.gauss(rng, mu=0.0, sigma=std))
  }
  let weight = @jax_spec.Tensor::from_array(vals, shape=[out_ch, in_ch, kh, kw])
  { out_ch, in_ch, kh, kw, stride, pad, weight, }
}

///|
/// Convolve a `[batch, in_ch, height, width]` tensor.
pub fn Conv2d::forward_4d(
  self : Conv2d,
  x : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let sh = x.shape()
  let n = sh[0].to_int()
  let c_in = sh[1].to_int()
  let h = sh[2].to_int()
  let w = sh[3].to_int()
  let kh = self.kh.to_int()
  let kw = self.kw.to_int()
  let st = self.stride.to_int()
  let pd = self.pad.to_int()
  let oh = (h + 2 * pd - kh) / st + 1
  let ow = (w + 2 * pd - kw) / st + 1
  let c_out = self.out_ch.to_int()
  let xv = x.to_doubles()
  let kv = self.weight.to_doubles()
  let out = Array::make(n * c_out * oh * ow, 0.0)
  for bi = 0; bi < n; bi = bi + 1 {
    for oc = 0; oc < c_out; oc = oc + 1 {
      for oy = 0; oy < oh; oy = oy + 1 {
        for ox = 0; ox < ow; ox = ox + 1 {
          let mut acc = 0.0
          for ic = 0; ic < c_in; ic = ic + 1 {
            for ky = 0; ky < kh; ky = ky + 1 {
              let iy = oy * st - pd + ky
              if iy >= 0 && iy < h {
                for kx = 0; kx < kw; kx = kx + 1 {
                  let ix = ox * st - pd + kx
                  if ix >= 0 && ix < w {
                    let x_idx = ((bi * c_in + ic) * h + iy) * w + ix
                    let k_idx = ((oc * c_in + ic) * kh + ky) * kw + kx
                    acc = acc + xv[x_idx] * kv[k_idx]
                  }
                }
              }
            }
          }
          out[((bi * c_out + oc) * oh + oy) * ow + ox] = acc
        }
      }
    }
  }
  @jax_spec.Tensor::from_array(out, shape=[n, c_out, oh, ow])
}

///|
/// 1D convolution layer operating on `[N, C_in, L]` tensors.
pub struct Conv1d {
  in_ch : Int32
  out_ch : Int32
  kernel_size : Int32
  stride : Int32
  pad : Int32
  weight : @jax_spec.Tensor
  bias : @jax_spec.Tensor?
}

///|
/// Create a 1D convolution with the given kernel size, stride and padding.
pub fn Conv1d::new(
  in_ch : Int32,
  out_ch : Int32,
  kernel_size : Int32,
  stride~ : Int32 = 1,
  pad~ : Int32 = 0,
  bias~ : Bool = true,
  seed~ : UInt64 = 42UL,
) -> Conv1d raise @jax_spec.Refused {
  if in_ch <= 0 || out_ch <= 0 || kernel_size <= 0 || stride <= 0 || pad < 0 {
    raise @jax_spec.InvalidArgument("Conv1d::new: invalid dimensions")
  }
  let fan_in = in_ch * kernel_size
  let rng = @moonrand.seeded(Bytes::make(32, seed.to_byte())[:])
  let std = (2.0 / fan_in.to_double()).sqrt()
  let total = (out_ch * in_ch * kernel_size).to_int()
  let vals : Array[Double] = []
  for _i = 0; _i < total; _i = _i + 1 {
    vals.push(@moonrand.gauss(rng, mu=0.0, sigma=std))
  }
  let weight = @jax_spec.Tensor::from_array(vals, shape=[
    out_ch, in_ch, kernel_size,
  ])
  let b : @jax_spec.Tensor? = if bias {
    Some(@jax_spec.Tensor::zeros([out_ch]))
  } else {
    None
  }
  { in_ch, out_ch, kernel_size, stride, pad, weight, bias: b, }
}

///|
/// Build a 1D convolution from an explicit `[out_ch, in_ch, kernel]` weight tensor.
pub fn Conv1d::from_weight(
  weight : @jax_spec.Tensor,
  bias? : @jax_spec.Tensor,
  stride~ : Int32 = 1,
  pad~ : Int32 = 0,
) -> Conv1d raise @jax_spec.Refused {
  let sh = weight.shape()
  if sh.length() != 3 || stride <= 0 || pad < 0 {
    raise @jax_spec.InvalidArgument("Conv1d::from_weight: expected 3D kernel")
  }
  {
    out_ch: sh[0],
    in_ch: sh[1],
    kernel_size: sh[2],
    stride,
    pad,
    weight,
    bias,
  }
}

///|
/// Convolve a `[batch, in_ch, length]` tensor.
pub fn Conv1d::forward_3d(
  self : Conv1d,
  x : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let sh = x.shape()
  if sh.length() != 3 || sh[1] != self.in_ch {
    raise @jax_spec.ShapeMismatch("Conv1d::forward_3d: expected [N, C_in, L]")
  }
  let n = sh[0].to_int()
  let c_in = sh[1].to_int()
  let l_in = sh[2].to_int()
  let k = self.kernel_size.to_int()
  let st = self.stride.to_int()
  let pd = self.pad.to_int()
  if l_in + 2 * pd < k {
    raise @jax_spec.ShapeMismatch(
      "Conv1d::forward_3d: input shorter than kernel",
    )
  }
  let l_out = (l_in + 2 * pd - k) / st + 1
  let c_out = self.out_ch.to_int()
  let xv = x.to_doubles()
  let kv = self.weight.to_doubles()
  let bv : Array[Double]? = match self.bias {
    Some(b) => Some(b.to_doubles())
    None => None
  }
  let out = Array::make(n * c_out * l_out, 0.0)
  for bi = 0; bi < n; bi = bi + 1 {
    for oc = 0; oc < c_out; oc = oc + 1 {
      let bias_v = match bv {
        Some(arr) => arr[oc]
        None => 0.0
      }
      for ol = 0; ol < l_out; ol = ol + 1 {
        let mut acc = bias_v
        for ic = 0; ic < c_in; ic = ic + 1 {
          for ki = 0; ki < k; ki = ki + 1 {
            let il = ol * st - pd + ki
            if il >= 0 && il < l_in {
              let x_idx = (bi * c_in + ic) * l_in + il
              let k_idx = (oc * c_in + ic) * k + ki
              acc = acc + xv[x_idx] * kv[k_idx]
            }
          }
        }
        out[(bi * c_out + oc) * l_out + ol] = acc
      }
    }
  }
  @jax_spec.Tensor::from_array(out, shape=[n, c_out, l_out])
}

///|
/// Depthwise separable 2D convolution (`dw` per-channel spatial + `pw` 1x1 pointwise).
pub struct DwConv2d {
  in_ch : Int32
  out_ch : Int32
  kernel_size : Int32
  stride : Int32
  pad : Int32
  dw_weight : @jax_spec.Tensor
  pw_weight : @jax_spec.Tensor
}

///|
/// Create a depthwise separable 2D convolution layer.
pub fn DwConv2d::new(
  in_ch : Int32,
  out_ch : Int32,
  kernel_size : Int32,
  stride~ : Int32 = 1,
  pad~ : Int32 = 0,
  seed~ : UInt64 = 42UL,
) -> DwConv2d raise @jax_spec.Refused {
  if in_ch <= 0 || out_ch <= 0 || kernel_size <= 0 || stride <= 0 || pad < 0 {
    raise @jax_spec.InvalidArgument("DwConv2d::new: invalid dimensions")
  }
  let rng = @moonrand.seeded(Bytes::make(32, seed.to_byte())[:])
  let dw_std = (2.0 / (kernel_size * kernel_size).to_double()).sqrt()
  let dw_vals = Array::makei(in_ch * kernel_size * kernel_size, fn(_i) {
    @moonrand.gauss(rng, mu=0.0, sigma=dw_std)
  })
  let pw_std = (2.0 / in_ch.to_double()).sqrt()
  let pw_vals = Array::makei(out_ch * in_ch, fn(_i) {
    @moonrand.gauss(rng, mu=0.0, sigma=pw_std)
  })
  {
    in_ch,
    out_ch,
    kernel_size,
    stride,
    pad,
    dw_weight: @jax_spec.Tensor::from_array(dw_vals, shape=[
      in_ch, 1, kernel_size, kernel_size,
    ]),
    pw_weight: @jax_spec.Tensor::from_array(pw_vals, shape=[out_ch, in_ch, 1, 1]),
  }
}

///|
/// Apply depthwise spatial convolution followed by 1x1 pointwise mixing on `[N, C, H, W]`.
pub fn DwConv2d::forward_4d(
  self : DwConv2d,
  x : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let sh = x.shape()
  if sh.length() != 4 || sh[1] != self.in_ch {
    raise @jax_spec.ShapeMismatch(
      "DwConv2d::forward_4d: expected [N, C_in, H, W]",
    )
  }
  let (n, c_in, h, w) = (sh[0], sh[1], sh[2], sh[3])
  let (k, st, pd) = (self.kernel_size, self.stride, self.pad)
  let oh = (h + 2 * pd - k) / st + 1
  let ow = (w + 2 * pd - k) / st + 1
  let xv = x.to_doubles()
  let dw = self.dw_weight.to_doubles()
  let mid = Array::make(n * c_in * oh * ow, 0.0)
  for bi = 0; bi < n; bi = bi + 1 {
    for c = 0; c < c_in; c = c + 1 {
      for oy = 0; oy < oh; oy = oy + 1 {
        for ox = 0; ox < ow; ox = ox + 1 {
          let mut acc = 0.0
          for ky = 0; ky < k; ky = ky + 1 {
            let iy = oy * st - pd + ky
            if iy >= 0 && iy < h {
              for kx = 0; kx < k; kx = kx + 1 {
                let ix = ox * st - pd + kx
                if ix >= 0 && ix < w {
                  acc = acc +
                    xv[((bi * c_in + c) * h + iy) * w + ix] *
                    dw[(c * k + ky) * k + kx]
                }
              }
            }
          }
          mid[((bi * c_in + c) * oh + oy) * ow + ox] = acc
        }
      }
    }
  }
  let pw = self.pw_weight.to_doubles()
  let c_out = self.out_ch
  let out = Array::make(n * c_out * oh * ow, 0.0)
  for bi = 0; bi < n; bi = bi + 1 {
    for oc = 0; oc < c_out; oc = oc + 1 {
      for p = 0; p < oh * ow; p = p + 1 {
        let mut acc = 0.0
        for ic = 0; ic < c_in; ic = ic + 1 {
          acc = acc + mid[(bi * c_in + ic) * oh * ow + p] * pw[oc * c_in + ic]
        }
        out[(bi * c_out + oc) * oh * ow + p] = acc
      }
    }
  }
  @jax_spec.Tensor::from_array(out, shape=[n, c_out, oh, ow])
}
