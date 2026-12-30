///|
/// 3D convolution layer operating on `[N, C_in, D, H, W]` tensors.
pub struct Conv3d {
  in_ch : Int32
  out_ch : Int32
  kd : Int32
  kh : Int32
  kw : Int32
  stride : Int32
  pad : Int32
  weight : @jax_spec.Tensor
}

///|
/// Build a 3D convolution from a `[out_ch, in_ch, kd, kh, kw]` kernel tensor.
pub fn Conv3d::from_weight(
  weight : @jax_spec.Tensor,
  stride~ : Int32 = 1,
  pad~ : Int32 = 0,
) -> Conv3d raise @jax_spec.Refused {
  let sh = weight.shape()
  if sh.length() != 5 || stride <= 0 || pad < 0 {
    raise @jax_spec.InvalidArgument("Conv3d::from_weight: expected 5D kernel")
  }
  {
    out_ch: sh[0],
    in_ch: sh[1],
    kd: sh[2],
    kh: sh[3],
    kw: sh[4],
    stride,
    pad,
    weight,
  }
}

///|
/// Create a 3D convolution with Kaiming-normal initialized weights.
pub fn Conv3d::new(
  in_ch : Int32,
  out_ch : Int32,
  kd : Int32,
  kh : Int32,
  kw : Int32,
  stride~ : Int32 = 1,
  pad~ : Int32 = 0,
  seed~ : UInt64 = 42UL,
) -> Conv3d raise @jax_spec.Refused {
  if in_ch <= 0 ||
    out_ch <= 0 ||
    kd <= 0 ||
    kh <= 0 ||
    kw <= 0 ||
    stride <= 0 ||
    pad < 0 {
    raise @jax_spec.InvalidArgument("Conv3d::new: invalid dimensions")
  }
  let fan_in = in_ch * kd * kh * kw
  let rng = @moonrand.seeded(Bytes::make(32, seed.to_byte())[:])
  let std = (2.0 / fan_in.to_double()).sqrt()
  let total = (out_ch * in_ch * kd * kh * kw).to_int()
  let vals : Array[Double] = Array::makei(total, fn(_i) {
    @moonrand.gauss(rng, mu=0.0, sigma=std)
  })
  let weight = @jax_spec.Tensor::from_array(vals, shape=[
    out_ch, in_ch, kd, kh, kw,
  ])
  { out_ch, in_ch, kd, kh, kw, stride, pad, weight, }
}

///|
/// Convolve a `[batch, in_ch, depth, height, width]` tensor.
pub fn Conv3d::forward_5d(
  self : Conv3d,
  x : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let sh = x.shape()
  if sh.length() != 5 || sh[1] != self.in_ch {
    raise @jax_spec.ShapeMismatch(
      "Conv3d::forward_5d: expected [N, C_in, D, H, W]",
    )
  }
  let (n, c_in, d, h, w) = (sh[0], sh[1], sh[2], sh[3], sh[4])
  let (kd, kh, kw, st, pd) = (self.kd, self.kh, self.kw, self.stride, self.pad)
  let od = (d + 2 * pd - kd) / st + 1
  let oh = (h + 2 * pd - kh) / st + 1
  let ow = (w + 2 * pd - kw) / st + 1
  let c_out = self.out_ch
  let xv = x.to_doubles()
  let kv = self.weight.to_doubles()
  let out = Array::make(n * c_out * od * oh * ow, 0.0)
  for bi = 0; bi < n; bi = bi + 1 {
    for oc = 0; oc < c_out; oc = oc + 1 {
      for oz = 0; oz < od; oz = oz + 1 {
        for oy = 0; oy < oh; oy = oy + 1 {
          for ox = 0; ox < ow; ox = ox + 1 {
            let mut acc = 0.0
            for ic = 0; ic < c_in; ic = ic + 1 {
              for kz = 0; kz < kd; kz = kz + 1 {
                let iz = oz * st - pd + kz
                if iz >= 0 && iz < d {
                  for ky = 0; ky < kh; ky = ky + 1 {
                    let iy = oy * st - pd + ky
                    if iy >= 0 && iy < h {
                      for kx = 0; kx < kw; kx = kx + 1 {
                        let ix = ox * st - pd + kx
                        if ix >= 0 && ix < w {
                          let xi = (((bi * c_in + ic) * d + iz) * h + iy) * w +
                            ix
                          let ki = (((oc * c_in + ic) * kd + kz) * kh + ky) * kw +
                            kx
                          acc = acc + xv[xi] * kv[ki]
                        }
                      }
                    }
                  }
                }
              }
            }
            let oi = (((bi * c_out + oc) * od + oz) * oh + oy) * ow + ox
            out[oi] = acc
          }
        }
      }
    }
  }
  @jax_spec.Tensor::from_array(out, shape=[n, c_out, od, oh, ow])
}

///|
/// 2D transposed convolution (fractionally-strided deconvolution) over `[N, C_in, H, W]`.
pub struct ConvTranspose2d {
  in_ch : Int32
  out_ch : Int32
  kh : Int32
  kw : Int32
  stride : Int32
  pad : Int32
  output_pad : Int32
  weight : @jax_spec.Tensor
}

///|
/// Build a 2D transposed convolution from an explicit `[in_ch, out_ch, kh, kw]` kernel.
pub fn ConvTranspose2d::from_weight(
  weight : @jax_spec.Tensor,
  stride~ : Int32 = 1,
  pad~ : Int32 = 0,
  output_pad~ : Int32 = 0,
) -> ConvTranspose2d raise @jax_spec.Refused {
  let sh = weight.shape()
  if sh.length() != 4 || stride <= 0 || pad < 0 || output_pad < 0 {
    raise @jax_spec.InvalidArgument(
      "ConvTranspose2d::from_weight: expected 4D kernel",
    )
  }
  {
    in_ch: sh[0],
    out_ch: sh[1],
    kh: sh[2],
    kw: sh[3],
    stride,
    pad,
    output_pad,
    weight,
  }
}

///|
/// Compute the 2D transposed convolution over `[N, C_in, H, W]`.
pub fn ConvTranspose2d::forward_4d(
  self : ConvTranspose2d,
  x : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let sh = x.shape()
  if sh.length() != 4 || sh[1] != self.in_ch {
    raise @jax_spec.ShapeMismatch(
      "ConvTranspose2d::forward_4d: expected [N, C_in, H, W]",
    )
  }
  let (n, c_in, h, w) = (sh[0], sh[1], sh[2], sh[3])
  let (kh, kw, st, pd, op) = (
    self.kh,
    self.kw,
    self.stride,
    self.pad,
    self.output_pad,
  )
  let oh = (h - 1) * st - 2 * pd + kh + op
  let ow = (w - 1) * st - 2 * pd + kw + op
  let c_out = self.out_ch
  let xv = x.to_doubles()
  let kv = self.weight.to_doubles()
  let out = Array::make(n * c_out * oh * ow, 0.0)
  for bi = 0; bi < n; bi = bi + 1 {
    for ic = 0; ic < c_in; ic = ic + 1 {
      for iy = 0; iy < h; iy = iy + 1 {
        for ix = 0; ix < w; ix = ix + 1 {
          let xv_val = xv[((bi * c_in + ic) * h + iy) * w + ix]
          for oc = 0; oc < c_out; oc = oc + 1 {
            for ky = 0; ky < kh; ky = ky + 1 {
              let oy = iy * st - pd + ky
              if oy >= 0 && oy < oh {
                for kx = 0; kx < kw; kx = kx + 1 {
                  let ox = ix * st - pd + kx
                  if ox >= 0 && ox < ow {
                    let oi = ((bi * c_out + oc) * oh + oy) * ow + ox
                    let ki = ((ic * c_out + oc) * kh + ky) * kw + kx
                    out[oi] = out[oi] + xv_val * kv[ki]
                  }
                }
              }
            }
          }
        }
      }
    }
  }
  @jax_spec.Tensor::from_array(out, shape=[n, c_out, oh, ow])
}
