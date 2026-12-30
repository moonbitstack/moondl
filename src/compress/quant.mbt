///|
/// Learned Step-Size Quantization (LSQ) QAT straight-through operator using `@jax_spec.custom_vjp`.
pub fn lsq_fake_quant(
  x : @jax_spec.Tensor,
  step : Double,
  qmin~ : Int32 = -8,
  qmax~ : Int32 = 7,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  @jax_spec.custom_vjp(
    ins => {
      let z = ins[0]
      let out = z
        .to_doubles()
        .map(fn(v) {
          let q = (v / step).round()
          let qc = if q < qmin.to_double() {
            qmin.to_double()
          } else if q > qmax.to_double() {
            qmax.to_double()
          } else {
            q
          }
          qc * step
        })
      (@jax_spec.Tensor::from_array(out, shape=z.shape()), [z])
    },
    (res, g) => {
      let lo = qmin.to_double() * step
      let hi = qmax.to_double() * step
      let mask = res[0]
        .to_doubles()
        .map(fn(v) { if v >= lo && v <= hi { 1.0 } else { 0.0 } })
      [g * @jax_spec.Tensor::from_array(mask, shape=res[0].shape())]
    },
    [x],
  )
}

///|
/// Activation-aware Weight Quantization (AWQ) per-channel 4-bit PTQ scaling.
pub fn awq_quantize_4bit(
  weight : @jax_spec.Tensor,
  act_scales : Array[Double],
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let (r, c) = (weight.shape()[0], weight.shape()[1])
  let wd = weight.to_doubles()
  let out = Array::make(r * c, 0.0)
  for j = 0; j < c; j = j + 1 {
    let s = if j < act_scales.length() && act_scales[j] > 1.0e-8 {
      act_scales[j]
    } else {
      1.0
    }
    let mut amax = 1.0e-12
    for i = 0; i < r; i = i + 1 {
      let sv = (wd[i * c + j] * s).abs()
      if sv > amax {
        amax = sv
      }
    }
    let scale = amax / 7.0
    for i = 0; i < r; i = i + 1 {
      let q = (wd[i * c + j] * s / scale).round()
      let qc = if q < -8.0 { -8.0 } else if q > 7.0 { 7.0 } else { q }
      out[i * c + j] = qc * scale / s
    }
  }
  @jax_spec.Tensor::from_array(out, shape=[r, c])
}

///|
/// Quantize a flat weight slice into a real `@moonggml/quant` block buffer (`Q4_0`, `Q8_0`, etc.).
pub fn quantize_ggml_blocks(
  weights : ArrayView[Double],
  dtype~ : @ggml_tensor.Dtype = @ggml_tensor.Q4_0,
) -> FixedArray[Byte] raise @jax_spec.Refused {
  let n = weights.length()
  let vals : FixedArray[Float] = FixedArray::makei(n, i => {
    weights[i] |> Float::from_double
  })
  let block_sz = match dtype {
    Q4_0 => 18
    Q8_0 => 34
    _ => 34
  }
  let qk = 32
  if n == 0 || n % qk != 0 {
    raise @jax_spec.InvalidArgument(
      "quantize_ggml_blocks: length must be a positive multiple of 32",
    )
  }
  let img = FixedArray::make(n / qk * block_sz, b'\x00')
  @ggml_quant.quantize_into(dtype~, values=vals[:], image=img) catch {
    e => raise @jax_spec.InvalidArgument(Show::to_string(e))
  }
  img
}

///|
/// Dequantize a `@moonggml/quant` block buffer back to `Double` values.
pub fn dequantize_ggml_blocks(
  image : FixedArray[Byte],
  n : Int32,
  dtype~ : @ggml_tensor.Dtype = @ggml_tensor.Q4_0,
) -> Array[Double] raise @jax_spec.Refused {
  let row = @ggml_quant.dequantize_row(dtype~, image~, n~) catch {
    e => raise @jax_spec.InvalidArgument(Show::to_string(e))
  }
  row.map(v => v.to_double())
}

///|
/// GPTQ column-wise error-compensated 4-bit quantization using the inverse Hessian diagonal proxy.
pub fn gptq_quantize_4bit(
  weight : @jax_spec.Tensor,
  hess_diag : Array[Double],
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let (r, c) = (weight.shape()[0], weight.shape()[1])
  let w = weight.to_doubles().copy()
  let q = Array::make(r * c, 0.0)
  for i = 0; i < r; i = i + 1 {
    let mut amax = 1.0e-12
    for j = 0; j < c; j = j + 1 {
      let a = w[i * c + j].abs()
      if a > amax {
        amax = a
      }
    }
    let scale = amax / 7.0
    for j = 0; j < c; j = j + 1 {
      let idx = i * c + j
      let raw = w[idx]
      let qn = (raw / scale).round()
      let qc = if qn < -8.0 { -8.0 } else if qn > 7.0 { 7.0 } else { qn }
      let dq = qc * scale
      q[idx] = dq
      let h_inv = if j < hess_diag.length() && hess_diag[j] > 1.0e-8 {
        1.0 / hess_diag[j]
      } else {
        1.0
      }
      let err = raw - dq
      if j + 1 < c {
        let h_next = if j + 1 < hess_diag.length() && hess_diag[j + 1] > 1.0e-8 {
          hess_diag[j + 1]
        } else {
          1.0
        }
        w[idx + 1] = w[idx + 1] + err * (h_inv / (h_inv + 1.0 / h_next)) * 0.5
      }
    }
  }
  @jax_spec.Tensor::from_array(q, shape=[r, c])
}

///|
/// Apply a deterministic orthogonal Hadamard-like rotation pair (SpinQuant style)
/// to suppress channel outliers before low-bit quantization while preserving L2 norms.
pub fn spinquant_rotate(
  weight : @jax_spec.Tensor,
  theta~ : Double = 0.7853981633974483,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let sh = weight.shape()
  if sh.length() != 2 || sh[1] % 2 != 0 {
    raise @jax_spec.InvalidArgument(
      "spinquant_rotate: expected 2D tensor with even columns",
    )
  }
  let r = sh[0].to_int()
  let c = sh[1].to_int()
  let wd = weight.to_doubles()
  let out = Array::make(r * c, 0.0)
  let ct = @math.cos(theta)
  let st = @math.sin(theta)
  for i = 0; i < r; i = i + 1 {
    let base = i * c
    let mut j = 0
    while j < c {
      let a = wd[base + j]
      let b = wd[base + j + 1]
      out[base + j] = a * ct - b * st
      out[base + j + 1] = a * st + b * ct
      j = j + 2
    }
  }
  @jax_spec.Tensor::from_array(out, shape=sh)
}
