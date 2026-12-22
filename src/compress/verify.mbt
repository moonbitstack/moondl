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
/// Magnitude-based unstructured pruning zeroing entries below threshold.
pub fn magnitude_prune(
  x : @jax_spec.Tensor,
  threshold~ : Double,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let d = x
    .to_doubles()
    .map(fn(v) { if v.abs() < threshold { 0.0 } else { v } })
  @jax_spec.Tensor::from_array(d, shape=x.shape())
}

///|
/// Activation-weighted Wanda pruning (`|W_ij| * |a_j|`).
pub fn wanda_prune(
  weight : @jax_spec.Tensor,
  act_norms : Array[Double],
  threshold~ : Double,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let (r, c) = (weight.shape()[0], weight.shape()[1])
  let wd = weight.to_doubles()
  let out = Array::makei(r * c, fn(idx) {
    let j = idx % c
    let an = if j < act_norms.length() { act_norms[j].abs() } else { 1.0 }
    if wd[idx].abs() * an < threshold {
      0.0
    } else {
      wd[idx]
    }
  })
  @jax_spec.Tensor::from_array(out, shape=[r, c])
}

///|
/// Semi-structured 2:4 sparsity pruning keeping at most 2 largest-magnitude elements per 4-element block.
pub fn prune_2_4(
  x : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let d = x.to_doubles().copy()
  let mut b = 0
  while b + 4 <= d.length() {
    let order = [b, b + 1, b + 2, b + 3]
    order.sort_by(fn(i, j) {
      let ai = d[i].abs()
      let aj = d[j].abs()
      if aj < ai {
        -1
      } else if aj > ai {
        1
      } else {
        0
      }
    })
    d[order[2]] = 0.0
    d[order[3]] = 0.0
    b = b + 4
  }
  @jax_spec.Tensor::from_array(d, shape=x.shape())
}

///|
/// Knowledge distillation KL loss with temperature scaling `T^2 * KL(softmax(t/T) || softmax(s/T))`.
pub fn distill_kl_loss(
  student_logits : @jax_spec.Tensor,
  teacher_logits : @jax_spec.Tensor,
  temperature~ : Double = 2.0,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let inv_t = @jax_spec.Tensor::scalar(1.0 / temperature)
  let t_logp = @jax_spec.logsumexp(
    teacher_logits * inv_t,
    axis=teacher_logits.ndim() - 1,
  )
  let s_logp = @jax_spec.logsumexp(
    student_logits * inv_t,
    axis=student_logits.ndim() - 1,
  )
  let t_p = (teacher_logits * inv_t -
  t_logp.reshape([teacher_logits.shape()[0], 1])).exp()
  let s_lp = student_logits * inv_t -
    s_logp.reshape([student_logits.shape()[0], 1])
  let t_lp = teacher_logits * inv_t -
    t_logp.reshape([teacher_logits.shape()[0], 1])
  (t_p * (t_lp - s_lp)).sum() *
  @jax_spec.Tensor::scalar(
    temperature * temperature / teacher_logits.shape()[0].to_double(),
  )
}

///|
/// Linear interpolation weight merge `(1 - t) * a + t * b`.
pub fn linear_merge(
  a : @jax_spec.Tensor,
  b : @jax_spec.Tensor,
  t~ : Double = 0.5,
) -> @jax_spec.Tensor {
  a * @jax_spec.Tensor::scalar(1.0 - t) + b * @jax_spec.Tensor::scalar(t)
}

///|
/// Spherical linear interpolation (SLERP) weight merge preserving hypersphere norms.
pub fn slerp_merge(
  a : @jax_spec.Tensor,
  b : @jax_spec.Tensor,
  t~ : Double = 0.5,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let ad = a.to_doubles()
  let bd = b.to_doubles()
  let mut na = 0.0
  let mut nb = 0.0
  let mut dot = 0.0
  for i = 0; i < ad.length(); i = i + 1 {
    na = na + ad[i] * ad[i]
    nb = nb + bd[i] * bd[i]
    dot = dot + ad[i] * bd[i]
  }
  na = na.sqrt()
  nb = nb.sqrt()
  if na < 1.0e-12 || nb < 1.0e-12 {
    return linear_merge(a, b, t~)
  }
  let mut cos_v = dot / (na * nb)
  if cos_v > 1.0 {
    cos_v = 1.0
  }
  if cos_v < -1.0 {
    cos_v = -1.0
  }
  let omega = @math.acos(cos_v)
  let sin_o = @math.sin(omega)
  if sin_o.abs() < 1.0e-6 {
    return linear_merge(a, b, t~)
  }
  let wa = @math.sin((1.0 - t) * omega) / sin_o
  let wb = @math.sin(t * omega) / sin_o
  let out = Array::makei(ad.length(), fn(i) { wa * ad[i] + wb * bd[i] })
  @jax_spec.Tensor::from_array(out, shape=a.shape())
}

///|
/// Task arithmetic merge `base + sum_i scale * (task_i - base)`.
pub fn task_arithmetic(
  base : @jax_spec.Tensor,
  tasks : Array[@jax_spec.Tensor],
  scale~ : Double = 1.0,
) -> @jax_spec.Tensor {
  let mut acc = base
  let s = @jax_spec.Tensor::scalar(scale)
  for t in tasks {
    acc = acc + (t - base) * s
  }
  acc
}

///|
/// TIES sign-consensus merge resolving conflicting parameter delta signs before averaging.
pub fn ties_merge(
  base : @jax_spec.Tensor,
  tasks : Array[@jax_spec.Tensor],
  density~ : Double = 0.0,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let bd = base.to_doubles()
  let n = bd.length()
  let tds = tasks.map(fn(t) { t.to_doubles() catch { _ => [] } })
  let out = bd.copy()
  for i = 0; i < n; i = i + 1 {
    let mut sum_s = 0.0
    for td in tds {
      let delta = td[i] - bd[i]
      if delta.abs() >= density {
        sum_s = sum_s + delta
      }
    }
    let maj = if sum_s >= 0.0 { 1.0 } else { -1.0 }
    let mut acc = 0.0
    let mut cnt = 0.0
    for td in tds {
      let delta = td[i] - bd[i]
      if delta.abs() >= density && delta * maj >= 0.0 {
        acc = acc + delta
        cnt = cnt + 1.0
      }
    }
    if cnt > 0.0 {
      out[i] = bd[i] + acc / cnt
    }
  }
  @jax_spec.Tensor::from_array(out, shape=base.shape())
}

///|
/// DARE random-drop and rescale delta merge.
pub fn dare_merge(
  base : @jax_spec.Tensor,
  task : @jax_spec.Tensor,
  drop_rate~ : Double = 0.2,
  seed~ : UInt64 = 42UL,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let bd = base.to_doubles()
  let td = task.to_doubles()
  let sb = Bytes::makei(8, fn(i) { ((seed >> (i * 8)) & 0xFFUL).to_byte() })
  let rng = @moonrand.seeded(sb)
  let scale = 1.0 / (1.0 - drop_rate)
  let out = Array::makei(bd.length(), fn(i) {
    if @moonrand.random(rng) < drop_rate {
      bd[i]
    } else {
      bd[i] + (td[i] - bd[i]) * scale
    }
  })
  @jax_spec.Tensor::from_array(out, shape=base.shape())
}

///|
/// Interval Bound Propagation (IBP) robustness certificate reusing `@moonopt/form.propagate_linear_interval`.
/// Returns `true` iff `y_target` strictly dominates `y_other` across the entire L-inf ball around `x`.
pub fn verify_linear_ibp_robustness(
  w_target : Array[Double],
  b_target : Double,
  w_other : Array[Double],
  b_other : Double,
  x : Array[Double],
  eps~ : Double,
) -> Bool {
  let diff_w = Array::makei(w_target.length(), fn(i) {
    w_target[i] - w_other[i]
  })
  let ivs = x.map(fn(v) { @iv.Iv::new(v - eps, v + eps) })
  let margin = @opt_form.propagate_linear_interval(
    diff_w[:],
    b_target - b_other,
    ivs,
  )
  margin.lo > 0.0
}

///|
/// Exact MILP robustness verification for a single ReLU neuron reusing `@moonopt/form.add_relu_piecewise`.
pub fn verify_relu_unit_lower_bound(
  weight : Double,
  bias : Double,
  x_lo : Double,
  x_hi : Double,
) -> Double {
  let m = @opt_spec.OptModel::new(sense=Minimize)
  let x = m.add_var("x", x_lo, x_hi)
  let z = m.add_var("z", -1.0e6, 1.0e6)
  let y = m.add_var("y", 0.0, 1.0e6)
  let b = m.add_var("b", 0.0, 1.0, kind=Binary)
  m.add_constraint("lin", [(z, 1.0), (x, -weight)], Eq, bias)
  let zlo = if weight * x_lo + bias < weight * x_hi + bias {
    weight * x_lo + bias
  } else {
    weight * x_hi + bias
  }
  let zhi = if weight * x_lo + bias > weight * x_hi + bias {
    weight * x_lo + bias
  } else {
    weight * x_hi + bias
  }
  @opt_form.add_relu_piecewise(m, z, y, b, zlo, zhi)
  m.set_obj_coeff(y, 1.0)
  @opt_mip.solve_mip(m).objective
}

///|
/// Emit zero-dependency pure MoonBit inference code for a linear layer `(weight, bias)`.
pub fn to_moonbit_source(
  fn_name : String,
  weight : Array[Array[Double]],
  bias : Array[Double],
) -> String {
  let sb = StringBuilder()
  sb.write_string(
    "pub fn \{fn_name}(x : ArrayView[Double]) -> Array[Double] {\n",
  )
  sb.write_string("  [\n")
  for o = 0; o < weight.length(); o = o + 1 {
    sb.write_string("    \{bias[o]}")
    for i = 0; i < weight[o].length(); i = i + 1 {
      sb.write_string(" + x[\{i}] * (\{weight[o][i]})")
    }
    sb.write_string(",\n")
  }
  sb.write_string("  ]\n}\n")
  sb.to_string()
}

///|
/// Placeholder helper exposing `StateDict` param count summary for compression pipelines.
pub fn compression_param_count(sd : @dl_mod.StateDict) -> Int32 {
  sd.param_count()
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
/// Compute CROWN linear lower/upper bound relaxation `(lo, hi)` through a ReLU unit `y = relu(z)` for `z in [l, u]`.
pub fn crown_relu_bounds(
  l : Double,
  u : Double,
) -> ((Double, Double), (Double, Double)) {
  if u <= 0.0 {
    ((0.0, 0.0), (0.0, 0.0))
  } else if l >= 0.0 {
    ((1.0, 0.0), (1.0, 0.0))
  } else {
    let slope_u = u / (u - l)
    let bias_u = -l * slope_u
    let slope_l = if u > -l { 1.0 } else { 0.0 }
    ((slope_l, 0.0), (slope_u, bias_u))
  }
}

///|
/// Emit zero-dependency pure MoonBit inference code for a multi-layer ReLU MLP.
pub fn compile_aot_mlp(
  fn_name : String,
  layers : Array[(Array[Array[Double]], Array[Double])],
) -> String {
  let sb = StringBuilder()
  sb.write_string(
    "pub fn \{fn_name}(x : ArrayView[Double]) -> Array[Double] {\n",
  )
  sb.write_string("  let mut cur : Array[Double] = x.to_array()\n")
  for li = 0; li < layers.length(); li = li + 1 {
    let (w, b) = layers[li]
    let is_last = li + 1 == layers.length()
    sb.write_string("  let h\{li} : Array[Double] = [\n")
    for o = 0; o < w.length(); o = o + 1 {
      sb.write_string("    \{b[o]}")
      for i = 0; i < w[o].length(); i = i + 1 {
        sb.write_string(" + cur[\{i}] * (\{w[o][i]})")
      }
      sb.write_string(",\n")
    }
    sb.write_string("  ]\n")
    if !is_last {
      sb.write_string(
        "  cur = h\{li}.map(v => if v > 0.0 { v } else { 0.0 })\n",
      )
    } else {
      sb.write_string("  cur = h\{li}\n")
    }
  }
  sb.write_string("  cur\n}\n")
  sb.to_string()
}
