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
/// Helper exposing `StateDict` param count summary for compression pipelines.
pub fn compression_param_count(sd : @dl_mod.StateDict) -> Int32 {
  sd.param_count()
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
