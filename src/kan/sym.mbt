///|
/// Compute the coefficient of determination (`R^2`) between target and predicted values.
pub fn fit_r2_score(
  y_true : ArrayView[Double],
  y_pred : ArrayView[Double],
) -> Double {
  let n = y_true.length()
  if n == 0 || n != y_pred.length() {
    return 0.0
  }
  let mut mean = 0.0
  for v in y_true {
    mean = mean + v
  }
  mean = mean / n.to_double()
  let mut ss_res = 0.0
  let mut ss_tot = 0.0
  for i = 0; i < n; i = i + 1 {
    let r = y_true[i] - y_pred[i]
    let d = y_true[i] - mean
    ss_res = ss_res + r * r
    ss_tot = ss_tot + d * d
  }
  if ss_tot <= 1.0e-12 {
    if ss_res <= 1.0e-12 {
      1.0
    } else {
      0.0
    }
  } else {
    1.0 - ss_res / ss_tot
  }
}

///|
/// Compute L1 + normalized entropy sparsity penalty over `KanLinear` edge coefficients.
pub fn kan_sparsity_loss(
  kan : KanLinear,
  l1_weight~ : Double = 1.0,
  entropy_weight~ : Double = 0.1,
) -> Double {
  let cd = kan.coeffs.to_doubles() catch { _ => return 0.0 }
  let mut l1 = 0.0
  for v in cd {
    l1 = l1 + v.abs()
  }
  if l1 <= 1.0e-12 {
    return 0.0
  }
  let mut ent = 0.0
  for v in cd {
    let p = v.abs() / l1
    if p > 1.0e-12 {
      ent = ent - p * @math.ln(p)
    }
  }
  l1_weight * l1 + entropy_weight * ent
}

///|
/// Distill a trained polynomial `KanLinear` directly into `@moonsym/expr` closed-form symbolic AST nodes.
pub fn distill_symbolic(
  kan : KanLinear,
  var_names~ : Array[String],
) -> (@symexpr.SymArena, Array[@symexpr.ExprId]) {
  distill_symbolic_pruned(kan, var_names~, threshold=1.0e-8)
}

///|
/// Distill a `KanLinear` into `@moonsym/expr` symbolic trees, pruning edge coefficients with `|w| <= threshold`.
pub fn distill_symbolic_pruned(
  kan : KanLinear,
  var_names~ : Array[String],
  threshold~ : Double = 1.0e-4,
) -> (@symexpr.SymArena, Array[@symexpr.ExprId]) {
  let arena = @symexpr.SymArena::new()
  let cd = kan.coeffs.to_doubles() catch { _ => [] }
  let deg1 = kan.degree + 1
  let exprs : Array[@symexpr.ExprId] = []
  for o = 0; o < kan.out_features; o = o + 1 {
    let mut acc = arena.rat(0L, 1L)
    for i = 0; i < kan.in_features; i = i + 1 {
      let xsym = arena.sym(
        if i < var_names.length() {
          var_names[i]
        } else {
          "x\{i}"
        },
      )
      for k = 0; k <= kan.degree; k = k + 1 {
        let idx = (o * kan.in_features + i) * deg1 + k
        let w = if idx < cd.length() { cd[idx] } else { 0.0 }
        if w.abs() > threshold {
          let w_rat = arena.rat((w * 1000000.0).round().to_int64(), 1000000L)
          let term = if k == 0 {
            w_rat
          } else {
            arena.mul(w_rat, arena.pow(xsym, k))
          }
          acc = arena.add(acc, term)
        }
      }
    }
    exprs.push(acc)
  }
  (arena, exprs)
}
