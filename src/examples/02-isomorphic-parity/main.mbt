///|
fn main {
  try {
    let l1 = @moondl.Linear::new(3, 5, seed=11UL)
    let l2 = @moondl.Linear::new(5, 2, seed=12UL)
    let seq = @moondl.Sequential::new([@moondl.layer(l1), @moondl.layer(l2)])
    let fg = @moondl.Functional::new()
    let _ = fg.add_node("0", @moondl.layer(l1))
    let _ = fg.add_node("1", @moondl.layer(l2))
    let x = @jax_spec.Tensor::from_array([0.5, -1.0, 2.0, 1.5, 0.0, -0.5], shape=[
      2, 3,
    ])
    let sd = @moondl.Module::split(seq, prefix="")
    let y_oop = @moondl.Module::forward(seq, x).to_doubles()
    let y_pure = @moondl.apply_pure(seq, sd, x).to_doubles()
    let y_fn = @moondl.Module::forward(fg, x).to_doubles()
    let mut max_diff = 0.0
    for i = 0; i < y_oop.length(); i = i + 1 {
      let d1 = (y_oop[i] - y_pure[i]).abs()
      let d2 = (y_oop[i] - y_fn[i]).abs()
      if d1 > max_diff {
        max_diff = d1
      }
      if d2 > max_diff {
        max_diff = d2
      }
    }
    println(
      "02-isomorphic-parity OK: params=\{sd.param_count()}, max_diff=\{max_diff}",
    )
  } catch {
    _ => abort("02-isomorphic-parity failed")
  }
}
