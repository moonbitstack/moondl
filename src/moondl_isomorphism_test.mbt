///|
fn close_enough(a : Array[Double], b : Array[Double], tol : Double) -> Bool {
  if a.length() != b.length() {
    return false
  }
  for i = 0; i < a.length(); i = i + 1 {
    if (a[i] - b[i]).abs() > tol {
      return false
    }
  }
  true
}

///|
test "functional and sequential train identically under Trainer::fit" {
  let make_seq = () => {
    @moondl.Sequential::new([
      @moondl.layer(@moondl.Linear::new(2, 4, seed=7UL)),
      @moondl.layer(@moondl.Linear::new(4, 2, seed=8UL)),
    ])
  }
  let seq = make_seq()
  let fg = @moondl.Functional::new()
  let _ = fg.add_node("l0", @moondl.layer(@moondl.Linear::new(2, 4, seed=7UL)))
  let _ = fg.add_node("l1", @moondl.layer(@moondl.Linear::new(4, 2, seed=8UL)))
  assert_eq(fg.build([4, 2]), [4, 2])
  let ds = @moondl.TensorDataset::new(
    [[0.0, 0.0], [0.25, 0.1], [0.8, 0.9], [1.0, 1.0]],
    [0.0, 0.0, 1.0, 1.0],
  )
  let loader = @moondl.DataLoader::new(ds, batch_size=4)
  let t1 = @moondl.Trainer::new(seq, @moondl.adamw(lr=0.1))
  let h1 = t1.fit(loader, epochs=5)
  let t2 = @moondl.Trainer::new(fg, @moondl.adamw(lr=0.1))
  let h2 = t2.fit(loader, epochs=5)
  assert_true(close_enough(h1, h2, 1.0e-12))
  let p1 = @moondl.Module::split(t1.model, prefix="").params()
  let p2 = @moondl.Module::split(t2.model, prefix="").params()
  assert_eq(p1.length(), p2.length())
  for i = 0; i < p1.length(); i = i + 1 {
    assert_true(
      close_enough(p1[i].1.to_doubles(), p2[i].1.to_doubles(), 1.0e-12),
    )
  }
}

///|
test "kan layer is differentiable and trains with Trainer::fit" {
  let kan = @moondl.KanLinear::new(2, 2, degree=3)
  let x = @jax_spec.Tensor::from_array([0.4, -0.7, 0.9, 0.2], shape=[2, 2])
  let g = @moonjax.grad(x => @moondl.Module::forward(kan, x).sum(), x)
  let mut total = 0.0
  for v in g.to_doubles() {
    total = total + v.abs()
  }
  assert_true(total > 1.0e-9)

  let model = @moondl.Sequential::new([
    @moondl.layer(@moondl.KanLinear::new(2, 4, degree=3)),
    @moondl.layer(@moondl.Linear::new(4, 2, seed=8UL)),
  ])
  let ds = @moondl.TensorDataset::new(
    [[0.0, 0.0], [0.25, 0.1], [0.8, 0.9], [1.0, 1.0]],
    [0.0, 0.0, 1.0, 1.0],
  )
  let trainer = @moondl.Trainer::new(model, @moondl.adamw(lr=0.1))
  let hist = trainer.fit(@moondl.DataLoader::new(ds, batch_size=4), epochs=25)
  assert_true(hist[24] < hist[0])
}

///|
test "mamba block forwards a batch and grades its input" {
  let mamba = @moondl.MambaBlock::new(4, state_dim=4)
  let x = @jax_spec.Tensor::ones([3, 4])
  let y = @moondl.Module::forward(mamba, x)
  assert_eq(y.shape(), [3, 4])
  let g = @moonjax.grad(x => @moondl.Module::forward(mamba, x).sum(), x)
  let vals = g.to_doubles()
  let mut total = 0.0
  for v in vals {
    total = total + v.abs()
  }
  assert_true(total > 1.0e-9)
}
