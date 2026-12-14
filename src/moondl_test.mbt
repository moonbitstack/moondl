///|
fn assert_arr_close(
  got : Array[Double],
  want : Array[Double],
  tol : Double,
) -> Unit raise {
  assert_eq(got.length(), want.length())
  for i = 0; i < got.length(); i = i + 1 {
    let diff = (got[i] - want[i]).abs()
    if diff > tol {
      abort(
        "idx \{i}: expected \{want[i]}, got \{got[i]} (diff=\{diff} > \{tol})",
      )
    }
  }
}

///|
struct Mlp2 {
  l1 : @moondl.Linear
  l2 : @moondl.Linear
}

///|
impl @moondl.Module for Mlp2 with fn forward(self, x) {
  let h = @moondl.Module::forward(self.l1, x).relu()
  @moondl.Module::forward(self.l2, h)
}

///|
impl @moondl.Module for Mlp2 with fn split(self, prefix~) {
  let sd = @moondl.StateDict::empty()
  let p = if prefix.length() == 0 { "" } else { "\{prefix}." }
  for k, s in @moondl.Module::split(self.l1, prefix="\{p}l1").entries {
    sd.entries[k] = s
  }
  for k, s in @moondl.Module::split(self.l2, prefix="\{p}l2").entries {
    sd.entries[k] = s
  }
  sd
}

///|
impl @moondl.Module for Mlp2 with fn merge(self, sd, prefix~) {
  let p = if prefix.length() == 0 { "" } else { "\{prefix}." }
  {
    l1: @moondl.Module::merge(self.l1, sd, prefix="\{p}l1"),
    l2: @moondl.Module::merge(self.l2, sd, prefix="\{p}l2"),
  }
}

///|
impl @moondl.Module for Mlp2 with fn summary_name(_self) {
  "Mlp2"
}

///|
test "differential parity vs pytorch 2.11.0: mlp forward/backward, adamw 3 steps, layernorm, conv2d" {
  let x = @jax_spec.Tensor::from_array([1.0, 2.0, -1.0, 0.5, 0.5, -1.5], shape=[
    3, 2,
  ])
  let targets : Array[Int32] = [0, 1, 0]
  let w1 = @jax_spec.Tensor::from_array([0.1, -0.2, 0.3, 0.4, 0.5, -0.1], shape=[
    2, 3,
  ])
  let b1 = @jax_spec.Tensor::from_array([0.0, 0.1, -0.1], shape=[1, 3])
  let w2 = @jax_spec.Tensor::from_array([0.2, -0.3, -0.4, 0.1, 0.5, 0.2], shape=[
    3, 2,
  ])
  let b2 = @jax_spec.Tensor::from_array([0.05, -0.05], shape=[1, 2])
  let mlp : Mlp2 = {
    l1: @moondl.Linear::from_weights(w1, bias=b1),
    l2: @moondl.Linear::from_weights(w2, bias=b2),
  }
  let logits0 = @moondl.Module::forward(mlp, x)
  assert_arr_close(
    logits0.to_doubles(),
    [-0.13, -0.23, -0.15, -0.025, 0.15, -0.01],
    1.0e-9,
  )
  let loss0 = @moondl.cross_entropy_loss(logits0, targets).item()
  assert_true((loss0 - 0.6311131561438265).abs() < 1.0e-9)

  let grad_w1 = @moonjax.grad(
    w => {
      let m : Mlp2 = {
        l1: @moondl.Linear::from_weights(w, bias=b1),
        l2: mlp.l2,
      }
      @moondl.cross_entropy_loss(@moondl.Module::forward(m, x), targets)
    },
    w1,
  )
  assert_arr_close(
    grad_w1.to_doubles(),
    [
      -0.15730190652455062, 0.15730190652455062, -0.02300425577222171, -0.11927438528816638,
      0.11927438528816636, 0.06901276731666514,
    ],
    1.0e-9,
  )

  // Isomorphic training: manual train_step vs Trainer::fit
  let ds = @moondl.TensorDataset::new([[1.0, 2.0], [-1.0, 0.5], [0.5, -1.5]], [
    0.0, 1.0, 0.0,
  ])
  let loader = @moondl.DataLoader::new(ds, batch_size=3)
  let trainer = @moondl.Trainer::new(
    mlp,
    @moondl.adamw(lr=0.05, weight_decay=0.01),
  )
  let losses = trainer.fit(loader, epochs=3)
  assert_arr_close(
    losses,
    [0.6311131561438265, 0.5695121403379653, 0.517606733668602],
    1.0e-9,
  )
  let sd_tr = @moondl.Module::split(trainer.model, prefix="")
  let w1_after = sd_tr.get("l1.weight").unwrap().to_doubles()
  assert_arr_close(
    w1_after,
    [
      0.2500209373474016, -0.34666815397291306, 0.44965415340488685, 0.546475414279714,
      0.3596564864806094, -0.24995404326128198,
    ],
    1.0e-8,
  )

  // Manual loop parity
  let mut cur_m = mlp
  let st = @moondl.OptState::new()
  let opt = @moondl.adamw(lr=0.05, weight_decay=0.01)
  for _s = 0; _s < 3; _s = _s + 1 {
    let (nm, _) = @moondl.train_step(cur_m, opt, st, x, targets)
    cur_m = nm
  }
  let sd_man = @moondl.Module::split(cur_m, prefix="")
  assert_arr_close(
    sd_man.get("l1.weight").unwrap().to_doubles(),
    w1_after,
    1.0e-12,
  )

  // LayerNorm parity
  let ln = @moondl.LayerNorm::new(4)
  let ln_x = @jax_spec.Tensor::from_array(
    [1.0, 2.0, 3.0, 4.0, 2.0, 0.0, -2.0, 4.0],
    shape=[2, 4],
  )
  assert_arr_close(
    @moondl.Module::forward(ln, ln_x).to_doubles(),
    [
      -1.3416354199689269, -0.447211806656309, 0.447211806656309, 1.3416354199689269,
      0.4472131482870333, -0.4472131482870333, -1.3416394448610998, 1.3416394448610998,
    ],
    1.0e-9,
  )

  // Conv2d parity
  let cin = @jax_spec.Tensor::from_array(
    [
      1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0,
      15.0, 16.0,
    ],
    shape=[1, 1, 4, 4],
  )
  let ck = @jax_spec.Tensor::from_array([1.0, 0.5, -0.5, 1.0], shape=[
    1, 1, 2, 2,
  ])
  let conv = @moondl.Conv2d::from_weight(ck)
  assert_arr_close(
    conv.forward_4d(cin).to_doubles(),
    [5.5, 7.5, 9.5, 13.5, 15.5, 17.5, 21.5, 23.5, 25.5],
    1.0e-9,
  )
}

///|
test "functional lazy build, ssm, kan, gen, lnn, snn, sci and dist" {
  let fg = @moondl.Functional::new()
  let _ = fg.add_node("fc1", @moondl.layer(@moondl.Linear::new(4, 8)))
  let _ = fg.add_node("fc2", @moondl.layer(@moondl.Linear::new(8, 2)))
  assert_eq(fg.build([3, 4]), [3, 2])

  let mamba = @moondl.MambaBlock::new(4)
  let seq_out = mamba.forward_seq([
    @jax_spec.Tensor::ones([1, 4]),
    @jax_spec.Tensor::ones([1, 4]),
  ])
  assert_eq(seq_out.length(), 2)

  let kan = @moondl.KanLinear::new(2, 3, degree=3)
  let kout = @moondl.Module::forward(kan, @jax_spec.Tensor::ones([2, 2]))
  assert_eq(kout.shape(), [2, 3])

  let sched = @moondl.DdpmScheduler::new(num_steps=10)
  let noisy = sched.add_noise(
    @jax_spec.Tensor::ones([1, 2]),
    @jax_spec.Tensor::zeros([1, 2]),
    2,
  )
  assert_eq(noisy.shape(), [1, 2])

  let cfc = @moondl.CfcCell::new(2, 3)
  let _ = @moondl.Module::forward(cfc, @jax_spec.Tensor::ones([1, 2]))

  let lif = @moondl.LifNeuron::new()
  let (_, spk) = lif.step(
    @jax_spec.Tensor::zeros([1, 2]),
    @jax_spec.Tensor::ones([1, 2]),
  )
  assert_eq(spk.shape(), [1, 2])

  let sc = @moondl.SpectralConv1d::new(modes=2)
  assert_eq(sc.forward(@jax_spec.Tensor::ones([1, 4])).shape(), [1, 4])

  let red = @moondl.all_reduce_mean([
    @jax_spec.Tensor::scalar(2.0),
    @jax_spec.Tensor::scalar(4.0),
  ])
  assert_true((red.item() - 3.0).abs() < 1.0e-9)
}
