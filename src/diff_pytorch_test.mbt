///|
fn approx(a : Double, b : Double, tol : Double) -> Unit {
  let diff = (a - b).abs()
  if diff > tol {
    abort("expected \{b}, got \{a} (diff=\{diff} > \{tol})")
  }
}

///|
test "pytorch 2.11.0 parity: Conv1d forward_3d with bias and padding" {
  let x = @jax_spec.Tensor::from_array(
    [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0],
    shape=[1, 2, 6],
  )
  let w = @jax_spec.Tensor::from_array(
    [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2],
    shape=[2, 2, 3],
  )
  let b = @jax_spec.Tensor::from_array([0.1, -0.2], shape=[2])
  let conv = @moondl.Conv1d::from_weight(w, bias=b, stride=1, pad=1)
  assert_arr_close(
    conv.forward_3d(x).to_doubles(),
    [9.2, 13.7, 15.8, 17.9, 20.0, 12.2, 19.7, 31.4, 37.1, 42.8, 48.5, 32.3],
    1.0e-9,
  )
}

///|
test "pytorch 2.11.0 parity: RMSNorm" {
  let x = @jax_spec.Tensor::from_array(
    [1.0, 2.0, 3.0, 4.0, -1.0, 0.5, 2.0, -3.5],
    shape=[2, 4],
  )
  let rms = @moondl.RmsNorm::new(4)
  assert_arr_close(
    @moondl.Module::forward(rms, x).to_doubles(),
    [
      0.3651483473268884, 0.7302966946537768, 1.0954450419806652, 1.4605933893075536,
      -0.4780913890947447, 0.23904569454737234, 0.9561827781894894, -1.6733198618316065,
    ],
    1.0e-9,
  )
}

///|
test "pytorch 2.11.0 parity: GroupNorm" {
  let x = @jax_spec.Tensor::from_array(
    [1.0, 3.0, 2.0, 6.0, 0.0, 4.0, -2.0, 2.0],
    shape=[2, 4],
  )
  let gn = @moondl.GroupNorm::new(2, 4)
  assert_arr_close(
    @moondl.Module::forward(gn, x).to_doubles(),
    [
      -0.9999950000374997, 0.9999950000374995, -0.9999987500023437, 0.999998750002344,
      -0.9999987500023437, 0.9999987500023437, -0.9999987500023437, 0.9999987500023437,
    ],
    1.0e-9,
  )
}

///|
test "pytorch 2.11.0 parity: BatchNorm1d train running stats and eval" {
  let x = @jax_spec.Tensor::from_array([1.0, 2.0, 3.0, 6.0, 5.0, 10.0], shape=[
    3, 2,
  ])
  let bn = @moondl.BatchNorm1d::new(2, eps=1.0e-5, momentum=0.1, training=true)
  assert_arr_close(
    @moondl.Module::forward(bn, x).to_doubles(),
    [
      -1.224742575001414, -1.2247442972928346, 0.0, 0.0, 1.2247425750014136, 1.2247442972928342,
    ],
    1.0e-9,
  )
  assert_arr_close(bn.running_mean.to_doubles(), [0.3, 0.6], 1.0e-9)
  assert_arr_close(bn.running_var.to_doubles(), [1.3, 2.5], 1.0e-9)
  let sd = @moondl.Module::split(bn, prefix="")
  let bn_eval = @moondl.Module::merge(
    @moondl.BatchNorm1d::new(2, eps=1.0e-5, momentum=0.1, training=false),
    sd,
    prefix="",
  )
  assert_arr_close(
    @moondl.Module::forward(bn_eval, x).to_doubles(),
    [
      0.6139382522184913, 0.885435973976969, 2.3680475442713234, 3.415253042482595,
      4.122156836324155, 5.945070110988221,
    ],
    1.0e-9,
  )
}

///|
test "pytorch 2.11.0 parity: leaky_relu" {
  let x = @jax_spec.Tensor::from_array([-2.0, -0.5, 0.0, 0.5, 2.0], shape=[5])
  assert_arr_close(
    @moondl.leaky_relu(x, negative_slope=0.1).to_doubles(),
    [-0.2, -0.05, 0.0, 0.5, 2.0],
    1.0e-9,
  )
}

///|
test "pytorch 2.11.0 parity: elu" {
  let x = @jax_spec.Tensor::from_array([-2.0, -0.5, 0.0, 0.5, 2.0], shape=[5])
  assert_arr_close(
    @moondl.elu(x, alpha=1.0).to_doubles(),
    [-0.8646647167633873, -0.39346934028736663, 0.0, 0.5, 2.0],
    1.0e-9,
  )
}

///|
test "pytorch 2.11.0 parity: softplus" {
  let x = @jax_spec.Tensor::from_array([-2.0, -0.5, 0.0, 0.5, 2.0], shape=[5])
  assert_arr_close(
    @moondl.softplus(x, beta=1.0).to_doubles(),
    [
      0.1269280110429725, 0.4740769841801067, 0.6931471805599453, 0.9740769841801067,
      2.1269280110429727,
    ],
    1.0e-9,
  )
}

///|
test "pytorch 2.11.0 parity: silu and gelu" {
  let x = @jax_spec.Tensor::from_array([-2.0, -0.5, 0.0, 0.5, 2.0], shape=[5])
  assert_arr_close(
    @moondl.silu(x).to_doubles(),
    [
      -0.2384058440442351, -0.1887703343990727, 0.0, 0.3112296656009273, 1.7615941559557646,
    ],
    1.0e-9,
  )
  assert_arr_close(
    @moondl.gelu(x).to_doubles(),
    [
      -0.04540230591222494, -0.15428599017485606, 0.0, 0.34571400982514394, 1.954597694087775,
    ],
    1.0e-9,
  )
}

///|
test "pytorch 2.11.0 parity: huber_loss" {
  let pred = @jax_spec.Tensor::from_array([0.0, 1.5, -3.0, 0.2], shape=[4])
  let targ = @jax_spec.Tensor::from_array([0.5, 0.0, -1.0, 0.2], shape=[4])
  approx(@moondl.huber_loss(pred, targ, delta=1.0).item(), 0.65625, 1.0e-9)
}

///|
test "pytorch 2.11.0 parity: bce_with_logits_loss" {
  let logits = @jax_spec.Tensor::from_array([-2.0, 0.0, 1.5, 3.0], shape=[4])
  let targ = @jax_spec.Tensor::from_array([0.0, 1.0, 1.0, 0.0], shape=[4])
  approx(
    @moondl.bce_with_logits_loss(logits, targ).item(),
    1.0175189552898531,
    1.0e-9,
  )
}

///|
test "pytorch 2.11.0 parity: apply_rope interleaved rotary embedding" {
  let x = @jax_spec.Tensor::from_array(
    [1.0, 2.0, 3.0, 4.0, 0.5, -1.0, 2.0, 0.5, -1.0, 1.0, 0.0, 2.0],
    shape=[3, 4],
  )
  assert_arr_close(
    @moondl.apply_rope(x, base=10000.0).to_doubles(),
    [
      1.0, 2.0, 3.0, 4.0, 1.1116221377419664, -0.11956681346419151, 1.9949000841662472,
      0.5199746668766659, -0.4931505902785393, -1.325444263372824, -0.03999733338666616,
      1.9996000133331555,
    ],
    1.0e-9,
  )
}

///|
test "pytorch 2.11.0 parity: vae_elbo_loss" {
  let recon = @jax_spec.Tensor::from_array([0.5, 1.0, 2.0, 0.0], shape=[2, 2])
  let orig = @jax_spec.Tensor::from_array([1.0, 1.0, 1.0, 0.0], shape=[2, 2])
  let mu = @jax_spec.Tensor::from_array([0.2, -0.3, 0.1, 0.4], shape=[2, 2])
  let logvar = @jax_spec.Tensor::from_array([-0.5, 0.2, 0.0, -0.1], shape=[2, 2])
  approx(
    @moondl.vae_elbo_loss(recon, orig, mu, logvar, beta=0.5).item(),
    0.3395481772442977,
    1.0e-9,
  )
}

///|
test "pytorch 2.11.0 parity: Lion optimizer single step" {
  let g = @jax_spec.Tensor::from_array([0.3, -0.4, 0.0, 0.8], shape=[4])
  let p = @jax_spec.Tensor::from_array([1.0, -2.0, 0.5, 0.2], shape=[4])
  let sd = @moondl.StateDict::empty()
  sd.insert("w", @moondl.Role::Param, p)
  let grads : Map[String, @jax_spec.Tensor] = Map([("w", g)])
  let st = @moondl.OptState::new()
  let upd = @moondl.GradTransform::update(
    @moondl.lion(lr=0.01, beta1=0.9, beta2=0.99, weight_decay=0.1),
    grads,
    sd,
    st,
  )
  assert_arr_close(
    upd["w"].to_doubles(),
    [-0.011, 0.012, -0.0005, -0.0102],
    1.0e-9,
  )
  assert_arr_close(st.m["w"].to_doubles(), [0.003, -0.004, 0.0, 0.008], 1.0e-9)
}

///|
test "pytorch 2.11.0 parity: SGD with momentum two steps" {
  let mut sd = @moondl.StateDict::empty()
  sd.insert(
    "w",
    @moondl.Role::Param,
    @jax_spec.Tensor::from_array([1.0, -1.0], shape=[2]),
  )
  let st = @moondl.OptState::new()
  let opt = @moondl.sgd(lr=0.1, momentum=0.9)
  let u1 = @moondl.GradTransform::update(
    opt,
    Map([("w", @jax_spec.Tensor::from_array([0.5, -0.25], shape=[2]))]),
    sd,
    st,
  )
  sd = @moondl.apply_updates(sd, u1)
  let u2 = @moondl.GradTransform::update(
    opt,
    Map([("w", @jax_spec.Tensor::from_array([0.2, 0.4], shape=[2]))]),
    sd,
    st,
  )
  sd = @moondl.apply_updates(sd, u2)
  assert_arr_close(sd.get("w").unwrap().to_doubles(), [0.885, -0.9925], 1.0e-9)
}

///|
test "warmup_cosine_schedule exact checkpoints" {
  approx(@moondl.warmup_cosine_schedule(0, 10, 100, 0.01), 0.0, 1.0e-12)
  approx(@moondl.warmup_cosine_schedule(5, 10, 100, 0.01), 0.005, 1.0e-12)
  approx(@moondl.warmup_cosine_schedule(10, 10, 100, 0.01), 0.01, 1.0e-12)
  approx(@moondl.warmup_cosine_schedule(55, 10, 100, 0.01), 0.005, 1.0e-12)
  approx(@moondl.warmup_cosine_schedule(100, 10, 100, 0.01), 0.0, 1.0e-12)
}
