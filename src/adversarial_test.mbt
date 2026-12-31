///|
fn is_finite_double(v : Double) -> Bool {
  v == v && v != 1.0 / 0.0 && v != -1.0 / 0.0
}

///|
test "adversarial: muon newton-schulz finiteness on zero and ill-conditioned grads" {
  let sd = @moondl.StateDict::empty()
  let w = @jax_spec.Tensor::from_array([1.0, 2.0, 3.0, 4.0], shape=[2, 2])
  let b = @jax_spec.Tensor::from_array([0.5, -0.5], shape=[2])
  sd.insert("w", @moondl.Role::Param, w)
  sd.insert("b", @moondl.Role::Param, b)

  let st = @moondl.OptState::new()
  let opt = @moondl.muon(lr=0.02, momentum=0.95, ns_steps=5)

  // Zero gradient must yield finite zero updates without dividing by zero.
  let zero_grads : Map[String, @jax_spec.Tensor] = Map([
    ("w", @jax_spec.Tensor::zeros([2, 2])),
    ("b", @jax_spec.Tensor::zeros([2])),
  ])
  let u0 = @opt.GradTransform::update(opt, zero_grads, sd, st)
  for v in u0["w"].to_doubles() {
    assert_true(is_finite_double(v))
    assert_eq(v, 0.0)
  }
  for v in u0["b"].to_doubles() {
    assert_true(is_finite_double(v))
    assert_eq(v, 0.0)
  }

  // Strongly anisotropic 2D gradient should produce finite orthogonalized update.
  let huge_grads : Map[String, @jax_spec.Tensor] = Map([
    (
      "w",
      @jax_spec.Tensor::from_array([1.0e6, 1.0e-6, -1.0e-6, 1.0e6], shape=[2, 2]),
    ),
    ("b", @jax_spec.Tensor::from_array([3.0, -4.0], shape=[2])),
  ])
  let u1 = @opt.GradTransform::update(opt, huge_grads, sd, st)
  for v in u1["w"].to_doubles() {
    assert_true(is_finite_double(v))
  }
  for v in u1["b"].to_doubles() {
    assert_true(is_finite_double(v))
  }
  // 1D fallback scales momentum directly by -lr.
  assert_true((u1["b"].to_doubles()[0] - -0.06).abs() < 1.0e-12)
  assert_true((u1["b"].to_doubles()[1] - 0.08).abs() < 1.0e-12)
}

///|
test "adversarial: amp scaler backoff on inf/nan and growth on finite steps" {
  let scaler = @moondl.AmpScaler::new(init_scale=1024.0)
  assert_eq(scaler.scale, 1024.0)
  scaler.update(false)
  assert_eq(scaler.scale, 2048.0)

  let nan_val = 0.0 / 0.0
  let inf_val = 1.0 / 0.0
  let found_nonfinite = !is_finite_double(nan_val) || !is_finite_double(inf_val)
  assert_true(found_nonfinite)
  scaler.update(found_nonfinite)
  assert_eq(scaler.scale, 1024.0)

  scaler.update(true)
  assert_eq(scaler.scale, 512.0)
  scaler.update(true)
  assert_eq(scaler.scale, 256.0)
}

///|
test "adversarial: safetensors, onnx, and ggml export round-trip integrity" {
  let l1 = @moondl.Linear::from_weights(
    @jax_spec.Tensor::from_array([0.25, -0.5, 1.0, 0.75, -0.25, 0.5], shape=[
      2, 3,
    ]),
    bias=@jax_spec.Tensor::from_array([0.1, -0.2, 0.3], shape=[1, 3]),
  )
  let l2 = @moondl.Linear::from_weights(
    @jax_spec.Tensor::from_array([0.5, -0.25, 0.75, 0.1, -0.3, 0.2], shape=[
      3, 2,
    ]),
    bias=@jax_spec.Tensor::from_array([0.0, 0.05], shape=[1, 2]),
  )
  let model = @moondl.Sequential::new([@moondl.layer(l1), @moondl.layer(l2)])
  let sd = @moondl.Module::split(model, prefix="")
  let meta : Map[String, String] = Map([("format", "moondl-test")])
  let raw = @moondl.save_state_dict_safetensors(sd, metadata=meta)
  let (restored, got_meta) = @moondl.load_state_dict_safetensors(raw[:])
  assert_eq(got_meta.get("format"), Some("moondl-test"))
  assert_eq(restored.param_count(), sd.param_count())
  let w0 = sd.get("0.weight").unwrap().to_doubles()
  let w0_rt = restored.get("0.weight").unwrap().to_doubles()
  assert_eq(w0_rt.length(), w0.length())
  for i = 0; i < w0.length(); i = i + 1 {
    assert_true((w0_rt[i] - w0[i]).abs() < 1.0e-12)
  }

  let proto = @moondl.export_mlp_onnx([l1, l2], name="adv_mlp", batch_size=2L)
  let g = proto.graph.unwrap()
  assert_true(g.initializer.length() >= 2)
  assert_true(g.node.length() >= 2)

  let ggml = @moondl.export_state_dict_ggml(sd)
  assert_true(ggml.contains("0.weight"))
  assert_true(ggml.contains("1.weight"))
}

///|
test "adversarial: invalid shapes rejected and freeze mask zeroes matching prefixes" {
  // Invalid MLA rope_dim (odd) must fail.
  let bad_mla = try {
    let _ = @moondl.Mla::new(8, latent_dim=4, rope_dim=3)
    false
  } catch {
    _ => true
  }
  assert_true(bad_mla)

  // Non-divisible GQA heads must fail.
  let bad_gqa = try {
    let _ = @moondl.GroupedQueryAttn::new(6, num_heads=4, num_kv_heads=2)
    false
  } catch {
    _ => true
  }
  assert_true(bad_gqa)

  // Wrong CRF transition matrix length must fail.
  let bad_crf = try {
    let _ = @nn.LinearChainCrf::new(3, [0.0, 1.0])
    false
  } catch {
    _ => true
  }
  assert_true(bad_crf)

  // FreezeMask zeroes matching prefixes and preserves trainable ones.
  let sd = @moondl.StateDict::empty()
  let grads : Map[String, @jax_spec.Tensor] = Map([
    ("enc.w", @jax_spec.Tensor::from_array([1.0, -2.0], shape=[2])),
    ("head.w", @jax_spec.Tensor::from_array([3.0, -4.0], shape=[2])),
  ])
  let mask = @moondl.freeze_prefixes(["enc."])
  let masked = @opt.GradTransform::update(
    mask,
    grads,
    sd,
    @moondl.OptState::new(),
  )
  assert_eq(masked["enc.w"].to_doubles(), [0.0, 0.0])
  assert_eq(masked["head.w"].to_doubles(), [3.0, -4.0])
}
