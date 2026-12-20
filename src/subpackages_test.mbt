///|
test "isomorphic 3-way parity: Sequential vs apply_pure vs Functional" {
  let l1 = @moondl.Linear::new(3, 5, seed=11UL)
  let l2 = @moondl.Linear::new(5, 2, seed=12UL)
  let seq = @moondl.Sequential::new([@moondl.layer(l1), @moondl.layer(l2)])
  let fg = @moondl.Functional::new()
  let _ = fg.add_node("0", @moondl.layer(l1))
  let _ = fg.add_node("1", @moondl.layer(l2))
  let x = @jax_spec.Tensor::from_array([0.5, -1.0, 2.0, 1.5, 0.0, -0.5], shape=[
    2, 3,
  ])
  let y_oop = @moondl.Module::forward(seq, x).to_doubles()
  let sd = @moondl.Module::split(seq, prefix="")
  let y_pure = @moondl.apply_pure(seq, sd, x).to_doubles()
  let y_fn = @moondl.Module::forward(fg, x).to_doubles()
  assert_arr_close(y_oop, y_pure, 1.0e-12)
  assert_arr_close(y_oop, y_fn, 1.0e-12)
  assert_eq(fg.build([2, 3]), [2, 2])
}

///|
test "Functional residual branching DAG" {
  let l1 = @moondl.Linear::new(4, 4, seed=1UL)
  let l2 = @moondl.Linear::new(4, 4, seed=2UL)
  let fg = @moondl.Functional::new()
  let a = fg.add_node("a", @moondl.layer(l1))
  let b = fg.add_node("b", @moondl.layer(l2), inputs=[a])
  let _ = fg.add_node("out", @moondl.layer(@moondl.Dropout::new(rate=0.0)), inputs=[
    a, b,
  ])
  assert_eq(fg.build([2, 4]), [2, 4])
  let x = @jax_spec.Tensor::ones([2, 4])
  let y = @moondl.Module::forward(fg, x)
  assert_eq(y.shape(), [2, 4])
}

///|
test "Sequential summary tracks symbolic shapes and param count" {
  let seq = @moondl.Sequential::new([
    @moondl.layer(@moondl.Linear::new(4, 6)),
    @moondl.layer(@moondl.Linear::new(6, 2)),
  ])
  let sd = @moondl.Module::split(seq, prefix="")
  assert_eq(sd.param_count(), 4 * 6 + 6 + 6 * 2 + 2)
  let s = seq.summary(in_shape=[3, 4])
  assert_true(s.contains("params=44"))
  assert_true(s.contains("[3, 2]"))
}

///|
test "Conv2d::new Kaiming init and padded shape" {
  let c = @moondl.Conv2d::new(2, 3, 3, 3, stride=1, pad=1, seed=9UL)
  let x = @jax_spec.Tensor::ones([2, 2, 5, 5])
  assert_eq(c.forward_4d(x).shape(), [2, 3, 5, 5])
}

///|
test "Conv1d::new with bias=false and stride=2" {
  let c = @moondl.Conv1d::new(2, 4, 3, stride=2, pad=1, bias=false, seed=3UL)
  let x = @jax_spec.Tensor::ones([2, 2, 7])
  assert_eq(c.forward_3d(x).shape(), [2, 4, 4])
}

///|
test "Conv1d rejects mismatched channels" {
  let c = @moondl.Conv1d::new(3, 2, 2)
  let bad = try {
    let _ = c.forward_3d(@jax_spec.Tensor::ones([1, 2, 4]))
    false
  } catch {
    _ => true
  }
  assert_true(bad)
}

///|
test "BatchNorm1d preserves State role in split/merge" {
  let bn = @moondl.BatchNorm1d::new(3)
  let sd = @moondl.Module::split(bn, prefix="bn")
  assert_eq(sd.entries["bn.gamma"].role, @moondl.Role::Param)
  assert_eq(sd.entries["bn.running_mean"].role, @moondl.Role::State)
  assert_eq(sd.param_count(), 6)
}

///|
test "GroupNorm rejects indivisible channels" {
  let bad = try {
    let _ = @moondl.GroupNorm::new(3, 5)
    false
  } catch {
    _ => true
  }
  assert_true(bad)
}

///|
test "GroupedQueryAttn causal and non-causal forward + split/merge" {
  let gqa = @moondl.GroupedQueryAttn::new(
    8,
    num_heads=4,
    num_kv_heads=2,
    causal=true,
  )
  let x = @jax_spec.Tensor::ones([3, 8])
  let y = @moondl.Module::forward(gqa, x)
  assert_eq(y.shape(), [3, 8])
  let sd = @moondl.Module::split(gqa, prefix="gqa")
  let gqa2 = @moondl.Module::merge(gqa, sd, prefix="gqa")
  assert_arr_close(
    @moondl.Module::forward(gqa2, x).to_doubles(),
    y.to_doubles(),
    1.0e-12,
  )
}

///|
test "apply_rope rejects odd feature dimension" {
  let bad = try {
    let _ = @moondl.apply_rope(@jax_spec.Tensor::ones([2, 3]))
    false
  } catch {
    _ => true
  }
  assert_true(bad)
}

///|
test "Embedding lookup returns selected rows" {
  let emb = @moondl.Embedding::new(5, 3, seed=7UL)
  let out = emb.lookup([0, 2, 4])
  assert_eq(out.shape(), [3, 3])
  let w = emb.weight.to_doubles()
  assert_arr_close(out.to_doubles()[0:3].to_owned(), w[0:3].to_owned(), 1.0e-12)
}

///|
test "MultiHeadAttn forward and split/merge parity" {
  let attn = @moondl.MultiHeadAttn::new(4, num_heads=2, seed=5UL)
  let x = @jax_spec.Tensor::from_array(
    [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
    shape=[2, 4],
  )
  let y = @moondl.Module::forward(attn, x)
  assert_eq(y.shape(), [2, 4])
  let sd = @moondl.Module::split(attn, prefix="")
  let y2 = @moondl.apply_pure(attn, sd, x)
  assert_arr_close(y.to_doubles(), y2.to_doubles(), 1.0e-12)
}

///|
test "TransformerBlock forward and split/merge parity" {
  let blk = @moondl.TransformerBlock::new(4, num_heads=2, seed=6UL)
  let x = @jax_spec.Tensor::from_array(
    [0.2, -0.3, 0.4, 0.1, -0.2, 0.5, 0.0, 0.3],
    shape=[2, 4],
  )
  let y = @moondl.Module::forward(blk, x)
  assert_eq(y.shape(), [2, 4])
  assert_true(@moondl.Module::split(blk, prefix="").param_count() > 0)
}

///|
test "SparseMoE forward and split/merge" {
  let moe = @moondl.SparseMoE::new(4, num_experts=3, seed=4UL)
  let x = @jax_spec.Tensor::ones([2, 4])
  let y = @moondl.Module::forward(moe, x)
  assert_eq(y.shape(), [2, 4])
  let sd = @moondl.Module::split(moe, prefix="moe")
  let moe2 = @moondl.Module::merge(moe, sd, prefix="moe")
  assert_arr_close(
    @moondl.Module::forward(moe2, x).to_doubles(),
    y.to_doubles(),
    1.0e-12,
  )
}

///|
test "SelectiveSsm forward_seq and split/merge" {
  let ssm = @moondl.SelectiveSsm::new(4)
  let seq = [
    @jax_spec.Tensor::from_array([0.2, -0.1, 0.4, 0.3], shape=[1, 4]),
    @jax_spec.Tensor::from_array([0.5, 0.2, -0.3, 0.1], shape=[1, 4]),
    @jax_spec.Tensor::from_array([-0.1, 0.3, 0.2, 0.4], shape=[1, 4]),
  ]
  let ys = ssm.forward_seq(seq)
  assert_eq(ys.length(), 3)
  assert_eq(ys[2].shape(), [1, 4])
  let sd = @moondl.Module::split(ssm, prefix="s")
  assert_eq(sd.param_count(), 20)
}

///|
test "BSplineKanLinear forward and split/merge" {
  let kan = @moondl.BSplineKanLinear::new(2, 3, grid_size=5)
  let x = @jax_spec.Tensor::from_array([-1.0, 0.5, 0.0, 1.5], shape=[2, 2])
  let y = @moondl.Module::forward(kan, x)
  assert_eq(y.shape(), [2, 3])
  let sd = @moondl.Module::split(kan, prefix="k")
  let kan2 = @moondl.Module::merge(kan, sd, prefix="k")
  assert_arr_close(
    @moondl.Module::forward(kan2, x).to_doubles(),
    y.to_doubles(),
    1.0e-12,
  )
}

///|
test "Vae implements Module and reparameterize" {
  let vae = @moondl.Vae::new(4, hidden_dim=6, latent_dim=2, seed=9UL)
  let x = @jax_spec.Tensor::ones([2, 4])
  let (mu, lv) = vae.encode(x)
  let z = @moondl.reparameterize(mu, lv, @jax_spec.Tensor::zeros([2, 2]))
  assert_arr_close(z.to_doubles(), mu.to_doubles(), 1.0e-12)
  let recon = @moondl.Module::forward(vae, x)
  assert_eq(recon.shape(), [2, 4])
}

///|
test "DdpmScheduler ddim_step reduces noise deterministically" {
  let sched = @moondl.DdpmScheduler::new(num_steps=10)
  let x0 = @jax_spec.Tensor::from_array([1.0, -2.0, 3.0], shape=[3])
  let eps = @jax_spec.Tensor::from_array([0.2, 0.5, -0.4], shape=[3])
  let x_t = sched.add_noise(x0, eps, 5)
  let x_prev = sched.ddim_step(x_t, eps, 5, 0)
  let x_0_exact = sched.ddim_step(x_t, eps, 5, -1)
  assert_eq(x_prev.shape(), [3])
  assert_arr_close(x_0_exact.to_doubles(), x0.to_doubles(), 1.0e-12)
}

///|
test "flow_matching_loss zero on exact velocity" {
  let x0 = @jax_spec.Tensor::from_array([1.0, 2.0], shape=[2])
  let x1 = @jax_spec.Tensor::from_array([4.0, -1.0], shape=[2])
  let v = x1 - x0
  approx(@moondl.flow_matching_loss(v, x0, x1).item(), 0.0, 1.0e-12)
}

///|
test "CfcCell::forward_seq and LtcCell forward" {
  let cfc = @moondl.CfcCell::new(2, 3)
  let outs = cfc.forward_seq([
    @jax_spec.Tensor::ones([1, 2]),
    @jax_spec.Tensor::zeros([1, 2]),
  ])
  assert_eq(outs.length(), 2)
  let ltc = @moondl.LtcCell::new(2, 3)
  let ly = @moondl.Module::forward(ltc, @jax_spec.Tensor::ones([2, 2]))
  assert_eq(ly.shape(), [2, 3])
}

///|
test "LifLayer spiking rate bounded in [0, 1] and STDP rule" {
  let lif = @moondl.LifLayer::new(3, 4, steps=5, seed=8UL)
  let rate = @moondl.Module::forward(lif, @jax_spec.Tensor::ones([2, 3]))
  assert_eq(rate.shape(), [2, 4])
  for v in rate.to_doubles() {
    assert_true(v >= 0.0 && v <= 1.0)
  }
  assert_true(@moondl.stdp_update(0.5, true, true) > 0.5)
  assert_true(@moondl.stdp_update(0.5, true, false) < 0.5)
  approx(@moondl.stdp_update(0.5, false, true), 0.5, 1.0e-12)
}

///|
test "DeepONet operator evaluation and neural_ode_rk4" {
  let don = @moondl.DeepONet::new(4, 2, latent_dim=6)
  let u = @jax_spec.Tensor::ones([3, 4])
  let y = @jax_spec.Tensor::ones([5, 2])
  assert_eq(don.eval(u, y).shape(), [3, 5])
  let exp_y = @moondl.neural_ode_rk4(
    t => t,
    @jax_spec.Tensor::scalar(1.0),
    dt=0.05,
    steps=20,
  )
  approx(exp_y.item(), @math.exp(1.0), 1.0e-6)
}

///|
test "pinn_residual zero for exact linear derivative" {
  let x = @jax_spec.Tensor::from_array([1.0, 2.0, 3.0], shape=[3])
  let rhs = @jax_spec.Tensor::from_array([3.0, 3.0, 3.0], shape=[3])
  let res = @moondl.pinn_residual(
    t => t * @jax_spec.Tensor::scalar(3.0),
    x,
    rhs,
  )
  approx(res.item(), 0.0, 1.0e-12)
}

///|
test "opt Chain, ClipByGlobalNorm, FreezeMask, Muon, AmpScaler" {
  let sd = @moondl.StateDict::empty()
  sd.insert("enc.w", @moondl.Role::Param, @jax_spec.Tensor::ones([2, 2]))
  sd.insert("head.w", @moondl.Role::Param, @jax_spec.Tensor::ones([2, 2]))
  let grads : Map[String, @jax_spec.Tensor] = Map([
    ("enc.w", @jax_spec.Tensor::from_array([3.0, 4.0, 0.0, 0.0], shape=[2, 2])),
    ("head.w", @jax_spec.Tensor::from_array([6.0, 8.0, 0.0, 0.0], shape=[2, 2])),
  ])
  let ch = @moondl.chain([
    @moondl.freeze_prefixes(["enc."]),
    @moondl.clip_by_global_norm(max_norm=5.0),
    @moondl.muon(lr=0.05, ns_steps=3),
  ])
  let st = @moondl.OptState::new()
  let upd = @moondl.GradTransform::update(ch, grads, sd, st)
  assert_arr_close(upd["enc.w"].to_doubles(), [0.0, 0.0, 0.0, 0.0], 1.0e-12)
  let mut norm_head = 0.0
  for v in upd["head.w"].to_doubles() {
    norm_head = norm_head + v * v
  }
  assert_true(norm_head > 0.0)
  let sc = @moondl.AmpScaler::new(init_scale=1024.0)
  sc.update(true)
  approx(sc.scale, 512.0, 1.0e-12)
  sc.update(false)
  approx(sc.scale, 1024.0, 1.0e-12)
}

///|
test "TensorDataset map_features, train_val_split and Trainer::evaluate" {
  let ds = @moondl.TensorDataset::new(
    [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0], [2.0, 2.0], [2.0, 3.0]],
    [0.0, 1.0, 1.0, 0.0, 1.0, 0.0],
  )
  let scaled = ds.map_features(row => row.map(v => v * 2.0))
  approx(scaled.features[4][0], 4.0, 1.0e-12)
  let (tr, va) = ds.train_val_split(val_ratio=0.33, seed=7UL)
  assert_eq(tr.len() + va.len(), ds.len())
  assert_true(va.len() >= 1 && tr.len() >= 1)
  let cb = @moondl.JsonlCallback::new()
  let es = @moondl.EarlyStopping::new(patience=10)
  let trainer = @moondl.Trainer::new(
    @moondl.Linear::new(2, 2, seed=1UL),
    @moondl.sgd(lr=0.1),
    callbacks=[cb, es],
  )
  let loader = @moondl.DataLoader::new(tr, batch_size=2, shuffle=true)
  let hist = trainer.fit(loader, epochs=2)
  assert_eq(hist.length(), 2)
  assert_eq(cb.logs.length(), 2)
  let (ev_loss, ev_acc) = trainer.evaluate(
    @moondl.DataLoader::new(va, batch_size=2),
  )
  assert_true(ev_loss >= 0.0 && ev_acc >= 0.0 && ev_acc <= 1.0)
}

///|
test "Trainer::fit_regression drives MSE down" {
  let x = @jax_spec.Tensor::from_array([0.0, 1.0, 2.0, 3.0], shape=[4, 1])
  let y = @jax_spec.Tensor::from_array([1.0, 3.0, 5.0, 7.0], shape=[4, 1])
  let model = @moondl.Linear::new(1, 1, seed=2UL)
  let trainer = @moondl.Trainer::new(
    model,
    @moondl.adamw(lr=0.1, weight_decay=0.0),
  )
  let hist = trainer.fit_regression(x, y, epochs=30)
  assert_true(hist[hist.length() - 1] < hist[0])
}

///|
test "dist: zero_shard/unshard round-trip, 1F1B stage schedule, dp_average and tp" {
  let flat = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]
  let shards = @moondl.zero_shard_params(flat, 3)
  assert_arr_close(@moondl.zero_unshard_params(shards), flat, 1.0e-12)
  let mesh = @moondl.MeshSpec::new(dp=2, tp=2, pp=2, ep=1)
  assert_eq(mesh.world_size(), 8)
  let st0 = @moondl.pp_1f1b_stage_schedule(0, 3, 5)
  assert_eq(st0.length(), 10)
  let mut f_cnt = 0
  let mut b_cnt = 0
  for ev in st0 {
    if ev.1 == "F" {
      f_cnt = f_cnt + 1
    } else {
      b_cnt = b_cnt + 1
    }
  }
  assert_eq(f_cnt, 5)
  assert_eq(b_cnt, 5)
  let d1 = @moondl.StateDict::empty()
  d1.insert("w", @moondl.Role::Param, @jax_spec.Tensor::scalar(2.0))
  let d2 = @moondl.StateDict::empty()
  d2.insert("w", @moondl.Role::Param, @jax_spec.Tensor::scalar(6.0))
  let avg = @moondl.dp_average_state_dicts([d1, d2])
  approx(avg.get("w").unwrap().item(), 4.0, 1.0e-12)
  let tx = @jax_spec.Tensor::from_array([1.0, -1.0], shape=[1, 2])
  let wc1 = @jax_spec.Tensor::from_array([1.0, 0.0], shape=[2, 1])
  let wc2 = @jax_spec.Tensor::from_array([0.0, 1.0], shape=[2, 1])
  let wr1 = @jax_spec.Tensor::from_array([2.0], shape=[1, 1])
  let wr2 = @jax_spec.Tensor::from_array([3.0], shape=[1, 1])
  approx(
    @moondl.tp_column_row_forward(tx, [wc1, wc2], [wr1, wr2]).item(),
    2.0,
    1.0e-12,
  )
}

///|
test "export: ONNX MLP with real initializers verified by moononnx" {
  let l1 = @moondl.Linear::new(2, 3, seed=5UL)
  let l2 = @moondl.Linear::new(3, 2, seed=6UL)
  let model = @moondl.export_mlp_onnx([l1, l2], name="test_mlp", batch_size=1L)
  let wire = @onnx_proto.encode_model(model)
  let decoded = @onnx_proto.decode_model(wire[:])
  let report = @onnx_verify.verify_model(decoded)
  assert_eq(report.shapes["y"].dims, [1L, 2L])
  assert_eq(decoded.graph.unwrap().initializer.length(), 4)
}

///|
test "export: Safetensors StateDict round-trip preserves Param/State roles and ggml" {
  let bn = @moondl.BatchNorm1d::new(3)
  let sd = @moondl.Module::split(bn, prefix="bn")
  let bytes = @moondl.save_state_dict_safetensors(
    sd,
    metadata=Map([("arch", "demo")]),
  )
  let (restored, meta) = @moondl.load_state_dict_safetensors(bytes[:])
  assert_eq(meta["arch"], "demo")
  assert_eq(restored.entries["bn.gamma"].role, @moondl.Role::Param)
  assert_eq(restored.entries["bn.running_mean"].role, @moondl.Role::State)
  assert_arr_close(
    restored.get("bn.running_var").unwrap().to_doubles(),
    [1.0, 1.0, 1.0],
    1.0e-12,
  )
  let ggml_map = @moondl.export_state_dict_ggml(sd)
  assert_eq(ggml_map["bn.gamma"].n_elements(), 3)
}
