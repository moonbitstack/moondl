///|
test "module DeqLayer, StaticModel, TrainCtx, InferenceCache, and RepConv fusion parity" {
  let deq = @dl_mod.DeqLayer::new(2, alpha=0.5)
  let x = @jax_spec.Tensor::from_array([0.4, -0.2], shape=[2])
  let z = @dl_mod.Module::forward(deq, x)
  assert_eq(z.shape(), [2])

  let lin = @nn.Linear::new(2, 2, seed=5UL)
  let sm = @dl_mod.to_static(lin, [1, 2])
  let inp = @jax_spec.Tensor::from_array([1.0, -0.5], shape=[1, 2])
  let y_dyn = @dl_mod.Module::forward(lin, inp).to_doubles()
  let y_sta = sm.forward(inp).to_doubles()
  for i = 0; i < y_dyn.length(); i = i + 1 {
    assert_true((y_dyn[i] - y_sta[i]).abs() < 1.0e-5)
  }

  let cache = @dl_mod.InferenceCache::new()
  let k1 = @jax_spec.Tensor::from_array([1.0, 2.0], shape=[1, 2])
  let (kc, _) = cache.append_kv("l0", k1, k1)
  assert_eq(kc.shape(), [1, 2])
  let (kc2, _) = cache.append_kv("l0", k1, k1)
  assert_eq(kc2.shape(), [2, 2])

  // RepConv train vs fused deploy parity < 1e-9
  let rep = @nn.RepConv::new(2, seed=19UL)
  let cx = @jax_spec.Tensor::from_array(
    [1.0, 2.0, 3.0, 4.0, -1.0, 0.5, 2.0, -2.0],
    shape=[1, 2, 4],
  )
  let yt = rep.forward_train(cx).to_doubles()
  let wf = rep.fuse_to_deploy()
  let yd = @jax_spec.conv1d_general(cx, wf, stride=1, padding=1).to_doubles()
  for i = 0; i < yt.length(); i = i + 1 {
    assert_true((yt[i] - yd[i]).abs() < 1.0e-9)
  }

  // LinearChainCrf Viterbi matches exact argmax sequence
  let crf = @nn.LinearChainCrf::new(2, [0.5, -0.5, -0.5, 0.5])
  let (path, score) = crf.viterbi_decode([[2.0, 0.0], [1.5, 0.5], [1.0, 0.0]])
  assert_eq(path, [0, 0, 0])
  assert_true((score - 5.5).abs() < 1.0e-12)
}

///|
test "attn flash parity, 3-axis MoeContainer, tracing guard, and heterogeneous Concat" {
  let q = @jax_spec.Tensor::from_array([0.2, -0.5, 0.8, 0.1, -0.3, 0.7], shape=[
    3, 2,
  ])
  let k = @jax_spec.Tensor::from_array([0.5, 0.3, -0.2, 0.9, 0.4, -0.6], shape=[
    3, 2,
  ])
  let v = @jax_spec.Tensor::from_array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], shape=[
    3, 2,
  ])
  let dense = @attn.scaled_dot_product_attn(q, k, v, causal=true).to_doubles()
  let flash = @attn.flash_attn_tiled(q, k, v, block_size=2, causal=true).to_doubles()
  for i = 0; i < dense.length(); i = i + 1 {
    assert_true((dense[i] - flash[i]).abs() < 1.0e-9)
  }

  // Heterogeneous PositionalSplit + Concat (expert outputs have DIFFERENT dims 2 and 3 -> total 5)
  let e1 = @dl_mod.layer(@nn.Linear::new(2, 2, seed=1UL))
  let e2 = @dl_mod.layer(@nn.Linear::new(2, 3, seed=2UL))
  let moe_cat = @moe.MoeContainer::new(
    4,
    [e1, e2],
    input_mode=PositionalSplit([2, 2]),
    router_spec=TopK(
      k=2,
      clamp_logit=30.0,
      dynamic_threshold=0.0,
      dense_training=false,
      sparse_inference=true,
      balance=Switch,
    ),
    combine_mode=Concat(axis=1, gate_scale=true),
  )
  let ctx = @dl_mod.TrainCtx::new(training=true, tracing=true)
  let mx = @jax_spec.Tensor::from_array([1.0, 2.0, 3.0, 4.0], shape=[1, 4])
  let my = moe_cat.forward_with_ctx(mx, ctx)
  assert_eq(my.shape(), [1, 5])
  assert_eq(ctx.aux_losses.length(), 1)
  assert_true(ctx.total_aux_loss().item() > 0.0)
}

///|
test "ssm RetNet parity, kan distill_symbolic, lnn auto_ncp, snn surrogate spikes, gen zero-init, sci DiffOpt" {
  // RetNet parallel vs recurrent equivalence
  let rn = @ssm.RetNetBlock::new(2, gamma=0.7)
  let xs = [
    @jax_spec.Tensor::from_array([1.0, 2.0], shape=[2]),
    @jax_spec.Tensor::from_array([-1.0, 0.5], shape=[2]),
    @jax_spec.Tensor::from_array([0.3, -0.7], shape=[2]),
  ]
  let yp = rn.forward_parallel(xs)
  let yr = rn.forward_recurrent(xs)
  for t = 0; t < 3; t = t + 1 {
    let a = yp[t].to_doubles()
    let b = yr[t].to_doubles()
    assert_true((a[0] - b[0]).abs() < 1.0e-10 && (a[1] - b[1]).abs() < 1.0e-10)
  }

  // TestTimeMemory decreases prediction error online
  let ttm = @ssm.TestTimeMemory::new(2, inner_lr=0.2)
  let kk = @jax_spec.Tensor::from_array([1.0, 0.0], shape=[2])
  let vv = @jax_spec.Tensor::from_array([2.0, 3.0], shape=[2])
  let t_outs = ttm.forward_seq([kk, kk, kk], [vv, vv, vv])
  let e0 = (t_outs[0].to_doubles()[0] - 2.0).abs()
  let e2 = (t_outs[2].to_doubles()[0] - 2.0).abs()
  assert_true(e2 < e0)

  // KAN symbolic distillation
  let k = @kan.KanLinear::new(1, 1, degree=2)
  let (arena, exprs) = @kan.distill_symbolic(k, var_names=["x"])
  assert_eq(exprs.length(), 1)
  let _ = arena.to_infix(exprs[0])

  // AutoNCP wiring polarity & structure
  let w = @lnn.auto_ncp(sensory=2, inter=3, command=2, motor=1, seed=7UL)
  assert_eq(w.total_neurons(), 8)
  assert_true(w.edge_count() > 0)
  for pol in w.adjacency {
    assert_true(pol == -1 || pol == 0 || pol == 1)
  }

  // SNN strict binary forward {0, 1} + non-zero surrogate backward
  let v = @jax_spec.Tensor::from_array([0.2, 1.0, 1.8], shape=[3])
  let sp = @snn.spike_fn(v, threshold=1.0, surrogate=FastSigmoid).to_doubles()
  assert_true(sp[0] == 0.0 && sp[1] == 1.0 && sp[2] == 1.0)
  let sg = @moonjax.grad(
    z => @snn.spike_fn(z, threshold=1.0, surrogate=FastSigmoid).sum(),
    v,
  ).to_doubles()
  assert_true(sg[1] > 0.9 && sg[0] > 0.0 && sg[2] > 0.0)

  // ControlNetZeroConv & SpacetimeDiTBlock exact zero initial residual
  let cz = @gen.ControlNetZeroConv::new(2)
  let gx = @jax_spec.Tensor::from_array([1.5, -2.5], shape=[1, 2])
  let cz_out = @dl_mod.Module::forward(cz, gx).to_doubles()
  assert_true(cz_out[0] == 0.0 && cz_out[1] == 0.0)
  let dit = @gen.SpacetimeDiTBlock::new(2)
  let dit_out = @dl_mod.Module::forward(dit, gx).to_doubles()
  assert_true(
    (dit_out[0] - 1.5).abs() < 1.0e-12 && (dit_out[1] + 2.5).abs() < 1.0e-12,
  )

  // DiffOptLayer KKT implicit gradient
  let c = @jax_spec.Tensor::from_array([1.0, 2.0], shape=[2])
  let g_opt = @moonjax.grad(
    cv => {
      @sci.diff_opt_eq_qp([[2.0, 0.0], [0.0, 2.0]], [[1.0, 1.0]], [1.0], cv).sum()
    },
    c,
  ).to_doubles()
  assert_true(g_opt.length() == 2 && !g_opt[0].is_nan())
}

///|
test "arch DETR Hungarian, opt RGD 50-step orthogonality, QLoRA, DPO, compress, and auto MAML" {
  let matched = @arch.detr_bipartite_match([[1.0, 10.0], [10.0, 2.0]])
  assert_eq(matched, [(0, 0), (1, 1)])

  // 50-step Riemannian Cayley retraction preserves W^T W = I to < 1e-10
  let mut w_orth = @jax_spec.Tensor::from_array([1.0, 0.0, 0.0, 1.0], shape=[
    2, 2,
  ])
  let g_step = @jax_spec.Tensor::from_array([0.3, -0.7, 0.9, 0.2], shape=[2, 2])
  for _s = 0; _s < 50; _s = _s + 1 {
    w_orth = @opt.rgd_orthogonal(w_orth, g_step, lr=0.1)
  }
  let gram = w_orth.transpose().matmul(w_orth).to_doubles()
  assert_true((gram[0] - 1.0).abs() < 1.0e-10)
  assert_true(gram[1].abs() < 1.0e-10)
  assert_true(gram[2].abs() < 1.0e-10)
  assert_true((gram[3] - 1.0).abs() < 1.0e-10)

  // QLoRA 4-bit quantized base + trainable low-rank adapter
  let bw = @jax_spec.Tensor::from_array([0.5, -0.3, 0.8, -0.2], shape=[2, 2])
  let ql = @opt.QloraLinear::from_weight(bw, rank=1)
  let qx = @jax_spec.Tensor::from_array([1.0, 2.0], shape=[1, 2])
  assert_eq(ql.forward(qx).shape(), [1, 2])

  // DPO loss decreases when chosen reward margin increases
  let l_bad = @train.dpo_loss(
    @jax_spec.Tensor::scalar(-2.0),
    @jax_spec.Tensor::scalar(-1.0),
    @jax_spec.Tensor::scalar(-1.5),
    @jax_spec.Tensor::scalar(-1.5),
  ).item()
  let l_good = @train.dpo_loss(
    @jax_spec.Tensor::scalar(-1.0),
    @jax_spec.Tensor::scalar(-2.0),
    @jax_spec.Tensor::scalar(-1.5),
    @jax_spec.Tensor::scalar(-1.5),
  ).item()
  assert_true(l_good < l_bad)

  // 2:4 pruning enforces <= 2 nonzeros per 4-element block
  let pr = @compress.prune_2_4(
    @jax_spec.Tensor::from_array([0.1, 3.0, -2.0, 0.5, 4.0, -0.2, 0.3, -5.0], shape=[
      8,
    ]),
  ).to_doubles()
  let mut nz0 = 0
  let mut nz1 = 0
  for i = 0; i < 4; i = i + 1 {
    if pr[i] != 0.0 {
      nz0 = nz0 + 1
    }
    if pr[4 + i] != 0.0 {
      nz1 = nz1 + 1
    }
  }
  assert_true(nz0 <= 2 && nz1 <= 2)

  // IBP robustness certificate & pure MoonBit AOT export
  assert_true(
    @compress.verify_linear_ibp_robustness(
      [2.0, 0.0],
      1.0,
      [0.0, 0.0],
      0.0,
      [1.0, 0.0],
      eps=0.2,
    ),
  )
  assert_true(
    !@compress.verify_linear_ibp_robustness(
      [2.0, 0.0],
      0.0,
      [0.0, 0.0],
      0.0,
      [0.1, 0.0],
      eps=0.5,
    ),
  )
  let src = @compress.to_moonbit_source("tiny_head", [[1.0, -2.0]], [0.5])
  assert_true(src.contains("pub fn tiny_head"))

  // MAML 3-step adaptation reduces task loss sharply
  let target = @jax_spec.Tensor::from_array([2.0, -3.0], shape=[2])
  let task_loss = fn(
    p : @jax_spec.Tensor,
  ) -> @jax_spec.Tensor raise @jax_spec.Refused {
    let d = p - target
    (d * d).sum()
  }
  let p0 = @jax_spec.Tensor::zeros([2])
  let l0 = task_loss(p0).item()
  let p_ad = @auto.maml_adapt(task_loss, p0, inner_lr=0.25, steps=3)
  let l1 = task_loss(p_ad).item()
  assert_true(l1 < 0.2 * l0)
}

///|
struct BigMockSource {
  total_len : Int64
  shard_offset : Int64
  shard : Bytes
}

///|
impl @slice.ByteSource for BigMockSource with fn length(self) {
  self.total_len
}

///|
impl @slice.ByteSource for BigMockSource with fn read_at(self, offset, dst) {
  let rel = offset - self.shard_offset
  if rel < 0L || rel + dst.length().to_int64() > self.shard.length().to_int64() {
    raise @slice.Refused::Truncated(
      offset~,
      need=dst.length(),
      avail=self.shard.length(),
    )
  }
  let base = rel.to_int()
  dst.copy_from(self.shard[base:base + dst.length()])
  dst.length()
}

///|
test "moontile FlashAttn specs/swizzle verification and moonvar 64-bit ShardedTensorDataset" {
  let q = @jax_spec.Tensor::from_array([0.2, -0.5, 0.8, 0.1, -0.3, 0.7], shape=[
    3, 2,
  ])
  let k = @jax_spec.Tensor::from_array([0.5, 0.3, -0.2, 0.9, 0.4, -0.6], shape=[
    3, 2,
  ])
  let v = @jax_spec.Tensor::from_array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0], shape=[
    3, 2,
  ])
  let dense = @attn.scaled_dot_product_attn(q, k, v, causal=false).to_doubles()
  let (fused, spec) = @attn.flash_attn_fused(
    q,
    k,
    v,
    block_size=2,
    causal=false,
  )
  let fused_d = fused.to_doubles()
  for i = 0; i < dense.length(); i = i + 1 {
    assert_true((dense[i] - fused_d[i]).abs() < 1.0e-11)
  }
  match spec.op {
    @tile_kernel.TileOp::FlashAttn(seq_len~, head_dim~) => {
      assert_eq(seq_len, 3)
      assert_eq(head_dim, 2)
    }
    _ => fail("expected FlashAttn TileOp")
  }
  let (fused_c, _) = @attn.flash_attn_fused(q, k, v, block_size=2, causal=true)
  let dense_c = @attn.scaled_dot_product_attn(q, k, v, causal=true).to_doubles()
  let fc_d = fused_c.to_doubles()
  for i = 0; i < dense_c.length(); i = i + 1 {
    assert_true((dense_c[i] - fc_d[i]).abs() < 1.0e-11)
  }
  assert_true(@attn.verify_flash_tile_bank_free(block_rows=8, head_dim=8))

  // ShardedTensorDataset: OnDemand & Lazy(cache_limit=2)
  let t0 = @jax_spec.Tensor::from_array([1.0, 2.0, 3.0, 4.0], shape=[2, 2])
  let t1 = @jax_spec.Tensor::from_array([5.0, 6.0, 7.0, 8.0], shape=[2, 2])
  let t2 = @jax_spec.Tensor::from_array([9.0, 10.0, 11.0, 12.0], shape=[2, 2])
  let b0 = @data.encode_tensor_shard(t0)
  let b1 = @data.encode_tensor_shard(t1)
  let b2 = @data.encode_tensor_shard(t2)
  let buf = Buffer()
  buf.write_bytesview(b0)
  buf.write_bytesview(b1)
  buf.write_bytesview(b2)
  let blob = buf.to_bytes()
  let entries = [
    @dataset.ShardEntry::new(0L, b0.length()),
    @dataset.ShardEntry::new(b0.length().to_int64(), b1.length()),
    @dataset.ShardEntry::new(
      (b0.length() + b1.length()).to_int64(),
      b2.length(),
    ),
  ]
  let od = @data.ShardedTensorDataset::from_bytes(
    blob[:],
    entries,
    [2, 2],
    policy=@dataset.LoadPolicy::OnDemand,
  )
  assert_eq(od[1].to_doubles(), [5.0, 6.0, 7.0, 8.0])
  assert_eq(od.cached_count(), 0)
  assert_eq(od.load_count(), 1)

  let lz = @data.ShardedTensorDataset::from_bytes(
    blob[:],
    entries,
    [2, 2],
    policy=@dataset.LoadPolicy::Lazy(cache_limit=2),
  )
  let _ = lz[0]
  let _ = lz[1]
  assert_eq(lz.load_count(), 2)
  let _ = lz[0]
  assert_eq(lz.load_count(), 2)
  let _ = lz[2]
  assert_eq(lz.cached_count(), 2)
  lz.evict_cache()
  assert_eq(lz.cached_count(), 0)

  // >2 GiB 64-bit random offset read via ByteSource
  let big_off = 4_294_967_296L
  let big_src : BigMockSource = {
    total_len: 5_000_000_000L,
    shard_offset: big_off,
    shard: b2,
  }
  let big_ds = @data.ShardedTensorDataset::from_source(
    big_src,
    [@dataset.ShardEntry::new(big_off, b2.length())],
    [2, 2],
  )
  assert_eq(big_ds.source_length(), 5_000_000_000L)
  assert_eq(big_ds[0].to_doubles(), [9.0, 10.0, 11.0, 12.0])
}
