///|
test "Mla decoupled RoPE compresses KV latent and runs causal forward" {
  let mla = @attn.Mla::new(8, latent_dim=2, rope_dim=4, seed=7UL)
  let x = @jax_spec.Tensor::from_array(
    Array::makei(4 * 8, i => (i.to_double() - 16.0) * 0.05),
    shape=[4, 8],
  )
  let (out, c_kv, kr) = mla.forward_decoupled(x, causal=true)
  assert_eq(out.shape(), [4, 8])
  assert_eq(c_kv.shape(), [4, 2])
  assert_eq(kr.shape(), [4, 4])
}

///|
test "AuxFreeRouter conserves total load and steers biases toward balance" {
  let router = @moe.AuxFreeRouter::new(3, top_k=1, bias_lr=0.5)
  // Skewed logits strongly favoring expert 0
  let logits = @jax_spec.Tensor::from_array(
    [1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
    shape=[3, 3],
  )
  let (_w1, loads1) = router.route(logits, update_bias=true)
  assert_eq(loads1[0] + loads1[1] + loads1[2], 3)
  assert_eq(loads1[0], 3)
  // Expert 0 bias decreased, experts 1 and 2 increased
  assert_true(router.biases[0] < 0.0)
  assert_true(router.biases[1] > 0.0)
  assert_true(router.biases[2] > 0.0)
}

///|
test "apply_mrope reduces exactly to apply_rope when coords match" {
  let x = @jax_spec.Tensor::from_array(
    Array::makei(4 * 6, i => (i.to_double() + 1.0) * 0.1),
    shape=[4, 6],
  )
  let pos = [0, 1, 2, 3]
  let r1 = @nn.apply_rope(x)
  let rm = @nn.apply_mrope(x, pos[:], pos[:], pos[:])
  let a = r1.to_doubles()
  let b = rm.to_doubles()
  for i = 0; i < a.length(); i = i + 1 {
    assert_true((a[i] - b[i]).abs() < 1.0e-12)
  }
}

///|
test "apply_yarn_rope scales norms when scale > 1" {
  let x = @jax_spec.Tensor::from_array([1.0, 0.0, 0.0, 1.0], shape=[1, 4])
  let y = @nn.apply_yarn_rope(x, scale=4.0)
  let d = y.to_doubles()
  let norm_sq = d[0] * d[0] + d[1] * d[1] + d[2] * d[2] + d[3] * d[3]
  assert_true(norm_sq > 2.0)
}

///|
test "SequencePacker + flash_attn_varlen matches independent per-segment attention" {
  let s1 = @jax_spec.Tensor::from_array([0.2, 0.1, 0.5, -0.3], shape=[2, 2])
  let s2 = @jax_spec.Tensor::from_array([0.4, -0.2, 0.1, 0.7, -0.5, 0.3], shape=[
    3, 2,
  ])
  let packed = @data.SequencePacker::pack([[1.0, 2.0], [3.0, 4.0, 5.0]])
  assert_eq(packed.cu_seqlens, [0, 2, 5])
  assert_eq(packed.position_ids, [0, 1, 0, 1, 2])
  assert_eq(packed.total_len(), 5)
  let all = @jax_spec.concat([s1, s2], axis=0)
  let varlen = @attn.flash_attn_varlen(
    all,
    all,
    all,
    packed.cu_seqlens[:],
    block_size=2,
    causal=true,
  )
  let ref1 = @attn.flash_attn_tiled(s1, s1, s1, block_size=2, causal=true)
  let ref2 = @attn.flash_attn_tiled(s2, s2, s2, block_size=2, causal=true)
  let expected = @jax_spec.concat([ref1, ref2], axis=0)
  let va = varlen.to_doubles()
  let ea = expected.to_doubles()
  for i = 0; i < va.length(); i = i + 1 {
    assert_true((va[i] - ea[i]).abs() < 1.0e-12)
  }
}

///|
test "neftune_embed is identity in eval mode and perturbs in train mode" {
  let e = @jax_spec.Tensor::from_array([1.0, 2.0, 3.0, 4.0], shape=[2, 2])
  let eval_out = @train.neftune_embed(e, alpha=5.0, training=false)
  let train_out = @train.neftune_embed(e, alpha=5.0, training=true, seed=9UL)
  let ev = e.to_doubles()
  let eo = eval_out.to_doubles()
  let to = train_out.to_doubles()
  let mut diff_sum = 0.0
  for i = 0; i < ev.length(); i = i + 1 {
    assert_eq(ev[i], eo[i])
    diff_sum = diff_sum + (ev[i] - to[i]).abs()
  }
  assert_true(diff_sum > 0.0)
}

///|
test "moonknob TrainConfig/OptConfig/AutoConfig resolve and reject invalid values" {
  let tc = @train.TrainConfig::resolve({
    epochs: 5,
    batch_size: 16,
    grad_accum_steps: 2,
    max_grad_norm: 0.5,
    patience: 3,
    seed: 99UL,
  })
  assert_eq(tc.epochs, 5)
  assert_eq(tc.batch_size, 16)
  assert_eq(@train.TrainConfig::schema().length(), 6)
  let bad : Result[@train.OptConfig, @jax_spec.Refused] = Ok(
    @train.OptConfig::resolve({
      lr: -0.1,
      weight_decay: 0.01,
      beta1: 0.9,
      beta2: 0.999,
      eps: 1.0e-8,
    }),
  ) catch {
    e => Err(e)
  }
  assert_true(bad is Err(_))
  let ac = @train.AutoConfig::resolve(@train.AutoConfig::default())
  assert_eq(ac.trials, 16)
}

///|
test "mlstm_step and rwkv7_step update associative matrix states" {
  let st0 = @ssm.MLstmState::zero(2)
  let (o1, st1) = @ssm.mlstm_step(
    st0,
    [1.0, 0.0][:],
    [1.0, 0.0][:],
    [2.0, 3.0][:],
    0.0,
    0.0,
  )
  assert_eq(o1.length(), 2)
  assert_true((o1[0] - 2.0).abs() < 1.0e-9)
  assert_true((o1[1] - 3.0).abs() < 1.0e-9)
  let _ = st1
  let (ro, rs) = @ssm.rwkv7_step(
    [0.0, 0.0, 0.0, 0.0],
    2,
    [0.9, 0.9][:],
    [0.1, 0.1][:],
    [1.0, 0.0][:],
    [4.0, 5.0][:],
    [1.0, 0.0][:],
  )
  assert_eq(rs.length(), 4)
  assert_true((ro[0] - 4.0).abs() < 1.0e-9)
  assert_true((ro[1] - 5.0).abs() < 1.0e-9)
}

///|
test "ot_cfm_loss and heun_flow_sample recover constant velocity transport" {
  let x0 = @jax_spec.Tensor::from_array([0.0, 0.0], shape=[1, 2])
  let x1 = @jax_spec.Tensor::from_array([2.0, -4.0], shape=[1, 2])
  let vel = fn(
    _x : @jax_spec.Tensor,
    _t : Double,
  ) -> @jax_spec.Tensor raise @jax_spec.Refused {
    @jax_spec.Tensor::from_array([2.0, -4.0], shape=[1, 2])
  }
  let loss = @gen.ot_cfm_loss(x0, x1, 0.5, vel)
  assert_true(loss.item().abs() < 1.0e-12)
  let se = @gen.euler_flow_sample(x0, 4, vel).to_doubles()
  let sh = @gen.heun_flow_sample(x0, 4, vel).to_doubles()
  assert_true((se[0] - 2.0).abs() < 1.0e-9)
  assert_true((sh[1] + 4.0).abs() < 1.0e-9)
}

///|
test "spinquant_rotate preserves L2 norm and model_soup_uniform averages checkpoints" {
  let w = @jax_spec.Tensor::from_array([10.0, 0.0, 0.0, 10.0], shape=[2, 2])
  let r = @compress.spinquant_rotate(w)
  let wd = w.to_doubles()
  let rd = r.to_doubles()
  let mut nw = 0.0
  let mut nr = 0.0
  for i = 0; i < wd.length(); i = i + 1 {
    nw = nw + wd[i] * wd[i]
    nr = nr + rd[i] * rd[i]
  }
  assert_true((nw - nr).abs() < 1.0e-10)
  // Peak outlier suppressed by 45-degree rotation
  assert_true(rd[0].abs() < wd[0].abs())
  let m1 = @jax_spec.Tensor::from_array([1.0, 3.0], shape=[1, 2])
  let m2 = @jax_spec.Tensor::from_array([5.0, 7.0], shape=[1, 2])
  let soup = @compress.model_soup_uniform([m1, m2][:]).to_doubles()
  assert_true((soup[0] - 3.0).abs() < 1.0e-12)
  assert_true((soup[1] - 5.0).abs() < 1.0e-12)
}
