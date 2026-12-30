///|
test "D07: Conv3d, DwConv2d, ConvTranspose2d, pool, pixel_shuffle roundtrip, sppf, roi_align" {
  // Conv3d shape check
  let c3 = @nn.Conv3d::new(2, 3, 2, 2, 2, seed=7UL)
  let x5 = @jax_spec.Tensor::ones([1, 2, 4, 4, 4])
  let y5 = c3.forward_5d(x5)
  assert_eq(y5.shape(), [1, 3, 3, 3, 3])
  // DwConv2d shape check
  let dw = @nn.DwConv2d::new(2, 4, 3, stride=1, pad=1, seed=9UL)
  let x4 = @jax_spec.Tensor::from_array(
    Array::makei(1 * 2 * 4 * 4, fn(i) { i.to_double() }),
    shape=[1, 2, 4, 4],
  )
  assert_eq(dw.forward_4d(x4).shape(), [1, 4, 4, 4])
  // ConvTranspose2d shape check
  let ct = @nn.ConvTranspose2d::from_weight(
    @jax_spec.Tensor::ones([2, 3, 2, 2]),
    stride=2,
  )
  assert_eq(ct.forward_4d(x4).shape(), [1, 3, 8, 8])
  // Max/avg pool and adaptive pool
  let mp = @nn.max_pool_2d(x4, kernel=2, stride=2)
  assert_eq(mp.shape(), [1, 2, 2, 2])
  let ap = @nn.avg_pool_2d(x4, kernel=2, stride=2)
  assert_eq(ap.shape(), [1, 2, 2, 2])
  assert_true((ap.to_doubles()[0] - 2.5).abs() < 1.0e-12)
  let aap2 = @nn.adaptive_avg_pool_2d(x4, 1, 1)
  assert_eq(aap2.shape(), [1, 2, 1, 1])
  let x3 = @jax_spec.Tensor::ones([1, 2, 6])
  assert_eq(@nn.adaptive_avg_pool_1d(x3, 2).shape(), [1, 2, 2])
  // pixel_shuffle / pixel_unshuffle exact roundtrip
  let ps_in = @jax_spec.Tensor::from_array(
    Array::makei(1 * 4 * 2 * 2, fn(i) { (i + 1).to_double() }),
    shape=[1, 4, 2, 2],
  )
  let ps_out = @nn.pixel_shuffle(ps_in, 2)
  assert_eq(ps_out.shape(), [1, 1, 4, 4])
  let rt = @nn.pixel_unshuffle(ps_out, 2)
  assert_eq(rt.shape(), [1, 4, 2, 2])
  for i = 0; i < 16; i = i + 1 {
    assert_true((rt.to_doubles()[i] - ps_in.to_doubles()[i]).abs() < 1.0e-12)
  }
  // SPPF channel expansion 4x
  assert_eq(@nn.sppf(x4, kernel=3).shape(), [1, 8, 4, 4])
  // RoI-Align
  let rois = @nn.roi_align(x4, [[0.0, 0.0, 0.0, 3.0, 3.0]], 2, 2)
  assert_eq(rois.shape(), [1, 2, 2, 2])
}

///|
test "D26: kan fit_r2_score, sparsity loss, and pruned symbolic distillation" {
  assert_true(
    (@kan.fit_r2_score([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) - 1.0).abs() < 1.0e-12,
  )
  assert_true(
    @kan.fit_r2_score([1.0, 2.0, 3.0], [2.0, 2.0, 2.0]).abs() < 1.0e-12,
  )
  let k = @kan.KanLinear::new(2, 1, degree=2)
  assert_true(@kan.kan_sparsity_loss(k) > 0.0)
  let (_arena, exprs) = @kan.distill_symbolic_pruned(
    k,
    var_names=["x", "y"],
    threshold=1.0,
  )
  assert_eq(exprs.length(), 1)
}

///|
test "D29: gan losses, gradient penalty, DcganGenerator, PatchGan, CondGan" {
  let d_real = @jax_spec.Tensor::from_array([2.0, 3.0], shape=[2, 1])
  let d_fake = @jax_spec.Tensor::from_array([-2.0, -1.0], shape=[2, 1])
  assert_true(
    @gen.gan_discriminator_loss(d_real, d_fake, objective=Vanilla) > 0.0,
  )
  assert_true(
    @gen.gan_discriminator_loss(d_real, d_fake, objective=LsGan) > 0.0,
  )
  assert_true(
    @gen.gan_discriminator_loss(d_real, d_fake, objective=Hinge) >= 0.0,
  )
  assert_true(
    @gen.gan_discriminator_loss(d_real, d_fake, objective=WganGp) < 0.0,
  )
  assert_true(@gen.gan_generator_loss(d_fake, objective=LsGan) > 0.0)
  assert_true(@gen.gradient_penalty([1.0, 1.0], lambda=10.0).abs() < 1.0e-12)
  assert_true(
    (@gen.gradient_penalty([2.0], lambda=10.0) - 10.0).abs() < 1.0e-12,
  )
  let g = @gen.DcganGenerator::new(4, hidden_dim=8, out_dim=6)
  let z = @jax_spec.Tensor::ones([2, 4])
  assert_eq(g.forward(z).shape(), [2, 6])
  let p = @gen.PatchGan::new(6, hidden_dim=8)
  assert_eq(p.forward(g.forward(z)).shape(), [2, 1])
  let cg = @gen.CondGan::new(4, 2, z_dim=3)
  let c = @jax_spec.Tensor::ones([2, 2])
  let gen_x = cg.generate(@jax_spec.Tensor::ones([2, 3]), c)
  assert_eq(gen_x.shape(), [2, 4])
  assert_eq(cg.discriminate(gen_x, c).shape(), [2, 1])
}

///|
test "D35: StdpTrace LTP/LTD and RStdpTrace reward modulation" {
  let st = @snn.StdpTrace::new(1, 1, a_plus=0.05, a_minus=0.04)
  let w_ltp = [0.5]
  // Pre fires before post -> LTP
  st.step(w_ltp, [1.0], [0.0])
  st.step(w_ltp, [0.0], [1.0])
  assert_true(w_ltp[0] > 0.5)
  st.reset()
  let w_ltd = [0.5]
  // Post fires before pre -> LTD
  st.step(w_ltd, [0.0], [1.0])
  st.step(w_ltd, [1.0], [0.0])
  assert_true(w_ltd[0] < 0.5)
  let rs = @snn.RStdpTrace::new(1, 1, a_plus=0.05, a_minus=0.04)
  let w_r = [0.5]
  rs.step(w_r, [1.0], [0.0], 0.0)
  rs.step(w_r, [0.0], [1.0], 1.0)
  assert_true(w_r[0] > 0.5)
}

///|
test "D42/D44: FasterRcnn, Detr, and ClipDualEncoder InfoNCE/SigLIP" {
  let fr = @arch.FasterRcnn::new(2, 3, pool_h=2, pool_w=2)
  let feat = @jax_spec.Tensor::ones([1, 2, 4, 4])
  let (rc, rb) = fr.forward_rois(feat, [[0.0, 0.0, 0.0, 3.0, 3.0]])
  assert_eq(rc.shape(), [1, 3])
  assert_eq(rb.shape(), [1, 4])
  let detr = @arch.Detr::new(4, 3)
  let (dc, db) = detr.forward(@jax_spec.Tensor::ones([2, 4]))
  assert_eq(dc.shape(), [2, 3])
  assert_eq(db.shape(), [2, 4])
  let matched = detr.match_targets([[1.0, 9.0], [9.0, 1.0]])
  assert_eq(matched, [(0, 0), (1, 1)])
  let clip = @arch.ClipDualEncoder::new(4, 4, embed_dim=4, log_temp=1.0)
  let img = @jax_spec.Tensor::from_array(
    [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
    shape=[2, 4],
  )
  let txt = @jax_spec.Tensor::from_array(
    [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
    shape=[2, 4],
  )
  assert_true(clip.info_nce_loss(img, txt) > 0.0)
  assert_true(clip.siglip_loss(img, txt) > 0.0)
}

///|
test "D50/D52/D65: PrefCollate, CTC/CIoU/SSIM/Lovasz losses, and MetaLearner" {
  let sp = @data.SequencePacker::pack([[1.0, 2.0], [3.0, 4.0, 5.0]])
  assert_eq(sp.segment_lengths(), [2, 3])
  let (ct, cm, rt, rm) = @data.pref_collate([
    @data.PrefSample::new([1.0, 2.0], [3.0]),
    @data.PrefSample::new([4.0], [5.0, 6.0, 7.0]),
  ])
  assert_eq(ct.shape(), [2, 2])
  assert_eq(cm.shape(), [2, 2])
  assert_eq(rt.shape(), [2, 3])
  assert_eq(rm.shape(), [2, 3])
  let a = @jax_spec.Tensor::from_array([1.0, 2.0, 3.0, 4.0], shape=[1, 4])
  let b = @jax_spec.Tensor::from_array([1.0, 2.0, 3.0, 4.0], shape=[1, 4])
  assert_true(@train.l1_loss(a, b).to_doubles()[0].abs() < 1.0e-12)
  assert_true(@train.smooth_l1_loss(a, b).to_doubles()[0].abs() < 1.0e-12)
  assert_true(@train.ssim_loss(a, b).abs() < 1.0e-12)
  let box_t = @jax_spec.Tensor::from_array([0.0, 0.0, 2.0, 2.0], shape=[1, 4])
  assert_true(@train.ciou_loss(box_t, box_t).abs() < 1.0e-6)
  let logits = @jax_spec.Tensor::from_array([2.0, -2.0], shape=[2, 1])
  let tgts = @jax_spec.Tensor::from_array([1.0, 0.0], shape=[2, 1])
  assert_true(@train.lovasz_hinge_loss(logits, tgts).abs() < 1.0e-12)
  let ce_logits = @jax_spec.Tensor::from_array([2.0, 0.0, 0.0, 2.0], shape=[
    2, 2,
  ])
  assert_true(@train.label_smoothing_ce(ce_logits, [0, 1]) > 0.0)
  // CTC loss on 3x2 log-probs for target [1]
  let lp = @jax_spec.Tensor::from_array([-0.1, -2.3, -2.3, -0.1, -0.1, -2.3], shape=[
    3, 2,
  ])
  let ctc = @train.ctc_loss(lp, [1], blank=0)
  assert_true(ctc > 0.0 && ctc < 2.0)
  // MetaLearner (FOMAML, iMAML, Reptile) + MatchNet + RelNet
  let target = @jax_spec.Tensor::from_array([3.0, -2.0], shape=[2])
  let task_loss = fn(
    p : @jax_spec.Tensor,
  ) -> @jax_spec.Tensor raise @jax_spec.Refused {
    let d = p - target
    (d * d).sum()
  }
  let p0 = @jax_spec.Tensor::zeros([2])
  let l0 = task_loss(p0).to_doubles()[0]
  let imaml = @auto.MetaLearner::new(
    Imaml,
    inner_lr=0.1,
    meta_lr=0.2,
    inner_steps=5,
  )
  let p_after = imaml.meta_step([(task_loss, task_loss)], p0)
  assert_true(task_loss(p_after).to_doubles()[0] < l0)
  let mn = @auto.match_net_logits(
    @jax_spec.Tensor::from_array([1.0, 0.0], shape=[1, 2]),
    @jax_spec.Tensor::from_array([1.0, 0.0, 0.0, 1.0], shape=[2, 2]),
    [0, 1],
    num_classes=2,
  )
  assert_true(mn.to_doubles()[0] > mn.to_doubles()[1])
  assert_true(@auto.rel_net_score(p0, p0) > @auto.rel_net_score(p0, target))
}
