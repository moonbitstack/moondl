// Copyright 2026 Leo Cheng
// SPDX-License-Identifier: Apache-2.0

///|
fn dl_approx(a : Double, b : Double, tol~ : Double = 1.0e-4) -> Bool {
  (a - b).abs() <= tol
}

///|
test "Wave5 moondl: vision, fusion, s4d, rvq, probe, dp-sgd, continual, losses, sched, arch" {
  // Kornia soft_argmax2d centered peak at (0.0, 0.0)
  let hm = @jax_spec.Tensor::from_array(
    [0.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 0.0],
    shape=[1, 1, 3, 3],
  )
  let (ex, ey) = @nn.soft_argmax2d(hm)
  assert_true(dl_approx(ex.item(), 0.0, tol=1.0e-3))
  assert_true(dl_approx(ey.item(), 0.0, tol=1.0e-3))

  // Feature fusion BiFpn / SeBlock / Cbam / Eca
  let a = @jax_spec.Tensor::from_array([1.0, 2.0, 3.0, 4.0], shape=[1, 4])
  let b = @jax_spec.Tensor::from_array([5.0, 6.0, 7.0, 8.0], shape=[1, 4])
  let bifpn = @nn.BiFpn::new(2)
  let fused = @nn.FeatureFusion::fuse(bifpn, [a, b])
  assert_true(dl_approx(fused.to_doubles()[0], 3.0, tol=1.0e-3))
  assert_eq(@nn.SeBlock::new(4).forward(a).shape(), [1, 4])
  assert_eq(@nn.Eca::new(4).forward(a).shape(), [1, 4])
  assert_eq(@nn.Cbam::new(4).forward(a).shape(), [1, 4])

  // S4D diagonal SSM SequenceLayer
  let s4 = @ssm.S4d::new(4, dt=0.1, scheme=@ssm.Bilinear)
  let st0 = @dl_mod.SequenceLayer::init_state(s4, 1)
  let (ys, _) = @dl_mod.SequenceLayer::forward_seq(s4, [a, b], st0)
  assert_eq(ys.length(), 2)
  assert_eq(ys[1].shape(), [1, 4])

  // RVQ Codec: MSE monotonically non-increasing with stage count
  let rvq = @gen.RvqCodec::new(4, 8, 4)
  let latent = @jax_spec.Tensor::from_array([0.8, -0.4, 0.3, 0.7])
  let (_, _, mse1) = rvq.quantize(latent, active_stages=1)
  let (idx4, rec4, mse4) = rvq.quantize(latent, active_stages=4)
  assert_true(mse4 <= mse1 + 1.0e-12)
  assert_eq(rvq.decode(idx4).shape(), rec4.shape())

  // Integrated gradients completeness axiom: sum(IG(x)) ~= f(x) - f(0)
  let base = @jax_spec.Tensor::from_array([0.0, 0.0])
  let pt = @jax_spec.Tensor::from_array([2.0, 3.0])
  let ig = @dl_mod.integrated_grads(t => (t * t).sum(), pt, base, steps=32)
  assert_true(dl_approx(ig.sum().item(), 13.0, tol=1.0e-3))

  // DP-SGD clipping guarantees ||g|| <= max_norm
  let big_g = @jax_spec.Tensor::from_array([30.0, 40.0])
  let clipped = @dist.clip_sample_grad(big_g, 5.0).to_doubles()
  assert_true(
    dl_approx(
      (clipped[0] * clipped[0] + clipped[1] * clipped[1]).sqrt(),
      5.0,
      tol=1.0e-6,
    ),
  )
  let rdp = @dist.RdpAccountant::new(alpha=2.0)
  rdp.step(0.01, 1.0)
  assert_true(rdp.epsilon() > 0.0)
  let avg_w = @dist.fed_avg([a, b], [1.0, 3.0])
  assert_true(dl_approx(avg_w.to_doubles()[0], 4.0, tol=1.0e-6))

  // Continual learning EWC & LwF
  let ewc = @train.Ewc::new(base, @jax_spec.Tensor::ones([2]), lambda=10.0)
  assert_true(dl_approx(ewc.penalty(pt).item(), 65.0, tol=1.0e-6))
  assert_true(@train.lwf_loss(pt, pt).item() > 0.0)

  // Vision/alignment losses
  assert_true(@train.charbonnier_loss(a, a).item() < 1.0e-2)
  assert_true(@train.tv_loss(a).item() == 0.0)
  assert_true(
    @train.dice_loss(
      @jax_spec.Tensor::from_array([1.0, 0.0]),
      @jax_spec.Tensor::from_array([1.0, 0.0]),
    ).item() <
    1.0e-4,
  )
  assert_true(
    @train.focal_loss(
      @jax_spec.Tensor::from_array([2.0, -2.0]),
      @jax_spec.Tensor::from_array([1.0, 0.0]),
    ).item() >=
    0.0,
  )
  assert_true(
    @train.info_nce_loss(
      @jax_spec.Tensor::from_array([1.0, 0.0, 0.0, 1.0], shape=[2, 2]),
    ).item() >=
    0.0,
  )
  assert_true(
    @train.kto_loss(
      @jax_spec.Tensor::from_array([1.0]),
      @jax_spec.Tensor::from_array([0.0]),
      true,
    ).item() <
    0.5,
  )

  // Opt schedules + AccumGrad
  assert_true(dl_approx(@opt.linear_decay_lr(1.0, 5, 10), 0.5))
  assert_true(@opt.one_cycle_lr(1.0, 3, 10) > 0.5)
  assert_true(dl_approx(@opt.cosine_restarts_lr(1.0, 0, 10), 1.0))
  let accum = @opt.AccumGrad::new(steps=2)
  assert_true(accum.push([("w", a)]) is None)
  let out_g = accum.push([("w", b)])
  match out_g {
    Some(gs) => assert_true(dl_approx(gs[0].1.to_doubles()[0], 3.0))
    None => fail("expected averaged grads on 2nd push")
  }

  // Differentiable volume compositing
  let (col, dep) = @sci.volume_composite(
    @jax_spec.Tensor::ones([4, 3]),
    @jax_spec.Tensor::ones([4]),
    @jax_spec.Tensor::from_array([0.5, 0.5, 0.5, 0.5]),
  )
  assert_eq(col.shape(), [3])
  assert_true(dep.item() > 0.0)

  // New architectures: cls, seg, det (RtDetr Hungarian via moongraph), nlp, ts, audio
  assert_eq(@arch.LeNet5::new(4, 3).forward(a).shape(), [1, 3])
  assert_eq(@arch.ConvNeXtV2::new(4).forward(a).shape(), [1, 4])
  assert_eq(@arch.MobileNetV4::new(4).forward(a).shape(), [1, 4])
  assert_eq(@arch.UNet::new(4, 8, 2).forward(a).shape(), [1, 2])
  assert_eq(@arch.BiSeNet::new(4, 8, 2).forward(a).shape(), [1, 2])
  let (yc, yb) = @arch.YoloDet::new(4, 3).forward(a)
  assert_eq(yc.shape(), [1, 3])
  assert_eq(yb.shape(), [1, 4])
  let (_, _, ym) = @arch.YoloSeg::new(4, 3, num_protos=5).forward(a)
  assert_eq(ym.shape(), [1, 5])
  let rtdetr = @arch.RtDetr::new(4, 3)
  let assign = rtdetr.match_queries([[1.0, 9.0], [8.0, 2.0]])
  assert_eq(assign, [(0, 0), (1, 1)])
  let (mlm, nsp) = @arch.Bert::new(4, 10).forward(a)
  assert_eq(mlm.shape(), [1, 10])
  assert_eq(nsp.shape(), [1, 2])
  let (bs, be) = @arch.Bidaf::new(4).forward(a)
  assert_eq(bs.shape(), [1, 1])
  assert_eq(be.shape(), [1, 1])
  assert_eq(@arch.PatchTst::new(4, 8, 2).forward(a).shape(), [1, 2])
  assert_eq(@arch.ITransformer::new(4, 8, 2).forward(a).shape(), [1, 2])
  assert_eq(@arch.TimesNet::new(4, 2).forward(a).shape(), [1, 2])
  let (nb_bc, nb_fc) = @arch.NBeats::new(4, 8, 2).forward(a)
  assert_eq(nb_bc.shape(), [1, 4])
  assert_eq(nb_fc.shape(), [1, 2])
  assert_eq(@arch.Conformer::new(4).forward(a).shape(), [1, 4])
  assert_eq(@arch.WhisperArch::new(4, 12).forward(a).shape(), [1, 12])

  // Data: PipeLoader mid-epoch resume, pad_seq_collate, cutmix, mosaic_batch
  let ds = @data.TensorDataset::new(
    [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]],
    [0.0, 1.0, 0.0, 1.0],
  )
  let pl = @data.PipeLoader::new(ds, batch_size=1)
  let _ = pl.next_batch()
  let st = pl.state()
  let b2 = pl.next_batch()
  let pl2 = @data.PipeLoader::new(ds, batch_size=1)
  pl2.resume_from(st)
  let b2_resumed = pl2.next_batch()
  match (b2, b2_resumed) {
    (Some(x1), Some(x2)) =>
      assert_true(dl_approx(x1.0.to_doubles()[0], x2.0.to_doubles()[0]))
    _ => fail("expected resumed batch match")
  }
  let (padded, pmask) = @data.pad_seq_collate([[1.0, 2.0], [3.0]])
  assert_eq(padded.shape(), [2, 2])
  assert_eq(pmask.to_doubles(), [1.0, 1.0, 1.0, 0.0])
  let im1 = @jax_spec.Tensor::zeros([1, 4, 4])
  let im2 = @jax_spec.Tensor::ones([1, 4, 4])
  let (cm, lam) = @data.cutmix(im1, im2, y0=0, x0=0, y1=2, x1_end=2)
  assert_true(dl_approx(lam, 0.75))
  assert_true(dl_approx(cm.sum().item(), 4.0))
  let mos = @data.mosaic_batch(im1, im2, im2, im1)
  assert_eq(mos.shape(), [1, 8, 8])

  // Compress: real moonggml quant blocks, GPTQ, CROWN bounds, AOT MLP
  let w32 = Array::makei(32, i => (i.to_double() - 16.0) * 0.1)
  let qimg = @compress.quantize_ggml_blocks(w32[:])
  let dq = @compress.dequantize_ggml_blocks(qimg, 32)
  assert_eq(dq.length(), 32)
  let gw = @jax_spec.Tensor::from_array(
    [0.5, -0.3, 0.2, 0.8, -0.1, 0.4, -0.7, 0.6],
    shape=[2, 4],
  )
  let gq = @compress.gptq_quantize_4bit(gw, [1.0, 2.0, 0.5, 4.0])
  assert_eq(gq.shape(), [2, 4])
  let ((sl, bl), (su, bu)) = @compress.crown_relu_bounds(-1.0, 1.0)
  assert_true(
    dl_approx(su, 0.5) && dl_approx(bu, 0.5) && bl == 0.0 && sl >= 0.0,
  )
  let aot_src = @compress.compile_aot_mlp("infer_mlp", [([[1.0, 0.0]], [0.5])])
  assert_true(aot_src.contains("pub fn infer_mlp"))

  // Module: TrainCtx::sow, ScanLayers, Input/Functional::from_io
  let ctx = @dl_mod.TrainCtx::new()
  ctx.sow("act", a)
  ctx.sow("act", b)
  assert_eq(ctx.get_sown("act").length(), 2)
  let lin = @nn.Linear::new(4, 4, seed=7UL)
  let scan_m = @dl_mod.ScanLayers::new(@dl_mod.layer(lin), 3, residual=true)
  assert_eq(@dl_mod.Module::forward(scan_m, a).shape(), [1, 4])
  let inp = @dl_mod.Input::new([1, 4])
  let fg = @dl_mod.Functional::from_io([inp], [("l0", @dl_mod.layer(lin), [])])
  assert_eq(@dl_mod.Module::forward(fg, a).shape(), [1, 4])

  // Train callbacks: NanGuard, PlateauLr, Checkpoint
  let ng = @train.NanGuard::new()
  assert_true(@train.Callback::on_epoch_end(ng, 0, 1.0))
  assert_false(@train.Callback::on_epoch_end(ng, 1, 0.0 / 0.0))
  let plr = @train.PlateauLr::new(0.1, factor=0.5, patience=2)
  let _ = @train.Callback::on_epoch_end(plr, 0, 1.0)
  let _ = @train.Callback::on_epoch_end(plr, 1, 1.0)
  let _ = @train.Callback::on_epoch_end(plr, 2, 1.0)
  assert_true(dl_approx(plr.lr, 0.05))
  let ck = @train.Checkpoint::new()
  let _ = @train.Callback::on_epoch_end(ck, 0, 2.0)
  let _ = @train.Callback::on_epoch_end(ck, 1, 0.5)
  assert_eq(ck.best_epoch, 1)
}
