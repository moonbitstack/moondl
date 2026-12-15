///|
test "tune_lr_pso locates minimum learning rate via moonopt/bo" {
  let target_lr = 0.01
  let hpo = @train.tune_lr_pso(
    fn(lr : Double) -> Double {
      let d = @math.log10(lr) - @math.log10(target_lr)
      d * d
    },
    lr_min=1.0e-4,
    lr_max=1.0,
    n_particles=10,
    max_iter=15,
  )
  assert_true(hpo.best_lr >= 1.0e-4 && hpo.best_lr <= 1.0)
  assert_true(hpo.best_loss < 0.05)
}

///|
test "tune_lr_pso rejects invalid learning rate bounds" {
  let r : Result[@train.HpoResult, @jax_spec.Refused] = Ok(
    @train.tune_lr_pso(fn(lr) { lr }, lr_min=1.0, lr_max=0.1),
  ) catch {
    e => Err(e)
  }
  assert_true(r is Err(_))
}
