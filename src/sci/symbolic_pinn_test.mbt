///|
test "symbolic_pde_residual verifies u_xx + u = 0 for sin(x)" {
  let arena = @symexpr.SymArena::new()
  let x = arena.sym("x")
  let u = arena.sin(x)
  let rhs = arena.sub(arena.int(0L), u)
  let res = @sci.symbolic_pde_residual(arena, u, 2, "x", rhs)
  let grid = @jax_spec.Tensor::from_array([0.0, 0.5, 1.0, 1.5], shape=[4])
  let mse = @sci.eval_symbolic_pinn_loss(arena, res, "x", grid)
  assert_true(mse < 1.0e-10)

  let bad_u = arena.add(u, arena.pow(x, 2))
  let bad_rhs = arena.sub(arena.int(0L), bad_u)
  let bad_res = @sci.symbolic_pde_residual(arena, bad_u, 2, "x", bad_rhs)
  let bad_mse = @sci.eval_symbolic_pinn_loss(arena, bad_res, "x", grid)
  assert_true(bad_mse > 1.0)
}
