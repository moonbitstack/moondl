///|
/// Builds the symbolic PDE residual `d^order u / d(var_name)^order - rhs`
/// using `moonsym/cas::diff`.
pub fn symbolic_pde_residual(
  arena : @symexpr.SymArena,
  u : @symexpr.ExprId,
  order : Int32,
  var_name : String,
  rhs : @symexpr.ExprId,
) -> @symexpr.ExprId {
  let mut cur = u
  for i = 0; i < order.to_int(); i = i + 1 {
    cur = @symcas.diff(arena, cur, var_name)
  }
  arena.sub(cur, rhs)
}

///|
/// Evaluates the mean squared symbolic PINN residual over a 1D `@moonjax/spec.Tensor` grid.
pub fn eval_symbolic_pinn_loss(
  arena : @symexpr.SymArena,
  residual : @symexpr.ExprId,
  var_name : String,
  grid : @jax_spec.Tensor,
) -> Double raise @jax_spec.Refused {
  let pts = grid.to_doubles()
  if pts.length() == 0 {
    raise @jax_spec.InvalidArgument("eval_symbolic_pinn_loss: empty grid")
  }
  let env : Map[String, Double] = Map([])
  let mut sum_sq = 0.0
  for x in pts {
    env[var_name] = x
    let r = arena.eval(residual, env)
    sum_sq = sum_sq + r * r
  }
  sum_sq / pts.length().to_double()
}
