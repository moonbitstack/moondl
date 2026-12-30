///|
/// Statically compiled `Module` backed by an E-Graph-optimized `moonjax` `Jaxpr` and `@jax_jit.CompiledFn`.
/// Parameters are passed explicitly as traced `invars` so zero non-scalar literals escape into `Jaxpr`.
pub struct StaticModel {
  jaxpr : @jax_ir.Jaxpr
  param_keys : Array[String]
  param_vals : Array[@jax_spec.Tensor]
  compiled : @jax_jit.CompiledFn
}

///|
/// Trace `m` with explicit parameter `invars`, apply E-Graph stabilization + CSE + DCE, and bind a JIT runner.
pub fn[M : Module] to_static(
  m : M,
  in_shape : Array[Int32],
  dtype~ : @jax_spec.DType = F64,
) -> StaticModel raise @jax_spec.Refused {
  let sd = Module::split(m, prefix="m")
  let param_keys : Array[String] = []
  for k in sd.entries.keys() {
    param_keys.push(k)
  }
  param_keys.sort()
  let param_vals : Array[@jax_spec.Tensor] = []
  let param_roles : Array[Role] = []
  let avals : Array[@jax_spec.ShapedArray] = []
  for k in param_keys {
    let slot = sd.entries[k]
    param_vals.push(slot.value)
    param_roles.push(slot.role)
    avals.push(slot.value.aval())
  }
  avals.push(@jax_spec.ShapedArray::new(in_shape, dtype~))
  let n_params = param_keys.length()
  let jaxpr = @jax_trace.make_jaxpr(
      ins => {
        let tmp = StateDict::empty()
        for i = 0; i < n_params; i = i + 1 {
          tmp.insert(param_keys[i], param_roles[i], ins[i])
        }
        let rebuilt = Module::merge(m, tmp, prefix="m")
        [Module::forward(rebuilt, ins[n_params])]
      },
      avals,
    )
    .optimize_egraph()
    .cse()
    .dce()
  let compiled = @jax_jit.jit(ins => @jax_ir.eval_jaxpr(jaxpr, ins[:]))
  { jaxpr, param_keys, param_vals, compiled, }
}

///|
/// Run the captured static computation on an input tensor.
pub fn StaticModel::forward(
  self : StaticModel,
  x : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let args = self.param_vals.copy()
  args.push(x)
  self.compiled.call(args[:])[0]
}
