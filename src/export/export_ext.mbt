///|
/// Execute an export closure with `ctx.tracing = true` so dynamic routers never freeze single-batch branches.
pub fn[T] with_tracing_ctx(
  f : (@dl_mod.TrainCtx) -> T raise @jax_spec.Refused,
) -> T raise @jax_spec.Refused {
  let ctx = @dl_mod.TrainCtx::new(training=false, tracing=true)
  f(ctx)
}

///|
/// Zero-file in-memory handoff of a module's state dict straight into `@ggml_tensor.Tensor` map for `mooninfer`.
pub fn[M : @dl_mod.Module] export_to_ggml_tensors(
  model : M,
  prefix~ : String = "m",
) -> Map[String, @ggml_tensor.Tensor] raise @jax_spec.Refused {
  export_state_dict_ggml(@dl_mod.Module::split(model, prefix~))
}
