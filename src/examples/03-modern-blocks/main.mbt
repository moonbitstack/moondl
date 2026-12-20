///|
fn main {
  try {
    let x = @jax_spec.Tensor::ones([2, 8])
    let rope_x = @moondl.apply_rope(x)
    let gqa = @moondl.GroupedQueryAttn::new(
      8,
      num_heads=4,
      num_kv_heads=2,
      causal=true,
    )
    let attn_out = @moondl.Module::forward(gqa, rope_x)
    let ssm = @moondl.SelectiveSsm::new(4)
    let ssm_out = ssm.forward_seq([@jax_spec.Tensor::ones([1, 4])])
    let kan = @moondl.BSplineKanLinear::new(4, 2)
    let kan_out = @moondl.Module::forward(kan, ssm_out[0])
    let don = @moondl.DeepONet::new(4, 2, latent_dim=4)
    let don_out = don.eval(
      @jax_spec.Tensor::ones([2, 4]),
      @jax_spec.Tensor::ones([3, 2]),
    )
    println(
      "03-modern-blocks OK: gqa_len=\{attn_out.shape().length()}, kan_len=\{kan_out.shape().length()}, deeponet_rows=\{don_out.shape()[0]}",
    )
  } catch {
    _ => abort("03-modern-blocks failed")
  }
}
