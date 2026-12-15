///|
test "save_safetensors and load_safetensors round-trip tensors and metadata" {
  let w = @jax_spec.Tensor::from_array([1.25, -2.5, 3.75, 0.5], shape=[2, 2])
  let b = @jax_spec.Tensor::from_array([0.1, -0.2], shape=[2])
  let meta : Map[String, String] = { "framework": "moondl" }
  let bytes = @export.save_safetensors(
    [("layer0.weight", w), ("layer0.bias", b)],
    metadata=meta,
  )
  let (loaded, out_meta) = @export.load_safetensors(bytes[:])
  assert_eq(out_meta.get("framework"), Some("moondl"))
  let lw = loaded.get("layer0.weight").unwrap()
  let lb = loaded.get("layer0.bias").unwrap()
  assert_eq(lw.shape(), [2, 2])
  assert_eq(lb.shape(), [2])
  let wv = lw.to_doubles()
  assert_true((wv[0] - 1.25).abs() < 1.0e-12)
  assert_true((wv[1] + 2.5).abs() < 1.0e-12)
  assert_true((wv[2] - 3.75).abs() < 1.0e-12)
  assert_true((wv[3] - 0.5).abs() < 1.0e-12)
}

///|
test "load_safetensors rejects corrupt header" {
  let bad = b"not-a-safetensors"[:]
  let r : Result[
    (Map[String, @jax_spec.Tensor], Map[String, String]),
    @jax_spec.Refused,
  ] = Ok(@export.load_safetensors(bad)) catch { e => Err(e) }
  assert_true(r is Err(_))
}
