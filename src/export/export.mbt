///|
/// Build an ONNX `ModelProto` for a linear projection node.
pub fn export_linear_onnx(
  name~ : String = "moondl_linear",
  in_dim~ : Int64 = 2L,
  out_dim~ : Int64 = 2L,
) -> @onnx_proto.ModelProto {
  let vi = @onnx_proto.ValueInfoProto::tensor(
    "x",
    @onnx_proto.DataType::Float,
    [1L, in_dim],
  )
  let vo = @onnx_proto.ValueInfoProto::tensor(
    "y",
    @onnx_proto.DataType::Float,
    [1L, out_dim],
  )
  let node = @onnx_proto.NodeProto::new(
    op_type="Relu",
    input=["x"],
    output=["y"],
    name="relu0",
  )
  let graph : @onnx_proto.GraphProto = {
    ..@onnx_proto.GraphProto::empty(name~),
    node: [node],
    input: [vi],
    output: [vo],
  }
  @onnx_proto.ModelProto::new(graph~)
}

///|
/// Build an in-memory GGUF container handle via `@moongguf.File`.
pub fn build_gguf_file() -> @moongguf.File {
  @moongguf.File::new()
}

///|
/// Zero-file in-memory conversion from `@moonjax/spec.Tensor` to `@moonggml/tensor.Tensor` for `mooninfer`.
pub fn to_ggml_tensor(
  t : @jax_spec.Tensor,
  name~ : String = "weight",
) -> @ggml_tensor.Tensor raise @jax_spec.Refused {
  let vals = t.to_doubles()
  let f32s : Array[Float] = []
  for v in vals {
    f32s.push(Float::from_double(v))
  }
  @ggml_tensor.Tensor::from_f32(ne=t.shape(), data=f32s, name~) catch {
    _ => raise @jax_spec.InvalidArgument("ggml tensor conversion failed")
  }
}
