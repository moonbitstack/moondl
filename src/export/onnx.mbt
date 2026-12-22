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

///|
fn tensor_to_f32s(t : @jax_spec.Tensor) -> Array[Float] raise @jax_spec.Refused {
  let out : Array[Float] = []
  for v in t.to_doubles() {
    out.push(Float::from_double(v))
  }
  out
}

///|
fn shape_to_i64(sh : Array[Int32]) -> Array[Int64] {
  let out : Array[Int64] = []
  for d in sh {
    out.push(d.to_int64())
  }
  out
}

///|
/// Export a single `@nn.Linear` layer with real weight/bias initializers to ONNX `ModelProto`.
pub fn export_linear_layer_onnx(
  layer : @nn.Linear,
  name~ : String = "moondl_linear",
  batch_size~ : Int64 = 1L,
) -> @onnx_proto.ModelProto raise @jax_spec.Refused {
  export_mlp_onnx([layer], name~, batch_size~)
}

///|
/// Export a stack of `@nn.Linear` layers (ReLU between hidden layers) with real
/// `TensorProto` initializers to ONNX `ModelProto`.
pub fn export_mlp_onnx(
  layers : Array[@nn.Linear],
  name~ : String = "moondl_mlp",
  batch_size~ : Int64 = 1L,
) -> @onnx_proto.ModelProto raise @jax_spec.Refused {
  if layers.length() == 0 {
    raise @jax_spec.InvalidArgument("export_mlp_onnx: requires >= 1 layer")
  }
  let in_dim = layers[0].in_features.to_int64()
  let out_dim = layers[layers.length() - 1].out_features.to_int64()
  let inputs = [
    @onnx_proto.ValueInfoProto::tensor("x", @onnx_proto.DataType::Float, [
      batch_size, in_dim,
    ]),
  ]
  let outputs = [
    @onnx_proto.ValueInfoProto::tensor("y", @onnx_proto.DataType::Float, [
      batch_size, out_dim,
    ]),
  ]
  let nodes : Array[@onnx_proto.NodeProto] = []
  let inits : Array[@onnx_proto.TensorProto] = []
  let vis : Array[@onnx_proto.ValueInfoProto] = []
  let mut cur = "x"
  for i = 0; i < layers.length(); i = i + 1 {
    let l = layers[i]
    let is_last = i == layers.length() - 1
    let w_name = "w\{i}"
    inits.push(
      @onnx_proto.TensorProto::from_f32(
        name=w_name,
        dims=shape_to_i64(l.weight.shape()),
        data=tensor_to_f32s(l.weight),
      ),
    )
    let mm_out = if is_last && l.bias is None { "y" } else { "mm\{i}" }
    nodes.push(
      @onnx_proto.NodeProto::new(
        op_type="MatMul",
        input=[cur, w_name],
        output=[mm_out],
        name="matmul\{i}",
      ),
    )
    if mm_out != "y" {
      vis.push(
        @onnx_proto.ValueInfoProto::tensor(
          mm_out,
          @onnx_proto.DataType::Float,
          [batch_size, l.out_features.to_int64()],
        ),
      )
    }
    let after_mm = match l.bias {
      Some(b) => {
        let b_name = "b\{i}"
        let b_dims : Array[Int64] = [l.out_features.to_int64()]
        inits.push(
          @onnx_proto.TensorProto::from_f32(
            name=b_name,
            dims=b_dims,
            data=tensor_to_f32s(b),
          ),
        )
        let add_out = if is_last { "y" } else { "add\{i}" }
        nodes.push(
          @onnx_proto.NodeProto::new(
            op_type="Add",
            input=[mm_out, b_name],
            output=[add_out],
            name="add\{i}",
          ),
        )
        if add_out != "y" {
          vis.push(
            @onnx_proto.ValueInfoProto::tensor(
              add_out,
              @onnx_proto.DataType::Float,
              [batch_size, l.out_features.to_int64()],
            ),
          )
        }
        add_out
      }
      None => mm_out
    }
    if !is_last {
      let relu_out = "relu\{i}"
      nodes.push(
        @onnx_proto.NodeProto::new(
          op_type="Relu",
          input=[after_mm],
          output=[relu_out],
          name="relu\{i}",
        ),
      )
      vis.push(
        @onnx_proto.ValueInfoProto::tensor(
          relu_out,
          @onnx_proto.DataType::Float,
          [batch_size, l.out_features.to_int64()],
        ),
      )
      cur = relu_out
    } else {
      cur = after_mm
    }
  }
  let graph : @onnx_proto.GraphProto = {
    ..@onnx_proto.GraphProto::empty(name~),
    node: nodes,
    initializer: inits,
    input: inputs,
    output: outputs,
    value_info: vis,
  }
  @onnx_proto.ModelProto::new(graph~)
}

///|
/// Serialize an entire `@dl_mod.StateDict` into Safetensors format (recording slot roles in metadata).
pub fn save_state_dict_safetensors(
  sd : @dl_mod.StateDict,
  metadata~ : Map[String, String] = Map([]),
) -> Bytes raise @jax_spec.Refused {
  let tensors : Array[(String, @jax_spec.Tensor)] = []
  let meta : Map[String, String] = Map([])
  for k, v in metadata {
    meta[k] = v
  }
  let keys : Array[String] = []
  for k, _ in sd.entries {
    keys.push(k)
  }
  keys.sort()
  for k in keys {
    let s = sd.entries[k]
    tensors.push((k, s.value))
    let rtag = match s.role {
      @dl_mod.Param => "param"
      @dl_mod.State => "state"
      @dl_mod.Rng => "rng"
      @dl_mod.AuxLoss => "aux_loss"
    }
    meta["__role__." + k] = rtag
  }
  save_safetensors(tensors, metadata=meta)
}

///|
/// Deserialize a Safetensors container back into a `@dl_mod.StateDict` preserving slot roles.
pub fn load_state_dict_safetensors(
  data : BytesView,
) -> (@dl_mod.StateDict, Map[String, String]) raise @jax_spec.Refused {
  let (tensors, raw_meta) = load_safetensors(data)
  let sd = @dl_mod.StateDict::empty()
  let user_meta : Map[String, String] = Map([])
  for k, v in raw_meta {
    if !k.has_prefix("__role__.") {
      user_meta[k] = v
    }
  }
  for k, t in tensors {
    let role : @dl_mod.Role = match raw_meta.get("__role__." + k) {
      Some("state") => @dl_mod.State
      Some("rng") => @dl_mod.Rng
      Some("aux_loss") => @dl_mod.AuxLoss
      _ => @dl_mod.Param
    }
    sd.insert(k, role, t)
  }
  (sd, user_meta)
}

///|
/// Convert every tensor in a `@dl_mod.StateDict` into in-memory `moonggml` tensors.
pub fn export_state_dict_ggml(
  sd : @dl_mod.StateDict,
) -> Map[String, @ggml_tensor.Tensor] raise @jax_spec.Refused {
  let out : Map[String, @ggml_tensor.Tensor] = Map([])
  for k, s in sd.entries {
    out[k] = to_ggml_tensor(s.value, name=k)
  }
  out
}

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
