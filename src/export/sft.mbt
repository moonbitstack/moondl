///|
fn encode_f64_le(vals : Array[Double]) -> Bytes {
  let buf = FixedArray::make(vals.length() * 8, b'\x00')
  for i = 0; i < vals.length(); i = i + 1 {
    let bits = vals[i].reinterpret_as_uint64()
    let base = i * 8
    buf[base] = (bits & 0xFFUL).to_byte()
    buf[base + 1] = ((bits >> 8) & 0xFFUL).to_byte()
    buf[base + 2] = ((bits >> 16) & 0xFFUL).to_byte()
    buf[base + 3] = ((bits >> 24) & 0xFFUL).to_byte()
    buf[base + 4] = ((bits >> 32) & 0xFFUL).to_byte()
    buf[base + 5] = ((bits >> 40) & 0xFFUL).to_byte()
    buf[base + 6] = ((bits >> 48) & 0xFFUL).to_byte()
    buf[base + 7] = ((bits >> 56) & 0xFFUL).to_byte()
  }
  Bytes::from_array(buf)
}

///|
fn decode_f64_le(data : BytesView) -> Array[Double] raise @jax_spec.Refused {
  if data.length() % 8 != 0 {
    raise @jax_spec.InvalidArgument(
      "safetensors F64 byte length not multiple of 8",
    )
  }
  let n = data.length() / 8
  let out : Array[Double] = []
  for i = 0; i < n; i = i + 1 {
    let b = i * 8
    let bits = data[b].to_uint64() |
      (data[b + 1].to_uint64() << 8) |
      (data[b + 2].to_uint64() << 16) |
      (data[b + 3].to_uint64() << 24) |
      (data[b + 4].to_uint64() << 32) |
      (data[b + 5].to_uint64() << 40) |
      (data[b + 6].to_uint64() << 48) |
      (data[b + 7].to_uint64() << 56)
    out.push(bits.reinterpret_as_double())
  }
  out
}

///|
fn decode_f32_le(data : BytesView) -> Array[Double] raise @jax_spec.Refused {
  if data.length() % 4 != 0 {
    raise @jax_spec.InvalidArgument(
      "safetensors F32 byte length not multiple of 4",
    )
  }
  let n = data.length() / 4
  let out : Array[Double] = []
  for i = 0; i < n; i = i + 1 {
    let b = i * 4
    let bits = data[b].to_uint() |
      (data[b + 1].to_uint() << 8) |
      (data[b + 2].to_uint() << 16) |
      (data[b + 3].to_uint() << 24)
    out.push(Float::reinterpret_from_uint(bits).to_double())
  }
  out
}

///|
/// Serializes named `@moonjax/spec.Tensor` weights into a Safetensors container
/// via `moonsft::serialize`.
pub fn save_safetensors(
  tensors : Array[(String, @jax_spec.Tensor)],
  metadata~ : Map[String, String] = Map([]),
) -> Bytes raise @jax_spec.Refused {
  let views : Array[(String, @moonsft.TensorView)] = []
  for pair in tensors {
    let (name, t) = pair
    let raw = encode_f64_le(t.to_doubles())
    let view : @moonsft.TensorView = {
      dtype: @moonsft.DType::F64,
      shape: t.shape(),
      data: raw[:],
    }
    views.push((name, view))
  }
  @moonsft.serialize(views, metadata~) catch {
    e => raise @jax_spec.InvalidArgument("safetensors serialize failed: \{e}")
  }
}

///|
/// Deserializes a Safetensors container via `moonsft::SafeTensors::deserialize`
/// into named `@moonjax/spec.Tensor` weights and metadata.
pub fn load_safetensors(
  data : BytesView,
) -> (Map[String, @jax_spec.Tensor], Map[String, String]) raise @jax_spec.Refused {
  let sft = @moonsft.SafeTensors::deserialize(data) catch {
    e => raise @jax_spec.InvalidArgument("safetensors deserialize failed: \{e}")
  }
  let out : Map[String, @jax_spec.Tensor] = Map([])
  for name in sft.names {
    match sft.tensors.get(name) {
      Some(view) => {
        let vals = match view.dtype {
          @moonsft.DType::F64 => decode_f64_le(view.data)
          @moonsft.DType::F32 => decode_f32_le(view.data)
          _ =>
            raise @jax_spec.InvalidArgument(
              "safetensors unsupported dtype for \{name}",
            )
        }
        out[name] = @jax_spec.Tensor::from_array(vals, shape=view.shape)
      }
      None => ()
    }
  }
  (out, sft.metadata)
}
