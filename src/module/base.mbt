///|
/// Role of a state slot: trainable `Param`, mutable `State` or random-number `Rng`.
#derive(Eq, @debug.Debug)
pub(all) enum Role {
  Param
  State
  Rng
  AuxLoss
}

///|
/// A named tensor entry with its role and path in a module state dictionary.
pub(all) struct Slot {
  path : String
  role : Role
  value : @jax_spec.Tensor
}

///|
/// Create a state slot at `path` with a role and tensor value.
pub fn Slot::new(path : String, role : Role, value : @jax_spec.Tensor) -> Slot {
  { path, role, value, }
}

///|
/// Ordered map from stable parameter paths to `Slot` values.
pub struct StateDict {
  entries : Map[String, Slot]
}

///|
/// Create an empty state dictionary.
pub fn StateDict::empty() -> StateDict {
  { entries: Map([]), }
}

///|
/// Insert or replace a slot at `path` with `role` and `value`.
pub fn StateDict::insert(
  self : StateDict,
  path : String,
  role : Role,
  value : @jax_spec.Tensor,
) -> Unit {
  self.entries[path] = { path, role, value, }
}

///|
/// Look up the tensor stored at `path`, if present.
#alias("_[_]")
pub fn StateDict::get(self : StateDict, path : String) -> @jax_spec.Tensor? {
  match self.entries.get(path) {
    Some(s) => Some(s.value)
    None => None
  }
}

///|
/// Return all `Param` entries sorted by path.
pub fn StateDict::params(self : StateDict) -> Array[(String, @jax_spec.Tensor)] {
  let out : Array[(String, @jax_spec.Tensor)] = []
  for k, s in self.entries {
    if s.role == Param {
      out.push((k, s.value))
    }
  }
  out.sort_by((a, b) => a.0.compare(b.0))
  out
}

///|
/// Return the total number of elements across all `Param` tensors.
pub fn StateDict::param_count(self : StateDict) -> Int32 {
  let mut tot : Int32 = 0
  for _, s in self.entries {
    if s.role == Param {
      tot = tot + s.value.size()
    }
  }
  tot
}

///|
/// Open module contract supporting stateful OOP forward, pure functional `split`/`merge`, and symbolic shape inference.
pub(open) trait Module {
  fn forward(Self, @jax_spec.Tensor) -> @jax_spec.Tensor raise @jax_spec.Refused
  fn split(Self, prefix~ : String) -> StateDict
  fn merge(Self, StateDict, prefix~ : String) -> Self raise @jax_spec.Refused
  fn summary_name(Self) -> String
}

///|
/// Type-erased wrapper around any `Module` for heterogeneous `Sequential` and `Functional` graphs.
struct Layer {
  fwd_fn : (@jax_spec.Tensor) -> @jax_spec.Tensor raise @jax_spec.Refused
  split_fn : (String) -> StateDict
  merge_fn : (StateDict, String) -> Layer raise @jax_spec.Refused
  name_fn : () -> String
}

///|
/// Erase any `Module` implementation into a type-erased `Layer` for heterogeneous stacks.
pub fn[M : Module] layer(m : M) -> Layer {
  {
    fwd_fn: x => Module::forward(m, x),
    split_fn: p => Module::split(m, prefix=p),
    merge_fn: (sd, p) => layer(Module::merge(m, sd, prefix=p)),
    name_fn: () => Module::summary_name(m),
  }
}

///|
pub impl Module for Layer with fn forward(self, x) {
  (self.fwd_fn)(x)
}

///|
pub impl Module for Layer with fn split(self, prefix~) {
  (self.split_fn)(prefix)
}

///|
pub impl Module for Layer with fn merge(self, sd, prefix~) {
  (self.merge_fn)(sd, prefix)
}

///|
pub impl Module for Layer with fn summary_name(self) {
  (self.name_fn)()
}

///|
/// Sequential composition of heterogeneous `Module` layers.
pub struct Sequential {
  layers : Array[Layer]
}

///|
/// Create a sequential stack from an ordered array of layers.
pub fn Sequential::new(layers : Array[Layer]) -> Sequential {
  { layers, }
}

///|
/// Render a layer-by-layer summary and resolved shapes for an optional input shape.
pub fn Sequential::summary(
  self : Sequential,
  in_shape? : Array[Int32],
) -> String raise @jax_spec.Refused {
  let sb = StringBuilder()
  let sd = Module::split(self, prefix="")
  sb.write_string(
    "Sequential(layers=\{self.layers.length()}, params=\{sd.param_count()})\n",
  )
  let mut cur = match in_shape {
    Some(sh) => Some(@jax_spec.Tensor::symbolic(sh))
    None => None
  }
  for i = 0; i < self.layers.length(); i = i + 1 {
    let l = self.layers[i]
    let sh_str = match cur {
      Some(t) => {
        let out = Module::forward(l, t)
        cur = Some(out)
        " -> \{@debug.to_string(out.shape())}"
      }
      None => ""
    }
    sb.write_string("  [\{i}] \{Module::summary_name(l)}\{sh_str}\n")
  }
  sb.to_string()
}

///|
pub impl Module for Sequential with fn forward(self, x) {
  let mut cur = x
  for l in self.layers {
    cur = Module::forward(l, cur)
  }
  cur
}

///|
pub impl Module for Sequential with fn split(self, prefix~) {
  let out = StateDict::empty()
  for i = 0; i < self.layers.length(); i = i + 1 {
    let p = if prefix.length() == 0 { "\{i}" } else { "\{prefix}.\{i}" }
    let sub = Module::split(self.layers[i], prefix=p)
    for k, s in sub.entries {
      out.entries[k] = s
    }
  }
  out
}

///|
pub impl Module for Sequential with fn merge(self, sd, prefix~) {
  let next : Array[Layer] = []
  for i = 0; i < self.layers.length(); i = i + 1 {
    let p = if prefix.length() == 0 { "\{i}" } else { "\{prefix}.\{i}" }
    next.push(Module::merge(self.layers[i], sd, prefix=p))
  }
  { layers: next, }
}

///|
pub impl Module for Sequential with fn summary_name(self) {
  "Sequential(\{self.layers.length()})"
}

///|
/// Pure functional `(StateDict, Tensor) -> Tensor` evaluation matching OOP `Module::forward`.
pub fn[M : Module] apply_pure(
  model : M,
  sd : StateDict,
  x : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let bound = Module::merge(model, sd, prefix="")
  Module::forward(bound, x)
}

///|
/// Symbolic Functional DAG node for lazy shape inference (`build(in_shape)`).
pub struct FunctionalNode {
  name : String
  layer : Layer
  inputs : Array[Int32]
}

///|
/// Symbolic directed acyclic graph of named layers with lazy shape inference.
pub struct Functional {
  nodes : Array[FunctionalNode]
  mut built : Bool
  mut last_shape : Array[Int32]
}

///|
/// Create an empty functional graph.
pub fn Functional::new() -> Functional {
  { nodes: [], built: false, last_shape: [], }
}

///|
/// Append a named node taking the current value or given node indices as inputs; return its id.
pub fn Functional::add_node(
  self : Functional,
  name : String,
  layer : Layer,
  inputs~ : Array[Int32] = [],
) -> Int32 {
  let id = self.nodes.length()
  self.nodes.push({ name, layer, inputs, })
  id
}

///|
/// Infer shapes by walking the graph once with symbolic tensors from `in_shape` and return the output shape.
pub fn Functional::build(
  self : Functional,
  in_shape : Array[Int32],
) -> Array[Int32] raise @jax_spec.Refused {
  let mut cur = @jax_spec.Tensor::symbolic(in_shape)
  let vals : Array[@jax_spec.Tensor] = []
  for n in self.nodes {
    let inp = if n.inputs.length() == 0 {
      cur
    } else if n.inputs.length() == 1 {
      vals[n.inputs[0]]
    } else {
      let mut acc = vals[n.inputs[0]]
      for k = 1; k < n.inputs.length(); k = k + 1 {
        acc = acc + vals[n.inputs[k]]
      }
      acc
    }
    let out = Module::forward(n.layer, inp)
    vals.push(out)
    cur = out
  }
  self.built = true
  self.last_shape = cur.shape()
  self.last_shape
}

///|
pub impl Module for Functional with fn forward(self, x) {
  let mut cur = x
  let vals : Array[@jax_spec.Tensor] = []
  for n in self.nodes {
    let inp = if n.inputs.length() == 0 {
      cur
    } else if n.inputs.length() == 1 {
      vals[n.inputs[0]]
    } else {
      let mut acc = vals[n.inputs[0]]
      for k = 1; k < n.inputs.length(); k = k + 1 {
        acc = acc + vals[n.inputs[k]]
      }
      acc
    }
    let out = Module::forward(n.layer, inp)
    vals.push(out)
    cur = out
  }
  cur
}

///|
pub impl Module for Functional with fn split(self, prefix~) {
  let out = StateDict::empty()
  for n in self.nodes {
    let p = if prefix.length() == 0 { n.name } else { "\{prefix}.\{n.name}" }
    let sub = Module::split(n.layer, prefix=p)
    for k, s in sub.entries {
      out.entries[k] = s
    }
  }
  out
}

///|
pub impl Module for Functional with fn merge(self, sd, prefix~) {
  let next : Array[FunctionalNode] = []
  for n in self.nodes {
    let p = if prefix.length() == 0 { n.name } else { "\{prefix}.\{n.name}" }
    next.push({
      name: n.name,
      layer: Module::merge(n.layer, sd, prefix=p),
      inputs: n.inputs,
    })
  }
  { nodes: next, built: self.built, last_shape: self.last_shape, }
}

///|
pub impl Module for Functional with fn summary_name(self) {
  "Functional(\{self.nodes.length()})"
}

///|
/// Symbolic graph input handle matching `Keras 3` `keras.Input(shape~, dtype~)`.
pub struct Input {
  name : String
  shape : Array[Int32]
  dtype : @jax_spec.DType
}

///|
/// Create a symbolic input descriptor for `Functional::from_io`.
pub fn Input::new(
  shape : Array[Int32],
  name~ : String = "input",
  dtype~ : @jax_spec.DType = F64,
) -> Input {
  { name, shape: shape.copy(), dtype, }
}

///|
/// Construct and symbolically validate a `Functional` DAG from declared `Input` descriptors and node list.
pub fn Functional::from_io(
  inputs : Array[Input],
  nodes : Array[(String, Layer, Array[Int32])],
) -> Functional raise @jax_spec.Refused {
  if inputs.is_empty() {
    raise @jax_spec.InvalidArgument(
      "Functional::from_io requires at least one Input",
    )
  }
  let g = Functional::new()
  for n in nodes {
    let _ = g.add_node(n.0, n.1, inputs=n.2)
  }
  let _ = g.build(inputs[0].shape)
  g
}

///|
/// Compile-time `#dl.module` AST generator emitting slot metadata for structs.
pub struct DlModuleGenerator {
  _unit : Unit
}

///|
/// Create the `#dl.module` AST generator that emits slot metadata helpers.
pub fn DlModuleGenerator::new() -> DlModuleGenerator {
  { _unit: (), }
}

///|
pub impl @gen.Generator for DlModuleGenerator with fn name(_self) {
  "dl.module"
}

///|
pub impl @gen.Generator for DlModuleGenerator with fn generate(_self, decls) {
  let parts : Array[@quote.Code] = []
  for d in decls {
    match d {
      Struct(name~, fields~, attrs~, ..) =>
        if @attr.find(attrs, "dl.module") is Some(_) {
          let fnames : Array[String] = []
          for f in fields {
            fnames.push("\"\{f.name}\"")
          }
          let joined = fnames.join(", ")
          let code = "///|\npub fn \{name}::slot_names() -> Array[String] {\n  [\{joined}]\n}\n"
          parts.push(@quote.items(code[:]).render())
        }
      _ => ()
    }
  }
  @quote.join(parts)
}
