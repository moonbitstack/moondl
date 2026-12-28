///|
/// Closed-form Continuous-time (CfC) variants.
pub(all) enum CfcMode {
  Default
  NoGate
  PureClosedForm
}

///|
/// Multi-step semi-implicit unfolded LTC cell guaranteeing bounded states under arbitrary non-uniform `dt`.
pub fn ltc_multistep(
  cell : LtcCell,
  x : @jax_spec.Tensor,
  state : @jax_spec.Tensor,
  dt~ : Double = 0.1,
  ode_unfolds~ : Int32 = 4,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let sub_dt = dt / ode_unfolds.to_double()
  let mut h = state
  for _u = 0; _u < ode_unfolds; _u = _u + 1 {
    h = cell.step(x, h, dt=sub_dt)
  }
  h
}

///|
/// Four-layer sparse Neural Circuit Policy (NCP) biological wiring with excitatory (+1) / inhibitory (-1) polarity.
pub struct Wiring {
  n_sensory : Int32
  n_inter : Int32
  n_command : Int32
  n_motor : Int32
  adjacency : Array[Int32]
}

///|
/// Total number of neurons in a liquid wiring graph.
pub fn Wiring::total_neurons(self : Wiring) -> Int32 {
  self.n_sensory + self.n_inter + self.n_command + self.n_motor
}

///|
/// Number of directed edges in a liquid wiring graph.
pub fn Wiring::edge_count(self : Wiring) -> Int32 {
  let mut c = 0
  for v in self.adjacency {
    if v != 0 {
      c = c + 1
    }
  }
  c
}

///|
/// Build a Nerve Circuit Policies wiring graph automatically for the given problem size.
pub fn auto_ncp(
  sensory~ : Int32,
  inter~ : Int32,
  command~ : Int32,
  motor~ : Int32,
  seed~ : UInt64 = 42UL,
) -> Wiring {
  let total = sensory + inter + command + motor
  let adj = Array::make(total * total, 0)
  let sb = Bytes::makei(8, fn(i) { ((seed >> (i * 8)) & 0xFFUL).to_byte() })
  let rng = @moonrand.seeded(sb)
  let off_i = sensory
  let off_c = sensory + inter
  let off_m = sensory + inter + command
  // Sensory -> Inter
  for s = 0; s < sensory; s = s + 1 {
    for j = 0; j < inter; j = j + 1 {
      let pol = if @moonrand.random(rng) < 0.7 { 1 } else { -1 }
      if @moonrand.random(rng) < 0.6 {
        adj[s * total + (off_i + j)] = pol
      }
    }
  }
  // Inter -> Command
  for i = 0; i < inter; i = i + 1 {
    for j = 0; j < command; j = j + 1 {
      let pol = if @moonrand.random(rng) < 0.7 { 1 } else { -1 }
      if @moonrand.random(rng) < 0.6 {
        adj[(off_i + i) * total + (off_c + j)] = pol
      }
    }
  }
  // Command -> Motor
  for i = 0; i < command; i = i + 1 {
    for j = 0; j < motor; j = j + 1 {
      let pol = if @moonrand.random(rng) < 0.7 { 1 } else { -1 }
      adj[(off_c + i) * total + (off_m + j)] = pol
    }
  }
  {
    n_sensory: sensory,
    n_inter: inter,
    n_command: command,
    n_motor: motor,
    adjacency: adj,
  }
}
