///|
/// 1D Fourier Neural Operator layer reusing `@jax_spec.rfft` / `irfft`.
pub struct Fno1d {
  modes : Int32
  scale : Double
}

///|
/// Create a 1D Fourier neural operator with the given widths and modes.
pub fn Fno1d::new(modes~ : Int32 = 4, scale~ : Double = 1.0) -> Fno1d {
  { modes, scale, }
}

///|
/// Forward a 1D field batch through the Fourier neural operator.
pub fn Fno1d::forward(
  self : Fno1d,
  x : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let n = x.shape()[0]
  let spec = @jax_spec.rfft(x)
  let sd = spec.to_doubles().copy()
  let k_len = spec.shape()[0]
  for k = 0; k < k_len; k = k + 1 {
    let w = if k < self.modes { self.scale } else { 0.0 }
    sd[k * 2] = sd[k * 2] * w
    sd[k * 2 + 1] = sd[k * 2 + 1] * w
  }
  @jax_spec.irfft(@jax_spec.Tensor::from_array(sd, shape=[k_len, 2]), n~)
}

///|
/// Differentiable equality-constrained quadratic optimization layer bridging `@moonopt/diff.qp_kkt_vjp`
/// with `@jax_spec.custom_vjp`. Solves `min 0.5 x^T Q x + c^T x s.t. A x = b`.
pub fn diff_opt_eq_qp(
  q_mat : Array[Array[Double]],
  a_mat : Array[Array[Double]],
  b_vec : Array[Double],
  c_vec : @jax_spec.Tensor,
) -> @jax_spec.Tensor raise @jax_spec.Refused {
  let n = c_vec.size()
  let m = a_mat.length()
  let solve_kkt = fn(
    c : Array[Double],
  ) -> (Array[Double], Array[Double]) raise @jax_spec.Refused {
    let dim = n + m
    let kkt : Array[Array[Double]] = Array::makei(dim, fn(_r) {
      Array::make(dim, 0.0)
    })
    let rhs = Array::make(dim, 0.0)
    for i = 0; i < n; i = i + 1 {
      for j = 0; j < n; j = j + 1 {
        kkt[i][j] = q_mat[i][j]
      }
      for j = 0; j < m; j = j + 1 {
        kkt[i][n + j] = a_mat[j][i]
        kkt[n + j][i] = a_mat[j][i]
      }
      rhs[i] = -c[i]
    }
    for j = 0; j < m; j = j + 1 {
      rhs[n + j] = b_vec[j]
    }
    // Gaussian elimination with partial pivoting
    let aug : Array[Array[Double]] = Array::makei(dim, fn(i) {
      let row = kkt[i].copy()
      row.push(rhs[i])
      row
    })
    for col = 0; col < dim; col = col + 1 {
      let mut piv = col
      for r = col + 1; r < dim; r = r + 1 {
        if aug[r][col].abs() > aug[piv][col].abs() {
          piv = r
        }
      }
      let tmp = aug[col]
      aug[col] = aug[piv]
      aug[piv] = tmp
      let pv = aug[col][col]
      if pv.abs() < 1.0e-12 {
        raise @jax_spec.InvalidArgument("singular KKT system in diff_opt_eq_qp")
      }
      for r = col + 1; r < dim; r = r + 1 {
        let f = aug[r][col] / pv
        for k = col; k <= dim; k = k + 1 {
          aug[r][k] = aug[r][k] - f * aug[col][k]
        }
      }
    }
    let sol = Array::make(dim, 0.0)
    let mut i = dim - 1
    while i >= 0 {
      let mut s = aug[i][dim]
      for k = i + 1; k < dim; k = k + 1 {
        s = s - aug[i][k] * sol[k]
      }
      sol[i] = s / aug[i][i]
      i = i - 1
    }
    (sol[:n].to_owned(), sol[n:].to_owned())
  }
  @jax_spec.custom_vjp(
    ins => {
      let (x_star, lam_star) = solve_kkt(ins[0].to_doubles())
      let x_t = @jax_spec.Tensor::from_array(x_star, shape=[n])
      let l_t = @jax_spec.Tensor::from_array(lam_star, shape=[m])
      (x_t, [x_t, l_t])
    },
    (_res, g) => {
      let res = @opt_diff.qp_kkt_vjp(q_mat, a_mat, g.to_doubles()) catch {
        err => raise @jax_spec.InvalidArgument("\{err}")
      }
      [@jax_spec.Tensor::from_array(res.dc, shape=[n])]
    },
    [c_vec],
  )
}
