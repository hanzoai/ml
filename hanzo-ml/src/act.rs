//! Differentiable Adaptive Computation Time (ACT) Halting Accumulator.
//!
//! Implements Graves (2016) Adaptive Computation Time ponder/halting accumulation using
//! backend-independent `Tensor` operations that run natively on CPU and GPU backends with exact
//! autograd backpropagation through both the weighted accumulated hidden state `sum_t w_t * h_t`
//! and the ponder cost `N + R`.
//!
//! - [`act_step_accumulate`]: single-step online halting accumulator for dynamic ponder loops
//!   with optional early exit via [`ActState::all_halted`].
//! - [`act_accumulate`]: convenience multi-step wrapper over time-major stacked step states
//!   `[T, ..., D]` and halting probabilities `[T, ...]`.

use crate::{DType, Device, Result, Shape, Tensor};

/// Per-token Adaptive Computation Time (ACT) recurrence state across ponder steps.
///
/// For tokens with leading shape `[...]` and hidden dimension `D`:
/// - `accumulated_state`: `[..., D]` — running weighted state `sum_{m < t} w_m * h_m`
/// - `halting_prob`: `[...]` — cumulative halting probability `C_t = sum_{m < t} w_m`
/// - `remainders`: `[...]` — captured halting remainder `R = 1 - sum_{m < N - 1} p_m`
/// - `n_updates`: `[...]` — number of active ponder steps `N` executed per token
/// - `still_running`: `[...]` (`U8`, `1` = active, `0` = already halted)
#[derive(Clone, Debug)]
pub struct ActState {
    pub accumulated_state: Tensor,
    pub halting_prob: Tensor,
    pub remainders: Tensor,
    pub n_updates: Tensor,
    pub still_running: Tensor,
}

impl ActState {
    /// Initialize a zeroed ACT accumulator state for hidden states of shape `[..., D]`.
    ///
    /// `state_shape` must have rank `>= 1` (e.g. `[D]`, `[B, D]`, `[B, S, D]`) and a
    /// floating-point `dtype`.
    pub fn zeros(state_shape: impl Into<Shape>, dtype: DType, device: &Device) -> Result<Self> {
        let state_shape = state_shape.into();
        if state_shape.rank() == 0 {
            crate::bail!("ActState::zeros: state_shape must have rank >= 1 ([..., D]), got scalar");
        }
        if !dtype.is_float() {
            crate::bail!("ActState::zeros: dtype must be floating-point, got {dtype:?}");
        }
        let dims = state_shape.dims();
        let prob_shape = Shape::from(&dims[..dims.len() - 1]);

        let accumulated_state = Tensor::zeros(&state_shape, dtype, device)?;
        let halting_prob = Tensor::zeros(&prob_shape, dtype, device)?;
        let remainders = Tensor::zeros(&prob_shape, dtype, device)?;
        let n_updates = Tensor::zeros(&prob_shape, dtype, device)?;
        let still_running = Tensor::ones(&prob_shape, DType::U8, device)?;

        Ok(Self {
            accumulated_state,
            halting_prob,
            remainders,
            n_updates,
            still_running,
        })
    }

    /// Differentiable ponder cost `N + R` per token (`[...]`).
    ///
    /// `N` (`n_updates`) is the discrete step count (stop-gradient), while `R` (`remainders`)
    /// carries exact gradients `-1` into all halting probabilities `p_0 .. p_{N-2}` prior to the
    /// halting step.
    pub fn ponder_cost(&self) -> Result<Tensor> {
        &self.n_updates + &self.remainders
    }

    /// Returns `true` if every token in the batch has halted (`still_running == 0`).
    pub fn all_halted(&self) -> Result<bool> {
        let active = self
            .still_running
            .detach()
            .to_dtype(DType::U32)?
            .sum_all()?
            .to_scalar::<u32>()?;
        Ok(active == 0)
    }
}

/// Output of a single differentiable ACT ponder step [`act_step_accumulate`].
#[derive(Clone, Debug)]
pub struct ActStepOutput {
    /// Updated [`ActState`] after incorporating step `t`.
    pub state: ActState,
    /// Effective differentiable step weight `w_t` applied to `step_state` (`[...]`).
    /// Equals `p_t` if still running after step `t`, `1 - C_t` if halting on step `t`, and `0`
    /// if already halted on an earlier step.
    pub step_weight: Tensor,
    /// Differentiable ponder cost `N + R` as of step `t` (`[...]`).
    pub ponder_cost: Tensor,
}

/// Output of multi-step differentiable ACT accumulation [`act_accumulate`].
#[derive(Clone, Debug)]
pub struct ActAccumulateOutput {
    /// Final accumulated state `sum_{t=0}^{T-1} w_t * h_t`, shape `[..., D]`.
    pub output: Tensor,
    /// Final cumulative halting probability (1.0 for every token), shape `[...]`.
    pub halting_prob: Tensor,
    /// Halting remainder `R = 1 - sum_{t < N - 1} p_t`, shape `[...]`.
    pub remainders: Tensor,
    /// Number of active ponder steps `N` executed per token (in `[1, T]`), shape `[...]`.
    pub n_updates: Tensor,
    /// Differentiable ponder cost `N + R`, shape `[...]`.
    pub ponder_cost: Tensor,
    /// Effective per-step weights `w_t` stacked along dimension `0`, shape `[T, ...]`.
    pub step_weights: Tensor,
}

fn scalar_like(value: f64, shape: &Shape, dtype: DType, dev: &Device) -> Result<Tensor> {
    Tensor::zeros(shape, dtype, dev)?.affine(0.0, value)
}

/// Perform one differentiable Adaptive Computation Time (ACT) halting/accumulation step.
///
/// Updates `state` with candidate hidden representation `step_state` (`h_t`, shape `[..., D]`)
/// and halting probability `halt_prob` (`p_t in [0, 1]`, shape `[...]`).
///
/// - `threshold`: halting threshold `1 - eps` in `(0, 1]` (typically `0.99`).
/// - `is_last_step`: when `true`, forces all still-running tokens to halt on this step using
///   their exact remainder `1 - C_t` so that `sum_t w_t == 1` identically for every token.
///
/// Every tensor operation is backend-independent and preserves exact reverse-mode autograd into
/// both `step_state` and `halt_prob` (and upstream state tensors).
pub fn act_step_accumulate(
    state: &ActState,
    step_state: &Tensor,
    halt_prob: &Tensor,
    threshold: f64,
    is_last_step: bool,
) -> Result<ActStepOutput> {
    if !threshold.is_finite() || threshold <= 0.0 || threshold > 1.0 {
        crate::bail!("act_step_accumulate: threshold={threshold} must be finite and in (0, 1]");
    }
    let state_dims = state.accumulated_state.dims();
    if step_state.dims() != state_dims {
        crate::bail!(
            "act_step_accumulate: step_state shape {:?} does not match state.accumulated_state {:?}",
            step_state.dims(),
            state_dims
        );
    }
    let prob_dims = state.halting_prob.dims();
    if halt_prob.dims() != prob_dims {
        crate::bail!(
            "act_step_accumulate: halt_prob shape {:?} does not match state.halting_prob {:?}",
            halt_prob.dims(),
            prob_dims
        );
    }
    let dtype = state.accumulated_state.dtype();
    if !dtype.is_float() || step_state.dtype() != dtype || halt_prob.dtype() != dtype {
        crate::bail!(
            "act_step_accumulate: dtype mismatch (state={dtype:?}, step_state={:?}, halt_prob={:?})",
            step_state.dtype(),
            halt_prob.dtype()
        );
    }
    let dev = state.accumulated_state.device();
    if !dev.same_device(step_state.device()) || !dev.same_device(halt_prob.device()) {
        crate::bail!("act_step_accumulate: all tensors must reside on the same device");
    }

    let prob_shape = state.halting_prob.shape();
    let still_running_u8 = &state.still_running;
    let zeros_u8 = Tensor::zeros(prob_shape, DType::U8, dev)?;

    // Determine which active tokens halt on this step.
    let (new_halted_u8, still_running_after_u8) = if is_last_step {
        (still_running_u8.clone(), zeros_u8)
    } else {
        let new_cum = (&state.halting_prob + halt_prob)?;
        let thresh_t = scalar_like(threshold, prob_shape, dtype, dev)?;
        let reached_u8 = new_cum.detach().ge(&thresh_t)?;
        let new_halted = still_running_u8.where_cond(&reached_u8, &zeros_u8)?;
        let still_after = new_halted.where_cond(&zeros_u8, still_running_u8)?;
        (new_halted, still_after)
    };

    // Differentiable remainder R = 1 - C_t for tokens halting on this step.
    let ones_prob = Tensor::ones(prob_shape, dtype, dev)?;
    let zeros_prob = Tensor::zeros(prob_shape, dtype, dev)?;
    let step_remainder = (&ones_prob - &state.halting_prob)?;

    // Capture remainder on the exact halting step; leave already-halted and still-running untouched.
    let remainders = new_halted_u8.where_cond(&step_remainder, &state.remainders)?;

    // Effective step weight:
    //   still_running_after -> halt_prob (p_t)
    //   new_halted          -> step_remainder (1 - C_t)
    //   already halted      -> 0
    let halted_or_zero = new_halted_u8.where_cond(&step_remainder, &zeros_prob)?;
    let step_weight = still_running_after_u8.where_cond(halt_prob, &halted_or_zero)?;

    // Cumulative halting probability C_{t+1} = C_t + w_t.
    let halting_prob = (&state.halting_prob + &step_weight)?;

    // Active step count N_{t+1} = N_t + 1[still_running].
    let n_plus_one = (&state.n_updates + &ones_prob)?;
    let n_updates = still_running_u8.where_cond(&n_plus_one, &state.n_updates)?;

    // Weighted hidden state accumulation: acc_{t+1} = acc_t + w_t * h_t.
    let mut weight_broadcast_shape = prob_dims.to_vec();
    weight_broadcast_shape.push(1);
    let w_expanded = step_weight.reshape(weight_broadcast_shape)?;
    let weighted_h = step_state.broadcast_mul(&w_expanded)?;
    let accumulated_state = (&state.accumulated_state + &weighted_h)?;

    let next_state = ActState {
        accumulated_state,
        halting_prob,
        remainders,
        n_updates,
        still_running: still_running_after_u8,
    };
    let ponder_cost = next_state.ponder_cost()?;

    Ok(ActStepOutput {
        state: next_state,
        step_weight,
        ponder_cost,
    })
}

/// Run differentiable ACT accumulation across a fixed horizon of stacked steps.
///
/// - `step_states`: `[T, ..., D]` (time-major sequence of candidate states `h_t`, `T >= 1`)
/// - `halt_probs`: `[T, ...]` (time-major halting probabilities `p_t in [0, 1]`)
/// - `threshold`: halting threshold `1 - eps` in `(0, 1]` (typically `0.99`)
pub fn act_accumulate(
    step_states: &Tensor,
    halt_probs: &Tensor,
    threshold: f64,
) -> Result<ActAccumulateOutput> {
    if step_states.rank() < 2 {
        crate::bail!(
            "act_accumulate: step_states must have rank >= 2 ([T, ..., D]), got {:?}",
            step_states.dims()
        );
    }
    if halt_probs.rank() + 1 != step_states.rank() {
        crate::bail!(
            "act_accumulate: halt_probs rank {} must equal step_states.rank() - 1 ({})",
            halt_probs.rank(),
            step_states.rank() - 1
        );
    }
    let s_dims = step_states.dims();
    if halt_probs.dims() != &s_dims[..s_dims.len() - 1] {
        crate::bail!(
            "act_accumulate: halt_probs shape {:?} incompatible with step_states shape {:?}",
            halt_probs.dims(),
            s_dims
        );
    }
    let t_steps = s_dims[0];
    if t_steps == 0 {
        crate::bail!("act_accumulate: time dimension T must be >= 1");
    }

    let per_step_state_shape = Shape::from(&s_dims[1..]);
    let mut state = ActState::zeros(
        per_step_state_shape,
        step_states.dtype(),
        step_states.device(),
    )?;
    let mut weights = Vec::with_capacity(t_steps);

    for t in 0..t_steps {
        let h_t = step_states.narrow(0, t, 1)?.squeeze(0)?;
        let p_t = halt_probs.narrow(0, t, 1)?.squeeze(0)?;
        let step_out = act_step_accumulate(&state, &h_t, &p_t, threshold, t + 1 == t_steps)?;
        state = step_out.state;
        weights.push(step_out.step_weight);
    }

    let ponder_cost = state.ponder_cost()?;
    let step_weights = Tensor::stack(&weights, 0)?;

    Ok(ActAccumulateOutput {
        output: state.accumulated_state,
        halting_prob: state.halting_prob,
        remainders: state.remainders,
        n_updates: state.n_updates,
        ponder_cost,
        step_weights,
    })
}
