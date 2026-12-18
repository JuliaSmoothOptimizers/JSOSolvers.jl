export R2Adam, R2AdamSolver, R2AdamParameterSet

const r2adam_variants_allowed = [:weighted, :euclidean, :fo]

"""
    R2AdamParameterSet([nlp]; η1, η2, γ1, γ2, γ3, θ, κ2, β1, β2, ϵv, σ0, σmin, non_mono_size, variant)

Parameter set for the `R2Adam` solver. Controls algorithmic tolerances, Adam moment decay rates,
momentum damping, and step acceptance.

# Keyword Arguments
- `η1 = eps(T)^(1/4)`: Accept step if actual/predicted reduction ≥ η1 (`0 < η1 ≤ η2 < 1`).
- `η2 = T(0.95)`: Step is very successful if reduction ≥ η2 (`0 < η1 ≤ η2 < 1`).
- `γ1 = T(1.0)`: Regularization factor on successful (not very successful) step (`1 ≤ γ1 ≤ γ2`).
- `γ2 = T(2.5)`: Regularization increase factor on rejected step (`γ2 > 1` and `γ1 ≤ γ2`).
- `γ3 = T(0.5)`: Regularization decrease factor on very successful step (`0 < γ3 ≤ 1`).
- `θ = T(0.1)`: Sufficient-decrease parameter (`0 < θ ≤ 1/2`).
- `κ2 = eps(T)^(-1/3)`: Relative step-length bound parameter (`κ2 ≥ 1`).
- `β1 = T(0.9)`: Exponential decay rate for the first-moment estimate (`0 ≤ β1 < 1`).
- `β2 = T(0.999)`: Exponential decay rate for the second-moment estimate (`0 ≤ β2 < 1`).
- `ϵv = √eps(T)`: Diagonal metric safeguard (`ϵv > 0`).
- `σ0 = T(1.0)`: Initial regularization parameter (`σ0 > 0`).
- `σmin = eps(T)`: Minimum regularization parameter (`σmin ≥ 0`).
- `non_mono_size = 1`: Window size for non-monotone acceptance (`non_mono_size ≥ 1`).
- `variant = :weighted`: Regularization variant (`:weighted`, `:euclidean`, or `:fo`).
"""
struct R2AdamParameterSet{T} <: AbstractParameterSet
  η1::Parameter{T, RealInterval{T}}
  η2::Parameter{T, RealInterval{T}}
  γ1::Parameter{T, RealInterval{T}}
  γ2::Parameter{T, RealInterval{T}}
  γ3::Parameter{T, RealInterval{T}}
  θ::Parameter{T, RealInterval{T}}
  κ2::Parameter{T, RealInterval{T}}
  β1::Parameter{T, RealInterval{T}}
  β2::Parameter{T, RealInterval{T}}
  ϵv::Parameter{T, RealInterval{T}}
  σ0::Parameter{T, RealInterval{T}}
  σmin::Parameter{T, RealInterval{T}}
  non_mono_size::Parameter{Int, IntegerRange{Int}}
  variant::Parameter{Symbol, CategoricalSet{Symbol}}
end

# Default parameter values
const R2Adam_η1 = DefaultParameter(nlp -> begin
  T = eltype(nlp.meta.x0)
  T(eps(T))^(T(1) / T(4))
end, "eps(T)^(1/4)")
const R2Adam_η2 = DefaultParameter(nlp -> eltype(nlp.meta.x0)(0.95), "T(0.95)")
const R2Adam_γ1 = DefaultParameter(nlp -> one(eltype(nlp.meta.x0)), "T(1.0)")
const R2Adam_γ2 = DefaultParameter(nlp -> eltype(nlp.meta.x0)(2.5), "T(2.5)")
const R2Adam_γ3 = DefaultParameter(nlp -> eltype(nlp.meta.x0)(0.5), "T(0.5)")
const R2Adam_θ = DefaultParameter(nlp -> eltype(nlp.meta.x0)(0.1), "T(0.1)")
const R2Adam_κ2 = DefaultParameter(nlp -> begin
  T = eltype(nlp.meta.x0)
  T(eps(T))^(-T(1) / T(3))
end, "eps(T)^(-1/3)")
const R2Adam_β1 = DefaultParameter(nlp -> eltype(nlp.meta.x0)(0.9), "T(0.9)")
const R2Adam_β2 = DefaultParameter(nlp -> eltype(nlp.meta.x0)(0.999), "T(0.999)")
const R2Adam_ϵv = DefaultParameter(nlp -> begin
  T = eltype(nlp.meta.x0)
  sqrt(T(eps(T)))
end, "√eps(T)")
const R2Adam_σ0 = DefaultParameter(nlp -> one(eltype(nlp.meta.x0)), "T(1.0)")
const R2Adam_σmin = DefaultParameter(nlp -> begin
  T = eltype(nlp.meta.x0)
  T(eps(T))
end, "eps(T)")
const R2Adam_non_mono_size = DefaultParameter(1)
const R2Adam_variant = DefaultParameter(nlp -> :weighted, ":weighted")

function R2AdamParameterSet(
  nlp::AbstractNLPModel;
  η1::T = get(R2Adam_η1, nlp),
  η2::T = get(R2Adam_η2, nlp),
  γ1::T = get(R2Adam_γ1, nlp),
  γ2::T = get(R2Adam_γ2, nlp),
  γ3::T = get(R2Adam_γ3, nlp),
  θ::T = get(R2Adam_θ, nlp),
  κ2::T = get(R2Adam_κ2, nlp),
  β1::T = get(R2Adam_β1, nlp),
  β2::T = get(R2Adam_β2, nlp),
  ϵv::T = get(R2Adam_ϵv, nlp),
  σ0::T = get(R2Adam_σ0, nlp),
  σmin::T = get(R2Adam_σmin, nlp),
  non_mono_size::Int = get(R2Adam_non_mono_size, nlp),
  variant::Symbol = get(R2Adam_variant, nlp),
) where {T}
  @assert zero(T) < η1 <= η2 < one(T) "η1, η2 must satisfy 0 < η1 ≤ η2 < 1"
  @assert one(T) <= γ1 <= γ2 && γ2 > one(T) "γ1, γ2 must satisfy 1 ≤ γ1 ≤ γ2 and γ2 > 1"
  @assert zero(T) < γ3 <= one(T) "γ3 must satisfy 0 < γ3 ≤ 1"
  @assert zero(T) < θ <= one(T) / T(2) "θ must satisfy 0 < θ ≤ 1/2"
  @assert κ2 >= one(T) "κ2 must satisfy κ2 ≥ 1"
  @assert zero(T) <= β1 < one(T) "β1 must satisfy 0 ≤ β1 < 1"
  @assert zero(T) <= β2 < one(T) "β2 must satisfy 0 ≤ β2 < 1"
  @assert ϵv > zero(T) "ϵv must satisfy ϵv > 0"
  @assert σ0 > zero(T) "σ0 must satisfy σ0 > 0"
  @assert σmin >= zero(T) "σmin must satisfy σmin ≥ 0"
  @assert non_mono_size >= 1 "non_mono_size must satisfy non_mono_size ≥ 1"
  @assert variant in r2adam_variants_allowed "variant must be one of $(r2adam_variants_allowed)"

  return R2AdamParameterSet{T}(
    Parameter(η1, RealInterval(zero(T), one(T), lower_open = true, upper_open = true)),
    Parameter(η2, RealInterval(zero(T), one(T), lower_open = true, upper_open = true)),
    Parameter(γ1, RealInterval(one(T), T(Inf), lower_open = false, upper_open = true)),
    Parameter(γ2, RealInterval(one(T), T(Inf), lower_open = true, upper_open = true)),
    Parameter(γ3, RealInterval(zero(T), one(T), lower_open = true, upper_open = false)),
    Parameter(θ, RealInterval(zero(T), one(T) / T(2), lower_open = true, upper_open = false)),
    Parameter(κ2, RealInterval(one(T), T(Inf), lower_open = false, upper_open = true)),
    Parameter(β1, RealInterval(zero(T), one(T), lower_open = false, upper_open = true)),
    Parameter(β2, RealInterval(zero(T), one(T), lower_open = false, upper_open = true)),
    Parameter(ϵv, RealInterval(zero(T), T(Inf), lower_open = true, upper_open = true)),
    Parameter(σ0, RealInterval(zero(T), T(Inf), lower_open = true, upper_open = true)),
    Parameter(σmin, RealInterval(zero(T), T(Inf), lower_open = false, upper_open = true)),
    Parameter(non_mono_size, IntegerRange(1, typemax(Int))),
    Parameter(variant, CategoricalSet{Symbol}(r2adam_variants_allowed)),
  )
end

"""
    R2Adam(nlp; kwargs...)

A regularized quasi-Newton globalization of Adam for unconstrained optimization:

    min f(x)

At accepted step count `j`, the diagonal metric `Dₖ = diag(√(v⁺ / (1 - β₂ʲ)) + ϵv)` is formed
from the second-moment estimate, the momentum is damped in closed form to guarantee sufficient
model decrease and a gradient-related direction, and the regularization parameter `σₖ` is updated
by a reduction-ratio test (replacing a learning-rate schedule). Adam's moment estimates are updated
only on accepted steps.

Three regularization variants are available via `variant`:
- `:weighted` (default): regularizes with `½ σₖ ‖s‖²_{Dₖ}`, yielding step `sₖ = -(1 / (1 + σₖ)) Dₖ⁻¹ uₖ`.
- `:euclidean`: regularizes with `½ σₖ ‖s‖₂²`, yielding step `sₖ = -(Dₖ + σₖ I)⁻¹ uₖ`.
- `:fo`: linear progress model (`Bₖ = 0`) with `½ σₖ ‖s‖²_{Dₖ}`, yielding step `sₖ = -(1 / σₖ) Dₖ⁻¹ uₖ`.

For advanced usage, first define a `R2AdamSolver` to preallocate the memory used in the algorithm,
and then call `solve!`:

    solver = R2AdamSolver(nlp)
    solve!(solver, nlp; kwargs...)

# Arguments
- `nlp::AbstractNLPModel{T, V}` is the model to solve, see `NLPModels.jl`.

# Keyword arguments
- `η1::T = $(R2Adam_η1)`: step acceptance parameter, see [`R2AdamParameterSet`](@ref).
- `η2::T = $(R2Adam_η2)`: very-successful step threshold, see [`R2AdamParameterSet`](@ref).
- `γ1::T = $(R2Adam_γ1)`: regularization update factor on successful step, see [`R2AdamParameterSet`](@ref).
- `γ2::T = $(R2Adam_γ2)`: regularization increase factor on rejected step, see [`R2AdamParameterSet`](@ref).
- `γ3::T = $(R2Adam_γ3)`: regularization decrease factor on very successful step, see [`R2AdamParameterSet`](@ref).
- `θ::T = $(R2Adam_θ)`: sufficient-decrease parameter (`0 < θ ≤ 1/2`), see [`R2AdamParameterSet`](@ref).
- `κ2::T = $(R2Adam_κ2)`: step-length bound parameter (`κ2 ≥ 1`), see [`R2AdamParameterSet`](@ref).
- `β1::T = $(R2Adam_β1)`: first-moment decay rate (`0 ≤ β1 < 1`), see [`R2AdamParameterSet`](@ref).
- `β2::T = $(R2Adam_β2)`: second-moment decay rate (`0 ≤ β2 < 1`), see [`R2AdamParameterSet`](@ref).
- `ϵv::T = $(R2Adam_ϵv)`: diagonal metric safeguard (`ϵv > 0`), see [`R2AdamParameterSet`](@ref).
- `σ0::T = $(R2Adam_σ0)`: initial regularization parameter (`σ0 > 0`), see [`R2AdamParameterSet`](@ref).
- `σmin::T = $(R2Adam_σmin)`: minimum regularization parameter (`σmin ≥ 0`), see [`R2AdamParameterSet`](@ref).
- `non_mono_size::Int = $(R2Adam_non_mono_size)`: non-monotone history size (`1` for monotone), see [`R2AdamParameterSet`](@ref).
- `variant::Symbol = $(R2Adam_variant)`: regularization variant (`:weighted`, `:euclidean`, or `:fo`).
- `x::V = nlp.meta.x0`: the initial guess.
- `atol::T = √eps(T)`: absolute tolerance.
- `rtol::T = √eps(T)`: relative tolerance: algorithm stops when `‖∇f(xᵏ)‖ ≤ atol + rtol * ‖∇f(x⁰)‖`.
- `max_eval::Int = -1`: maximum number of evaluations of the objective function.
- `max_time::Float64 = 30.0`: maximum time limit in seconds.
- `max_iter::Int = typemax(Int)`: maximum number of iterations.
- `verbose::Int = 0`: if > 0, display iteration details every `verbose` iteration.
- `callback`: function called at each iteration, see [`Callbacks`](https://jso.dev/JSOSolvers.jl/stable/#Callbacks) section.

# Output
The value returned is a `GenericExecutionStats`, see `SolverCore.jl`.

# Examples
```jldoctest; output = false
using JSOSolvers, ADNLPModels
nlp = ADNLPModel(x -> sum(x.^2), ones(3))
stats = R2Adam(nlp)
# output
"Execution stats: first-order stationary"
```

```jldoctest; output = false
using JSOSolvers, ADNLPModels
nlp = ADNLPModel(x -> sum(x.^2), ones(3))
solver = R2AdamSolver(nlp)
stats = solve!(solver, nlp)
# output
"Execution stats: first-order stationary"
```
"""
mutable struct R2AdamSolver{T, V} <: AbstractOptimizationSolver
  x::V               # Current iterate x_k
  xt::V              # Trial iterate x_k + s_k (also scratch before trial point)
  gx::V              # Gradient g_k = ∇f(x_k)
  s::V               # Trial step s_k
  b::V               # Previous damped bias-corrected momentum b̂_{j-1}
  v::V               # Previous raw second-moment estimate v
  d::V               # Diagonal of D_k: √(v⁺ / (1 - β₂ʲ)) + ϵv
  δ::V               # Momentum difference δ_k = b̂_{j-1} - g_k
  u::V               # Damped momentum u_k = (1 - β̃_k) g_k + β̃_k b̂_{j-1} (and scratch)
  obj_vec::Vector{T} # History of objective values for non-monotone strategy (host memory)
  σ::T               # Regularization parameter σ_k
  βtilde::T          # Most recent damped momentum coefficient β̃_k
  params::R2AdamParameterSet{T}
end

function R2AdamSolver(
  nlp::AbstractNLPModel{T, V};
  η1 = get(R2Adam_η1, nlp),
  η2 = get(R2Adam_η2, nlp),
  γ1 = get(R2Adam_γ1, nlp),
  γ2 = get(R2Adam_γ2, nlp),
  γ3 = get(R2Adam_γ3, nlp),
  θ = get(R2Adam_θ, nlp),
  κ2 = get(R2Adam_κ2, nlp),
  β1 = get(R2Adam_β1, nlp),
  β2 = get(R2Adam_β2, nlp),
  ϵv = get(R2Adam_ϵv, nlp),
  σ0 = get(R2Adam_σ0, nlp),
  σmin = get(R2Adam_σmin, nlp),
  non_mono_size::Int = get(R2Adam_non_mono_size, nlp),
  variant::Symbol = get(R2Adam_variant, nlp),
) where {T, V}
  params = R2AdamParameterSet(
    nlp;
    η1 = convert(T, η1),
    η2 = convert(T, η2),
    γ1 = convert(T, γ1),
    γ2 = convert(T, γ2),
    γ3 = convert(T, γ3),
    θ = convert(T, θ),
    κ2 = convert(T, κ2),
    β1 = convert(T, β1),
    β2 = convert(T, β2),
    ϵv = convert(T, ϵv),
    σ0 = convert(T, σ0),
    σmin = convert(T, σmin),
    non_mono_size = non_mono_size,
    variant = variant,
  )

  nvar = nlp.meta.nvar
  x = V(undef, nvar)
  xt = V(undef, nvar)
  gx = V(undef, nvar)
  s = V(undef, nvar)
  b = fill!(V(undef, nvar), zero(T))
  v = fill!(V(undef, nvar), zero(T))
  d = V(undef, nvar)
  δ = V(undef, nvar)
  u = V(undef, nvar)

  x .= nlp.meta.x0
  obj_vec = fill(typemin(T), value(params.non_mono_size))
  σ = max(value(params.σmin), value(params.σ0))

  return R2AdamSolver{T, V}(x, xt, gx, s, b, v, d, δ, u, obj_vec, σ, zero(T), params)
end

function SolverCore.reset!(solver::R2AdamSolver{T}) where {T}
  fill!(solver.b, zero(T))
  fill!(solver.v, zero(T))
  fill!(solver.obj_vec, typemin(T))
  solver.σ = max(value(solver.params.σmin), value(solver.params.σ0))
  solver.βtilde = zero(T)
  return solver
end

SolverCore.reset!(solver::R2AdamSolver, ::AbstractNLPModel) = SolverCore.reset!(solver)

@doc (@doc R2AdamSolver) function R2Adam(
  nlp::AbstractNLPModel{T, V};
  η1::Real = get(R2Adam_η1, nlp),
  η2::Real = get(R2Adam_η2, nlp),
  γ1::Real = get(R2Adam_γ1, nlp),
  γ2::Real = get(R2Adam_γ2, nlp),
  γ3::Real = get(R2Adam_γ3, nlp),
  θ::Real = get(R2Adam_θ, nlp),
  κ2::Real = get(R2Adam_κ2, nlp),
  β1::Real = get(R2Adam_β1, nlp),
  β2::Real = get(R2Adam_β2, nlp),
  ϵv::Real = get(R2Adam_ϵv, nlp),
  σ0::Real = get(R2Adam_σ0, nlp),
  σmin::Real = get(R2Adam_σmin, nlp),
  non_mono_size::Int = get(R2Adam_non_mono_size, nlp),
  variant::Symbol = get(R2Adam_variant, nlp),
  kwargs...,
) where {T, V}
  solver = R2AdamSolver(
    nlp;
    η1 = convert(T, η1),
    η2 = convert(T, η2),
    γ1 = convert(T, γ1),
    γ2 = convert(T, γ2),
    γ3 = convert(T, γ3),
    θ = convert(T, θ),
    κ2 = convert(T, κ2),
    β1 = convert(T, β1),
    β2 = convert(T, β2),
    ϵv = convert(T, ϵv),
    σ0 = convert(T, σ0),
    σmin = convert(T, σmin),
    non_mono_size = non_mono_size,
    variant = variant,
  )
  return solve!(solver, nlp; kwargs...)
end

"""
    max_feasible_beta(q2, q1, q0, βcap)

Return `max { β ∈ [0, βcap] : q2 * β^2 + q1 * β + q0 ≤ 0 }` for a convex quadratic (`q2 ≥ 0`)
satisfying `q0 ≤ 0`, using a cancellation-free root formula.
"""
function max_feasible_beta(q2::T, q1::T, q0::T, βcap::T) where {T}
  βcap <= zero(T) && return zero(T)
  q0_neg = min(q0, zero(T))
  if evalpoly(βcap, (q0_neg, q1, q2)) <= zero(T)
    return βcap
  end
  abs_q0 = -q0_neg
  if q2 <= zero(T)
    return clamp(abs_q0 / q1, zero(T), βcap)
  end
  disc = sqrt(muladd(T(4) * q2, abs_q0, q1^2))
  βstar = if q1 >= zero(T)
    denom = q1 + disc
    denom > zero(T) ? (T(2) * abs_q0) / denom : zero(T)
  else
    (-q1 + disc) / (T(2) * q2)
  end
  return clamp(βstar, zero(T), βcap)
end

"""
    r2adam_damping(ak, ωk, χk, cdamp, θ, κ2, βeff)

Compute the exact closed-form damped momentum coefficient `β̃_k ∈ [0, βeff]` satisfying both
the sufficient-decrease condition and the gradient-related step-length bound.
"""
function r2adam_damping(ak::T, ωk::T, χk::T, cdamp::T, θ::T, κ2::T, βeff::T) where {T}
  βeff <= zero(T) && return zero(T)
  ak_pos = max(ak, zero(T))
  χk_pos = max(χk, zero(T))
  half = one(T) / T(2)

  # 1. Sufficient-decrease quadratic: (½ cdamp χk) β² + ((cdamp - 1) ωk) β + (θ - 1 + ½ cdamp) ak ≤ 0
  q2_sd = half * cdamp * χk_pos
  q1_sd = (cdamp - one(T)) * ωk
  q0_sd = (θ - one(T) + half * cdamp) * ak_pos
  βsd = max_feasible_beta(q2_sd, q1_sd, q0_sd, βeff)
  βsd <= zero(T) && return zero(T)

  # 2. Step-length bound: ‖u_k(β)‖_{W_k⁻¹} ≤ κ2 ‖g_k‖_{W_k⁻¹}
  unorm_sq = max(zero(T), evalpoly(βsd, (ak_pos, T(2) * ωk, χk_pos)))
  if sqrt(unorm_sq) <= κ2 * sqrt(ak_pos)
    return βsd
  end
  χk_pos <= zero(T) && return βsd

  # Scale by 1 / χk_pos so coefficients stay O(1) and cannot overflow low-precision types (e.g. Float16).
  rω = ωk / χk_pos
  rg = sqrt(ak_pos / χk_pos)
  κrg = κ2 * rg
  q0_len = (rg - κrg) * (rg + κrg)
  return max_feasible_beta(one(T), T(2) * rω, q0_len, βsd)
end

function SolverCore.solve!(
  solver::R2AdamSolver{T, V},
  nlp::AbstractNLPModel{T, V},
  stats::GenericExecutionStats{T, V};
  callback = (args...) -> nothing,
  x::V = nlp.meta.x0,
  atol::T = √eps(T),
  rtol::T = √eps(T),
  max_time::Float64 = 30.0,
  max_eval::Int = -1,
  max_iter::Int = typemax(Int),
  verbose::Int = 0,
) where {T, V}
  unconstrained(nlp) || error("R2Adam should only be called on unconstrained problems.")
  if !(nlp.meta.minimize)
    error("R2Adam only works for minimization problem")
  end

  SolverCore.reset!(stats)
  params = solver.params
  η1 = value(params.η1)
  η2 = value(params.η2)
  γ1 = value(params.γ1)
  γ2 = value(params.γ2)
  γ3 = value(params.γ3)
  θ = value(params.θ)
  κ2 = value(params.κ2)
  β1 = value(params.β1)
  β2 = value(params.β2)
  ϵv = value(params.ϵv)
  σ0 = value(params.σ0)
  σmin = value(params.σmin)
  non_mono_size = value(params.non_mono_size)
  variant = value(params.variant)

  variant in r2adam_variants_allowed || error("variant must be one of $(r2adam_variants_allowed)")
  σmin_eff = variant == :fo ? max(σmin, floatmin(T)) : σmin

  start_time = time()
  set_time!(stats, 0.0)

  x = solver.x .= x
  xt = solver.xt
  gx = solver.gx
  s = solver.s
  b = solver.b
  v = solver.v
  d = solver.d
  δ = solver.δ
  u = solver.u

  fill!(b, zero(T))
  fill!(v, zero(T))
  fill!(solver.obj_vec, typemin(T))

  set_iter!(stats, 0)
  f0 = obj(nlp, x)
  set_objective!(stats, f0)

  grad!(nlp, x, gx)
  norm_gx = norm(gx)
  set_dual_residual!(stats, norm_gx)

  σk = max(σmin_eff, σ0)
  ρk = zero(T)
  βtilde = zero(T)
  solver.σ = σk
  solver.βtilde = βtilde

  fmin = min(-one(T), f0) / eps(T)
  unbounded = f0 < fmin

  ϵ = atol + rtol * norm_gx
  optimal = norm_gx ≤ ϵ

  if optimal && verbose > 0
    @info "Optimal point found at initial point"
    @info log_header(
      [:iter, :f, :dual, :σ, :ρ, :β],
      [Int, Float64, Float64, Float64, Float64, Float64],
      hdr_override = Dict(:f => "f(x)", :dual => "‖∇f‖", :β => "β̃"),
    )
    @info log_row([stats.iter, stats.objective, norm_gx, σk, ρk, βtilde])
  elseif verbose > 0 && mod(stats.iter, verbose) == 0
    @info log_header(
      [:iter, :f, :dual, :norm_s, :σ, :ρ, :β, :dir],
      [Int, Float64, Float64, Float64, Float64, Float64, Float64, String],
      hdr_override = Dict(
        :f => "f(x)",
        :dual => "‖∇f‖",
        :norm_s => "‖s‖",
        :β => "β̃",
        :dir => "dir",
      ),
    )
    @info log_row([stats.iter, stats.objective, norm_gx, zero(T), σk, ρk, βtilde, " "])
  end

  set_status!(
    stats,
    get_status(
      nlp,
      elapsed_time = stats.elapsed_time,
      optimal = optimal,
      unbounded = unbounded,
      max_eval = max_eval,
      iter = stats.iter,
      max_iter = max_iter,
      max_time = max_time,
    ),
  )

  callback(nlp, solver, stats)
  σk = max(σmin_eff, solver.σ)
  solver.σ = σk

  done = stats.status != :unknown

  # Accepted-step state: j starts at 1, β1_pow = β1^(j-1), β2_pow = β2^j
  β1_pow = one(T)
  β2_pow = β2
  one_minus_β2 = one(T) - β2
  half = one(T) / T(2)

  new_iterate = true
  successful_iters = 0
  ak = zero(T)
  ωk = zero(T)
  χk = zero(T)
  dmax = zero(T)
  βeff = zero(T)

  while !done
    if new_iterate
      inv_bc2 = inv(one(T) - β2_pow)
      @. d = sqrt((β2 * v + one_minus_β2 * gx^2) * inv_bc2) + ϵv
      @. δ = b - gx
      βeff = iszero(β1) ? zero(T) : (β1 * (one(T) - β1_pow)) / (one(T) - β1_pow * β1)

      if variant === :euclidean
        dmax = maximum(d)
      else
        @. u = gx / d
        ak = dot(gx, u)
        ωk = dot(δ, u)
        @. u = δ / d
        χk = dot(δ, u)
      end
      new_iterate = false
    end

    if variant === :weighted
      cstep = inv(one(T) + σk)
      cdamp = cstep
    elseif variant === :fo
      cstep = inv(σk)
      cdamp = zero(T)
    else # :euclidean
      @. u = gx / (d + σk)
      ak = dot(gx, u)
      ωk = dot(δ, u)
      @. u = δ / (d + σk)
      χk = dot(δ, u)
      cstep = one(T)
      cdamp = dmax / (dmax + σk)
    end

    βtilde = r2adam_damping(ak, ωk, χk, cdamp, θ, κ2, βeff)
    solver.βtilde = βtilde
    @. u = (one(T) - βtilde) * gx + βtilde * b

    if variant === :euclidean
      @. s = -u / (d + σk)
    else
      @. s = -cstep * (u / d)
    end

    dot_gs = dot(gx, s)
    if variant === :fo
      ΔTk = -dot_gs
    else
      @. xt = d * s
      dot_sDs = dot(s, xt)
      ΔTk = -dot_gs - half * dot_sDs
    end

    @. xt = x + s
    step_underflow = mapreduce(==, &, xt, x)

    if ΔTk <= zero(T)
      ρk = -T(Inf)
      step_accepted = false
    else
      ft = obj(nlp, xt)
      ared = stats.objective - ft
      if non_mono_size > 1
        idx = mod(successful_iters, non_mono_size) + 1
        solver.obj_vec[idx] = stats.objective
        Δf_hist = maximum(solver.obj_vec) - stats.objective
        ρk = (Δf_hist + ared) / (Δf_hist + ΔTk)
      else
        ρk = ared / ΔTk
      end
      step_accepted = ρk >= η1
    end

    if step_accepted
      successful_iters += 1
      b .= u
      @. v = β2 * v + one_minus_β2 * gx^2
      β1_pow *= β1
      β2_pow *= β2

      x .= xt
      set_objective!(stats, ft)
      unbounded = ft < fmin
      if !unbounded
        grad!(nlp, x, gx)
        norm_gx = norm(gx)
      end
      new_iterate = true

      if ρk >= η2
        σk = max(σmin_eff, γ3 * σk)
      else
        σk = max(σmin_eff, γ1 * σk)
      end
    else
      σk = max(σmin_eff, γ2 * σk)
    end

    set_step_status!(stats, step_accepted ? :accepted : :rejected)
    set_iter!(stats, stats.iter + 1)
    set_time!(stats, time() - start_time)
    set_dual_residual!(stats, norm_gx)

    solver.σ = σk
    callback(nlp, solver, stats)

    norm_gx = stats.dual_feas
    σk = max(σmin_eff, solver.σ)
    solver.σ = σk
    optimal = norm_gx ≤ ϵ

    if verbose > 0 && mod(stats.iter, verbose) == 0
      dir_stat = step_accepted ? "↘" : "↗"
      @info log_row([stats.iter, stats.objective, norm_gx, norm(s), σk, ρk, βtilde, dir_stat])
    end

    if stats.status == :user
      done = true
    else
      set_status!(
        stats,
        get_status(
          nlp,
          elapsed_time = stats.elapsed_time,
          optimal = optimal,
          unbounded = unbounded,
          max_eval = max_eval,
          iter = stats.iter,
          max_iter = max_iter,
          max_time = max_time,
        ),
      )
      if stats.status == :unknown && (step_underflow || !isfinite(σk))
        set_status!(stats, :small_step)
      end
      done = stats.status != :unknown
    end
  end

  set_solution!(stats, x)
  return stats
end