# Test problems written only with broadcasts and reductions, so they work with any storage
# type `S` (Vector, JLArray, CuArray, ...) without scalar indexing. Use them to check that a
# solver itself does no scalar indexing.
#
#   BroadcastRosenbrock(S, n = 10; lvar, uvar)   obj, grad!, hprod!
#   BroadcastRosenbrockNLS(S, n = 10)            residual!, jprod_residual!, jtprod_residual!
#
# Both start at x0 = 1 .+ (1:n) ./ n. The unconstrained minimizer is x = 1.
# Only the functions listed are implemented: solvers that need others (e.g. hess_coord) throw.
# Needs NLPModels only; loads no GPU package.

# f(x) = ½‖x - 1‖² + ¼‖x.^2 - 1‖²: convex, unique minimizer x = 1.
# f is separable with ∂f/∂xᵢ = xᵢ³ - 1, so with bounds the minimizer is clamp.(1, lvar, uvar).

mutable struct BroadcastRosenbrock{T, S} <: AbstractNLPModel{T, S}
  meta::NLPModelMeta{T, S}
  counters::Counters
end

function BroadcastRosenbrock(
  ::Type{S},
  n::Int = 10;
  lvar = S(fill(eltype(S)(-Inf), n)),
  uvar = S(fill(eltype(S)(Inf), n)),
) where {S}
  T = eltype(S)
  x0 = S(T[1 + i / n for i = 1:n])
  meta = NLPModelMeta{T, S}(n; x0 = x0, lvar = lvar, uvar = uvar)
  return BroadcastRosenbrock(meta, Counters())
end

function NLPModels.obj(nlp::BroadcastRosenbrock, x::AbstractVector)
  @lencheck nlp.meta.nvar x
  increment!(nlp, :neval_obj)
  return sum(abs2, x .- 1) / 2 + sum(abs2, x .^ 2 .- 1) / 4
end

function NLPModels.grad!(nlp::BroadcastRosenbrock, x::AbstractVector, g::AbstractVector)
  @lencheck nlp.meta.nvar x g
  increment!(nlp, :neval_grad)
  g .= (x .- 1) .+ (x .^ 2 .- 1) .* x
  return g
end

function NLPModels.hprod!(
  nlp::BroadcastRosenbrock,
  x::AbstractVector,
  v::AbstractVector,
  Hv::AbstractVector;
  obj_weight = one(eltype(x)),
)
  @lencheck nlp.meta.nvar x v Hv
  increment!(nlp, :neval_hprod)
  Hv .= obj_weight .* 3 .* x .^ 2 .* v
  return Hv
end

# Same objective as ½‖F(x)‖² with F(x) = [x - 1; (x.^2 - 1)/√2].
mutable struct BroadcastRosenbrockNLS{T, S} <: AbstractNLSModel{T, S}
  meta::NLPModelMeta{T, S}
  nls_meta::NLSMeta{T, S}
  counters::NLSCounters
end

function BroadcastRosenbrockNLS(::Type{S}, n::Int = 10) where {S}
  T = eltype(S)
  x0 = S(T[1 + i / n for i = 1:n])
  meta = NLPModelMeta{T, S}(n; x0 = x0)
  return BroadcastRosenbrockNLS(meta, NLSMeta{T, S}(2n, n; x0 = x0), NLSCounters())
end

function NLPModels.residual!(nls::BroadcastRosenbrockNLS, x::AbstractVector, Fx::AbstractVector)
  @lencheck nls.meta.nvar x
  @lencheck nls.nls_meta.nequ Fx
  increment!(nls, :neval_residual)
  n = nls.meta.nvar
  view(Fx, 1:n) .= x .- 1
  view(Fx, (n + 1):(2n)) .= (x .^ 2 .- 1) ./ sqrt(eltype(x)(2))
  return Fx
end

function NLPModels.jprod_residual!(
  nls::BroadcastRosenbrockNLS,
  x::AbstractVector,
  v::AbstractVector,
  Jv::AbstractVector,
)
  @lencheck nls.meta.nvar x v
  @lencheck nls.nls_meta.nequ Jv
  increment!(nls, :neval_jprod_residual)
  n = nls.meta.nvar
  view(Jv, 1:n) .= v
  view(Jv, (n + 1):(2n)) .= sqrt(eltype(x)(2)) .* x .* v
  return Jv
end

function NLPModels.jtprod_residual!(
  nls::BroadcastRosenbrockNLS,
  x::AbstractVector,
  w::AbstractVector,
  Jtw::AbstractVector,
)
  @lencheck nls.meta.nvar x Jtw
  @lencheck nls.nls_meta.nequ w
  increment!(nls, :neval_jtprod_residual)
  n = nls.meta.nvar
  Jtw .= view(w, 1:n) .+ sqrt(eltype(x)(2)) .* x .* view(w, (n + 1):(2n))
  return Jtw
end
