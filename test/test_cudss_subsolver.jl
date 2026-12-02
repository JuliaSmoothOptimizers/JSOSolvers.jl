using CUDSS

# Chained Rosenbrock written with broadcasts only, so it runs on the GPU without scalar indexing.
mutable struct ChainedRosenbrock{T, S} <: AbstractNLPModel{T, S}
  meta::NLPModelMeta{T, S}
  counters::Counters
end

ChainedRosenbrock(x0::S) where {S} =
  ChainedRosenbrock(NLPModelMeta{eltype(S), S}(length(x0); x0 = x0, nnzh = 2 * length(x0) - 1), Counters())

function NLPModels.obj(nlp::ChainedRosenbrock, x::AbstractVector)
  n = nlp.meta.nvar
  xa, xb = view(x, 1:(n - 1)), view(x, 2:n)
  return sum(10 .* (xb .- xa .^ 2) .^ 2 .+ (1 .- xa) .^ 2)
end

function NLPModels.grad!(nlp::ChainedRosenbrock, x::AbstractVector, g::AbstractVector)
  n = nlp.meta.nvar
  xa, xb = view(x, 1:(n - 1)), view(x, 2:n)
  g .= 0
  view(g, 1:(n - 1)) .= -40 .* xa .* (xb .- xa .^ 2) .- 2 .* (1 .- xa)
  view(g, 2:n) .+= 20 .* (xb .- xa .^ 2)
  return g
end

function NLPModels.hess_structure!(
  nlp::ChainedRosenbrock,
  rows::AbstractVector{<:Integer},
  cols::AbstractVector{<:Integer},
)
  n = nlp.meta.nvar
  view(rows, 1:n) .= 1:n
  view(cols, 1:n) .= 1:n
  view(rows, (n + 1):(2n - 1)) .= 2:n
  view(cols, (n + 1):(2n - 1)) .= 1:(n - 1)
  return rows, cols
end

function NLPModels.hess_coord!(
  nlp::ChainedRosenbrock,
  x::AbstractVector,
  vals::AbstractVector;
  obj_weight = one(eltype(x)),
)
  n = nlp.meta.nvar
  xa, xb = view(x, 1:(n - 1)), view(x, 2:n)
  vals .= 0
  view(vals, 1:(n - 1)) .= 120 .* xa .^ 2 .- 40 .* xb .+ 2
  view(vals, 2:n) .+= 20
  view(vals, (n + 1):(2n - 1)) .= -40 .* xa
  vals .*= obj_weight
  return vals
end

@testset "CUDSS subsolver" begin
  CUDA.allowscalar(false)
  n = 50
  x = [isodd(i) ? 0.0 : 2.0 for i = 1:n] # ∇²f(x) is indefinite
  nlp_cpu = ChainedRosenbrock(x)
  nlp = ChainedRosenbrock(CuVector(x))
  @test_throws ArgumentError CUDSSR2NSubsolver(nlp_cpu)

  ad = ADNLPModel(y -> sum(10 * (y[i + 1] - y[i]^2)^2 + (1 - y[i])^2 for i = 1:(n - 1)), x)
  H = Matrix(hess(ad, x))
  @test grad(nlp_cpu, x) ≈ grad(ad, x)
  @test Matrix(hess(nlp_cpu, x)) ≈ H

  sub = CUDSSR2NSubsolver(nlp)
  for f in fieldnames(typeof(sub))
    v = getfield(sub, f)
    v isa AbstractArray && @test(v isa CuArray || v isa cuSPARSE.CuSparseMatrixCSR)
  end
  JSOSolvers.initialize!(sub, nlp, nlp.meta.x0)
  v = collect(1.0:n)
  @test Vector(mul!(CUDA.zeros(Float64, n), sub, CuVector(v))) ≈ H * v

  λ = eigvals(Symmetric(H))
  rhs = -grad(nlp_cpu, x)
  s = CUDA.zeros(Float64, n)
  for σ in (1.0, 10.0, 100.0)
    solved, status, _, _ = sub(s, CuVector(rhs), σ, 0.0, 0.0, n)
    num_neg = count(<(0), λ .+ σ)
    @test JSOSolvers.get_inertia(sub) == (num_neg, 0)
    @test solved == (num_neg == 0)
    solved && @test Vector(s) ≈ (H + σ * I) \ rhs
  end

  rejected = Ref(0)
  cb(nlp, solver, stats) = stats.step_status == :rejected && (rejected[] += 1)
  stats = R2N(nlp; subsolver = sub, callback = cb)
  @test stats.status == :first_order
  @test rejected[] > 0

  for T in (Float32, Float64)
    nlp_T = ChainedRosenbrock(CUDA.fill(T(0.5), n))
    stats = R2N(nlp_T; subsolver = CUDSSR2NSubsolver, non_mono_size = 3)
    @test stats.status == :first_order
    @test Vector(stats.solution) ≈ ones(T, n) atol = eps(T)^(1 / 4)
  end

  solver = R2NSolver(nlp; subsolver = CUDSSR2NSubsolver(nlp))
  stats = GenericExecutionStats(nlp)
  solve!(solver, nlp, stats)
  SolverCore.reset!(solver, nlp)
  solve!(solver, nlp, stats)
  @test stats.status == :first_order
  JSOSolvers.finalize_subsolver!(sub)
  JSOSolvers.finalize_subsolver!(solver.subsolver)
end
