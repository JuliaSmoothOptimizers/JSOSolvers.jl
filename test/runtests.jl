# stdlib
using Printf, LinearAlgebra, Logging, SparseArrays, Test
using CUDA
# additional packages
using ADNLPModels, LinearOperators, NLPModels, NLPModelsModifiers, SolverCore, SolverTools
using NLPModelsTest, SolverParameters

# this package
using JSOSolvers

include("broadcast-models.jl")
include("test-gpu.jl")
include("test-jlarrays.jl")

@testset "Test parameterset" begin
  @testset "Test unconstrained parameters $paramset" for (paramset, fun) in (
    (LBFGSParameterSet, lbfgs),
    (TRONParameterSet, tron),
    (TRUNKParameterSet, trunk),
    (FOMOParameterSet, fomo),
    (R2NParameterSet, R2N),
    (R2AdamParameterSet, R2Adam),
  )
    nlp = BROWNDEN()
    params = eval(paramset)(nlp)
    args = Dict(
      sym => SolverParameters.value(getfield(params, sym)) for sym in fieldnames(typeof(params))
    )
    stats = fun(nlp; args...)
    @test stats.status == :first_order
  end

  @testset "Test unconstrained NLS parameters $paramset" for (paramset, fun) in (
    (TRONLSParameterSet, tron),
    (TRUNKLSParameterSet, trunk),
    (R2NLSParameterSet, R2NLS),
  )
    nls = MGH01()
    params = eval(paramset)(nls)
    args = Dict(
      sym => SolverParameters.value(getfield(params, sym)) for sym in fieldnames(typeof(params))
    )
    stats = fun(nls; args...)
    @test stats.status == :first_order
  end
end

@testset "Test FOMO initial step parameter α0 with $fun" for fun in (fomo, R2, TR)
  nlp = BROWNDEN()
  α_init = Ref(0.0)
  cb(nlp, solver, stats) = stats.iter == 0 && (α_init[] = solver.α)
  fun(nlp; α0 = 0.25, callback = cb)
  @test α_init[] == 0.25
  fun(nlp; α0 = 0.25, αmax = 0.125, callback = cb)
  @test α_init[] == 0.125
  stats = fun(nlp; callback = cb)
  @test α_init[] > 0
  @test stats.status == :first_order
end

@testset "Test R2Adam variants, exact damping, and Toint counterexample" begin
  
  # 1. Exact damping invariants: sufficient decrease and gradient-related norm bound
  ak = 4.0
  ωk = -6.0 # strong uphill momentum component
  χk = 16.0
  ck = 0.5
  θ = 0.25
  κ2 = 1.5
  βeff = 0.9
  βtilde = JSOSolvers.r2adam_damping(ak, ωk, χk, ck, θ, κ2, βeff)
  @test 0.0 <= βtilde < βeff
  pred = ck * (ak + βtilde * ωk) - 0.5 * ck^2 * (ak + 2 * βtilde * ωk + βtilde^2 * χk)
  @test pred >= θ * ck * ak - 1e-12
  @test sqrt(ak + 2 * βtilde * ωk + βtilde^2 * χk) <= κ2 * sqrt(ak) + 1e-12
  # When momentum equals gradient (δ = 0 => ωk = 0, χk = 0), no damping occurs (βtilde == βeff)
  @test JSOSolvers.r2adam_damping(ak, 0.0, 0.0, ck, θ, κ2, βeff) == βeff
  
  # 2. Initial σ0, RMSProp mode (β1 = 0), and all three variants
  nlp = ADNLPModel(x -> (x[1] - 1)^2 + 10 * (x[2] - x[1]^2)^2, [-1.2; 1.0])
  σ_init = Ref(0.0)
  cb_σ(nlp, solver, stats) = stats.iter == 0 && (σ_init[] = solver.σ)
  stats = R2Adam(nlp; σ0 = 3.5, callback = cb_σ)
  @test σ_init[] == 3.5
  @test stats.status == :first_order
  stats_rms = R2Adam(nlp; β1 = 0.0)
  @test stats_rms.status == :first_order
  for variant in (:weighted, :euclidean, :fo)
    NLPModels.reset!(nlp)
    st = R2Adam(nlp; variant = variant)
    @test st.status == :first_order
    @test isapprox(st.solution, [1.0; 1.0], atol = 1e-4)
  end
  
  # 3. Toint (2023) 1D counterexample where deterministic constant-step Adam diverges
  ϵv = 1e-8
  αbar = 1.0 / (1.0 + ϵv) # exact initial R2Adam step when σ0 -> 0
  function f_toint(x)
    t = x[1]
    if t < zero(t)
      return -t
    end
    u = t - αbar * floor(t / αbar)
    return -u + (3 / αbar) * u^2 - (2 / αbar^2) * u^3
  end
  for σ0 in (1e-6, 1.0, 100.0)
    nlp_toint = ADNLPModel(f_toint, [0.0])
    st_toint = R2Adam(nlp_toint; σ0 = σ0, ϵv = ϵv)
    @test st_toint.status == :first_order
    @test st_toint.dual_feas <= 1e-6
    @test st_toint.objective < -0.05 * αbar
  end
end

@testset "Test small residual checks $solver" for solver in
                                                  (:TrunkSolverNLS, :TronSolverNLS, :R2NLSSolver)
  nls = ADNLSModel(x -> [x[1] - 1; sin(x[2])], [-1.2; 1.0], 2)
  stats = GenericExecutionStats(nls)
  solver = eval(solver)(nls)
  SolverCore.solve!(solver, nls, stats, atol = 0.0, rtol = 0.0, Fatol = 1e-6, Frtol = 0.0)
  @test stats.status_reliable && stats.status == :small_residual
  @test stats.objective_reliable && isapprox(stats.objective, 0, atol = 1e-6)
end

@testset "Test TrunkSolverNLS residual norm scaling" begin
  nls = ADNLSModel(x -> [x[1]], [1.0], 1)
  stats = trunk(nls; atol = 0.0, rtol = 0.0, Fatol = 1.1, Frtol = 0.0, max_iter = 0)
  @test stats.status_reliable && stats.status == :small_residual
end

@testset "Test iteration limit" begin
  @testset "$fun" for fun in (R2, R2N, fomo, R2Adam,lbfgs, tron, trunk)
    f(x) = (x[1] - 1)^2 + 4 * (x[2] - x[1]^2)^2
    nlp = ADNLPModel(f, [-1.2; 1.0])

    stats = eval(fun)(nlp, max_iter = 1)
    @test stats.status == :max_iter
  end

  @testset "$(fun)-NLS" for fun in (R2NLS, tron, trunk)
    f(x) = [x[1] - 1; 2 * (x[2] - x[1]^2)]
    nlp = ADNLSModel(f, [-1.2; 1.0], 2)

    stats = eval(fun)(nlp, max_iter = 1)
    @test stats.status == :max_iter
  end
end

@testset "Test unbounded below" begin
  @testset "$fun" for fun in (R2, fomo, lbfgs, tron, trunk, R2N, R2Adam)
    T = Float64
    x0 = [T(0)]
    f(x) = -exp(x[1])
    nlp = ADNLPModel(f, x0)

    stats = eval(fun)(nlp)
    @test stats.status == :unbounded
    @test stats.objective < -one(T) / eps(T)
  end
end

include("test_hsl_subsolver.jl")
include("test_mumps_subsolver.jl")
include("test_qrmumps_subsolver.jl")
include("restart.jl")
include("callback.jl")
include("consistency.jl")
include("test_solvers.jl")
include("incompatible.jl")

if VERSION ≥ v"1.7"
  include("allocs.jl")

  @testset "Test warning for infeasible initial guess" begin
    nlp = ADNLPModel(x -> (x[1] - 1)^2 + sin(x[2])^2, [-1.2; 1.0], zeros(2), ones(2))
    @test_warn "Warning: Initial guess is not within bounds." tron(nlp, verbose = 1)
    nls = ADNLSModel(x -> [x[1] - 1; sin(x[2])], [-1.2; 1.0], 2, zeros(2), ones(2))
    @test_warn "Warning: Initial guess is not within bounds." tron(nls, verbose = 1)
  end
end

include("objgrad-on-tron.jl")

@testset "Test max_radius in TRON" begin
  max_radius = 0.00314
  increase_factor = 5.0
  function cb(nlp, solver, stats)
    @test solver.tr.radius ≤ max_radius
  end

  nlp = ADNLPModel(x -> 100 * (x[2] - x[1]^2)^2 + (x[1] - 1)^2, [-1.2; 1.0])
  stats = tron(nlp, max_radius = max_radius, increase_factor = increase_factor, callback = cb)

  nls = ADNLSModel(x -> [100 * (x[2] - x[1]^2); x[1] - 1], [-1.2; 1.0], 2)
  stats = tron(nls, max_radius = max_radius, increase_factor = increase_factor, callback = cb)
end

@testset "Preconditioner in Trunk" begin
  x0 = [-1.2; 1.0]
  nlp = ADNLPModel(x -> 100 * (x[2] - x[1]^2)^2 + (x[1] - 1)^2, x0)
  function DiagPrecon(x)
    H = Matrix(hess(nlp, x))
    λmin = minimum(eigvals(H))
    Diagonal(H + (λmin + 1e-6) * I)
  end
  M = DiagPrecon(x0)
  function callback(nlp, solver, stats)
    M[:] = DiagPrecon(solver.x)
  end
  stats = trunk(nlp, callback = callback, M = M)
  @test stats.status == :first_order
end
