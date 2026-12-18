# GPU-array regression tests that run without a GPU. JLArrays is a CPU-backed GPU array type
# that forbids scalar indexing like CUDA does. The problems in `broadcast-models.jl` only use
# broadcasts and reductions, so any scalar indexing that remains comes from the solvers themselves.

using JLArrays
JLArrays.allowscalar(false)

@testset "JLArray, scalar indexing disallowed" begin
  S = JLArray{Float64, 1}
  @testset "$name" for (name, solve) in [
    ("R2", () -> R2(BroadcastRosenbrock(S))),
    ("R2 (M = 3)", () -> R2(BroadcastRosenbrock(S); M = 3)),
    ("R2N (non_mono_size = 3)", () -> R2N(BroadcastRosenbrock(S); non_mono_size = 3)),
    ("R2Adam", () -> R2Adam(BroadcastRosenbrock(S))),
    ("R2Adam (:euclidean)", () -> R2Adam(BroadcastRosenbrock(S); variant = :euclidean)),
    ("R2Adam (:fo)", () -> R2Adam(BroadcastRosenbrock(S); variant = :fo)),
    ("R2Adam (non_mono_size = 3)", () -> R2Adam(BroadcastRosenbrock(S); non_mono_size = 3)),
    ("TR", () -> TR(BroadcastRosenbrock(S))),
    ("fomo", () -> fomo(BroadcastRosenbrock(S))),
    ("fomo (M = 3)", () -> fomo(BroadcastRosenbrock(S); M = 3)),
    ("R2NLS + LSMR", () -> R2NLS(BroadcastRosenbrockNLS(S); subsolver = LSMRSubsolver)),
    ("R2NLS + LSQR", () -> R2NLS(BroadcastRosenbrockNLS(S); subsolver = LSQRSubsolver)),
    ("R2NLS + CGLS", () -> R2NLS(BroadcastRosenbrockNLS(S); subsolver = CGLSSubsolver)),
    (
      "R2NLS + LSMR (non_mono_size = 3)",
      () -> R2NLS(BroadcastRosenbrockNLS(S); subsolver = LSMRSubsolver, non_mono_size = 3),
    ),
    ("trunk", () -> trunk(BroadcastRosenbrock(S))),
    ("tron", () -> tron(BroadcastRosenbrock(S))),
    ("trunk (NLS)", () -> trunk(BroadcastRosenbrockNLS(S))),
    ("tron (NLS)", () -> tron(BroadcastRosenbrockNLS(S))),
  ]
    stats = solve()
    @test stats.status == :first_order
    @test stats.solution isa JLArray
    @test Array(stats.solution) ≈ ones(10) atol = 1e-4
  end

  # On an unconstrained problem tron skips its projections and projected Newton step, so give
  # it an active bound. ∂f/∂xᵢ = xᵢ³ - 1 < 0 for xᵢ < 1, so the solution sits on uvar = 0.5.
  # x0 starts above uvar; tron projects it onto the bounds first.
  @testset "tron (uvar = 0.5)" begin
    stats = tron(BroadcastRosenbrock(S; uvar = S(fill(0.5, 10))))
    @test stats.status == :first_order
    @test stats.solution isa JLArray
    @test Array(stats.solution) ≈ fill(0.5, 10) atol = 1e-4
  end

  # LinearOperators' L-BFGS operator always stores its pairs as Vector{Vector{T}}, so lbfgs
  # mixes CPU vectors with GPU arrays.
  @testset "lbfgs" begin
    @test_broken lbfgs(BroadcastRosenbrock(S)).status == :first_order
  end
end
