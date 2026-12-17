# A problem on which trunk + MINRES-QLP detects nonpositive curvature (NPC).
#
#   f(x) = ¼x₁⁴ − ½x₁² + ½(x₂² + … + xₙ²)
#
# The x₁ part is a double well: ∂²f/∂x₁² = 3x₁² − 1 < 0 for |x₁| < 1/√3, so the Hessian is indefinite there.
# The minimizers are x = (±1, 0, …, 0), with f = −1/4.
#
# At x0 = (0.5, 0.18, …, 0.18): H = diag(−0.25, 1, …, 1) and b = −∇f = (0.375, −0.18, …, −0.18).
#  - iteration 1: bᵀHb = 0.256 > 0, so no NPC; the relative residual is still 0.70, above trunk's tolerance;
#  - iteration 2: the residual r₁ = b − Hx₁ satisfies r₁ᵀHr₁ ≈ −0.046 < 0, so MINRES-QLP detects NPC
#    and steps from x₁ along r₁ to the trust-region boundary (the step moves x₁ toward the well at 1).
#
# Run in the REPL of the benchmark environment:  include("npc_example.jl")

using Krylov, JSOSolvers, ADNLPModels, NLPModels, Printf

double_well(x) = x[1]^4 / 4 - x[1]^2 / 2 + sum(x[i]^2 for i = 2:length(x)) / 2

function npc_example(; n = 10, x0 = [0.5; fill(0.18, n - 1)], subsolvers = (:minres_qlp, :cg),
                     subsolver_verbose = 0)
  nlp = ADNLPModel(double_well, x0, name = "double well")
  for s in subsolvers
    # The callback runs after each outer iteration: record those whose subproblem detected NPC.
    npc_iters = Int[]
    callback(nlp, solver, stats) = solver.krylov_subsolver.stats.npcCount > 0 && push!(npc_iters, stats.iter)
    NLPModels.reset!(nlp)
    println("\n=== trunk + $s")
    stats = trunk(nlp; subsolver = s, verbose = 1, subsolver_verbose, callback)
    @printf("status = %s, iter = %d, f = %.6f, x₁ = %.6f, ‖∇f‖ = %.1e\n",
            stats.status, stats.iter, stats.objective, stats.solution[1], stats.dual_feas)
    println("outer iterations whose subproblem detected nonpositive curvature: ", npc_iters)
  end
end

npc_example()                                            # NPC in the first subproblem, at Krylov iteration 2
# npc_example(subsolver_verbose = 1)                     # also prints MINRES-QLP's log ("nonpositive curvature detected")
# npc_example(x0 = [0.3; fill(0.01, 9)])                 # bᵀHb < 0: NPC at Krylov iteration 1 (step along -∇f)