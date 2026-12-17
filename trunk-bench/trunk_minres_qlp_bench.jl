# Compare trunk's Krylov subsolvers (:cg, :cr, :minres_qlp) on harder unconstrained problems
# from OptimizationProblems.jl.
#
# From the benchmark environment (see the setup instructions):
#   julia --project=. trunk_minres_qlp_bench.jl          # n = 500
#   julia --project=. trunk_minres_qlp_bench.jl 2000     # n = 2000
# or in the REPL of that environment:
#   include("trunk_minres_qlp_bench.jl")   # only defines the functions below
#   run_one("powellsg")                     # one problem, with trunk's iteration log
#   results = bench(n = 500)                # all problems

# ADNLPModels must be loaded: it activates the extension that defines OptimizationProblems.ADNLPProblems.
using Krylov, JSOSolvers, NLPModels, SolverCore, ADNLPModels, OptimizationProblems, Printf, Logging

# The local Krylov must be the branch with the trust-region constraint in minres_qlp.
println("Krylov loaded from ", pathof(Krylov))
:radius in Krylov.kwargs_minres_qlp ||
  error("this Krylov.jl has no `radius` in minres_qlp: `dev` your Krylov.jl branch first")

# Singular or ill-conditioned Hessians, nonconvex objectives and badly scaled problems.
const PROBLEMS = [
  "powellsg",  # singular Hessian at the solution
  "nondquar",  # singular Hessian at the solution
  "penalty1", "penalty2", "vardim", "sparsine",  # ill-conditioned
  "woods", "chainwoo", "genrose", "srosenbr", "extrosnb",  # Rosenbrock-like valleys
  "noncvxu2", "noncvxun", "curly10", "sinquad", "schmvett", "eg2",  # nonconvex
  "fletcbv2", "fletchcr", "broydn7d", "tointgss", "cragglvy",
  "arwhead", "bdqrtic", "liarwhd", "edensch", "nondia", "morebv",
  "brownbs",   # badly scaled, n = 2
]
const SUBSOLVERS = (:cg, :cr, :minres_qlp)

function build_problem(name, n)
  meta = OptimizationProblems.meta
  i = findfirst(==(name), meta.name)
  i === nothing && error("unknown problem $name")
  ctor = getfield(OptimizationProblems.ADNLPProblems, Symbol(name))
  # Silence the warnings emitted when n is adjusted to the problem's structure.
  return with_logger(NullLogger()) do
    meta.variable_nvar[i] ? ctor(n = n) : ctor()
  end
end

function run_trunk(nlp, subsolver; max_time, max_eval)
  NLPModels.reset!(nlp)  # evaluation counters
  try
    stats = trunk(nlp; subsolver, max_time, max_eval)
    return (status = stats.status, iter = stats.iter, f = stats.objective, gnorm = stats.dual_feas,
            nhprod = neval_hprod(nlp), time = stats.elapsed_time)
  catch e
    @warn "$(nlp.meta.name) with $subsolver failed" exception = e
    return (status = :exception, iter = -1, f = NaN, gnorm = NaN, nhprod = -1, time = NaN)
  end
end

function bench(; n = 500, problems = PROBLEMS, subsolvers = SUBSOLVERS, max_time = 60.0, max_eval = 10_000)
  # Compile everything once, so that the timings below do not include compilation.
  warm = OptimizationProblems.ADNLPProblems.genrose(n = 10)
  foreach(s -> trunk(warm; subsolver = s), subsolvers)

  results = Dict{Tuple{String, Symbol}, NamedTuple}()
  @printf("%-9s %6s  %-11s %-15s %5s %11s %9s %7s %8s\n",
          "problem", "nvar", "subsolver", "status", "iter", "f", "‖∇f‖", "#Hv", "time(s)")
  for name in problems
    nlp = build_problem(name, n)
    for s in subsolvers
      r = run_trunk(nlp, s; max_time, max_eval)
      results[(name, s)] = r
      @printf("%-9s %6d  %-11s %-15s %5d %11.4e %9.2e %7d %8.2f\n",
              name, nlp.meta.nvar, s, r.status, r.iter, r.f, r.gnorm, r.nhprod, r.time)
    end
    println()
  end

  # Summary: problems solved, and total work on the problems that every subsolver solves.
  solved(name, s) = results[(name, s)].status == :first_order
  common = [name for name in problems if all(s -> solved(name, s), subsolvers)]
  println("Solved (status :first_order) out of $(length(problems)) problems:")
  for s in subsolvers
    nsolved = count(name -> solved(name, s), problems)
    nhprod = sum(results[(name, s)].nhprod for name in common; init = 0)
    time = sum(results[(name, s)].time for name in common; init = 0.0)
    @printf("  %-11s %3d solved;  on the %d problems solved by all: %8d Hessian-vector products, %7.2f s\n",
            s, nsolved, length(common), nhprod, time)
  end
  return results
end

# One problem with trunk's iteration log, e.g.
#   run_one("powellsg")
#   run_one("curly10"; n = 1000, subsolvers = (:minres_qlp,), subsolver_verbose = 1)
function run_one(name; n = 100, subsolvers = SUBSOLVERS, verbose = 1, subsolver_verbose = 0,
                 max_time = 60.0, max_eval = 10_000)
  nlp = build_problem(name, n)
  all_stats = Dict{Symbol, Any}()
  for s in subsolvers
    println("\n=== $name (nvar = $(nlp.meta.nvar)), trunk + $s")
    NLPModels.reset!(nlp)
    stats = trunk(nlp; subsolver = s, verbose, subsolver_verbose, max_time, max_eval)
    @printf("status = %s, iter = %d, f = %.6e, ‖∇f‖ = %.2e, Hessian-vector products = %d, time = %.2f s\n",
            stats.status, stats.iter, stats.objective, stats.dual_feas, neval_hprod(nlp), stats.elapsed_time)
    all_stats[s] = stats
  end
  return all_stats
end

# # Run the whole benchmark only when the file is executed as a script.
# if abspath(PROGRAM_FILE) == @__FILE__
#   results = bench(n = isempty(ARGS) ? 50 : parse(Int, ARGS[1]))
# end


# julia> using Revise                         # reloads your edits to Krylov/JSOSolvers without restarting
# julia> include("trunk_minres_qlp_bench.jl") # runs with n = 50
# julia> results = bench(n = 2000)            # rerun with a larger size

# # run 1 problem with default settings
# julia> include("trunk_minres_qlp_bench.jl")
# julia> s = run_one("powellsg")    # n = 100, runs :cg, :cr and :minres_qlp in turn
# julia> run_one("curly10"; n = 1000, subsolvers = (:minres_qlp,), subsolver_verbose = 1)