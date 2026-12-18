using SolverTest

function tests()
  @testset "Testing NLP solvers" begin
    @testset "Unconstrained solvers" begin
      @testset "$name" for (name, solver) in [
        ("trunk+cg", (nlp; kwargs...) -> trunk(nlp, subsolver = :cg; kwargs...)),
        ("lbfgs", lbfgs),
        ("tron", tron),
        ("R2", R2),
        ("R2N", R2N),
        ("R2Adam", R2Adam),
        ("R2Adam_euclidean", (nlp; kwargs...) -> R2Adam(nlp; variant = :euclidean, kwargs...)),
        ("R2Adam_fo", (nlp; kwargs...) -> R2Adam(nlp; variant = :fo, kwargs...)),
        (
          "R2N_ShiftedLBFGS",
          (nlp; kwargs...) -> R2N(LBFGSModel(nlp), subsolver = ShiftedLBFGSSolver; kwargs...),
        ),
        ("fomo_r2", fomo),
        ("fomo_tr", (nlp; kwargs...) -> fomo(nlp, step_backend = JSOSolvers.tr_step(); kwargs...)),
      ]
        unconstrained_nlp(solver)
        multiprecision_nlp(solver, :unc)
      end
      @testset "$name : nonmonotone configuration" for (name, solver) in [
        ("R2", (nlp; kwargs...) -> R2(nlp, M = 2; kwargs...)),
        ("R2N", (nlp; kwargs...) -> R2N(nlp, non_mono_size = 2; kwargs...)),
        ("R2Adam", (nlp; kwargs...) -> R2Adam(nlp, non_mono_size = 2; kwargs...)),
        ("fomo_r2", (nlp; kwargs...) -> fomo(nlp, M = 2; kwargs...)),
        (
          "fomo_tr",
          (nlp; kwargs...) -> fomo(nlp, M = 2, step_backend = JSOSolvers.tr_step(); kwargs...),
        ),
      ]
        unconstrained_nlp(solver)
        multiprecision_nlp(solver, :unc)
      end
    end
    @testset "Bound-constrained solvers" begin
      @testset "$solver" for solver in [tron]
        bound_constrained_nlp(solver)
        multiprecision_nlp(solver, :unc)
        multiprecision_nlp(solver, :bnd)
      end
    end
  end
  @testset "Testing NLS solvers" begin
    @testset "Unconstrained solvers" begin
      @testset "$name" for (name, solver) in [
        ("trunk+cgls", (nls; kwargs...) -> trunk(nls, subsolver = :cgls; kwargs...)), # trunk with cgls due to multiprecision
        ("trunk full Hessian", (nls; kwargs...) -> trunk(nls, variant = :Newton; kwargs...)),
        ("tron+cgls", (nls; kwargs...) -> tron(nls, subsolver = :cgls; kwargs...)),
        ("tron full Hessian", (nls; kwargs...) -> tron(nls, variant = :Newton; kwargs...)),
        ("R2NLS_CGLS", (nls; kwargs...) -> R2NLS(nls, subsolver = CGLSSubsolver; kwargs...)),
        ("R2NLS_LSQR", (nls; kwargs...) -> R2NLS(nls, subsolver = LSQRSubsolver; kwargs...)),
        ("R2NLS_LSMR", (nls; kwargs...) -> R2NLS(nls, subsolver = LSMRSubsolver; kwargs...)),
      ]
        unconstrained_nls(solver)
        multiprecision_nls(solver, :unc)
      end
    end
    @testset "Bound-constrained solvers" begin
      @testset "$name" for (name, solver) in [
        ("tron+cgls", (nls; kwargs...) -> tron(nls, subsolver = :cgls; kwargs...)),
        ("tron full Hessian", (nls; kwargs...) -> tron(nls, variant = :Newton; kwargs...)),
      ]
        bound_constrained_nls(solver)
        multiprecision_nls(solver, :unc)
        multiprecision_nls(solver, :bnd)
      end
    end
  end
end

tests()
