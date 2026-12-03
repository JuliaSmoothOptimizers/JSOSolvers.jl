import MUMPS # loads the extension without importing MUMPS.solve!, which clashes with SolverCore.solve!

@testset "MUMPS subsolver" begin
  f(x) = (x[1] - 1)^2 + 4 * (x[2] - x[1]^2)^2
  for T in (Float32, Float64)
    stats = R2N(ADNLPModel(f, T[-1.2; 1.0]); subsolver = MUMPSR2NSubsolver)
    @test stats.status == :first_order
    @test stats.solution ≈ ones(T, 2) atol = eps(T)^(1 / 4)
  end

  nlp = BROWNDEN()
  x0 = nlp.meta.x0
  H = Matrix(hess(nlp, x0))
  sub = MUMPSR2NSubsolver(nlp)
  JSOSolvers.initialize!(sub, nlp, x0)
  v = collect(1.0:4)
  @test mul!(similar(v), sub, v) ≈ H * v
  @test JSOSolvers.get_model_hessian_norm(sub) ≈ opnorm(H, Inf)
  JSOSolvers.finalize_subsolver!(sub)

  # ∇²g(x0) = diag(2, -19.88)
  g(x) = x[1]^2 - 10 * x[2]^2 + x[2]^4
  nlp = ADNLPModel(g, [1.0, 0.1])
  x0 = nlp.meta.x0
  rhs = -grad(nlp, x0)
  s = similar(x0)
  sub = MUMPSR2NSubsolver(nlp)
  JSOSolvers.initialize!(sub, nlp, x0)
  solved, status, _, _ = sub(s, rhs, 1.0, 0.0, 0.0, 2)
  @test !solved && status == :indefinite
  @test JSOSolvers.get_inertia(sub) == (1, 0)
  solved, _, _, _ = sub(s, rhs, 25.0, 0.0, 0.0, 2)
  @test solved && JSOSolvers.get_inertia(sub) == (0, 0)
  @test s ≈ (Matrix(hess(nlp, x0)) + 25I) \ rhs

  rejected = Ref(0)
  cb(nlp, solver, stats) = stats.step_status == :rejected && (rejected[] += 1)
  stats = R2N(nlp; subsolver = sub, callback = cb)
  @test stats.status == :first_order
  @test rejected[] > 0
  @test abs(stats.solution[2]) ≈ sqrt(5) atol = 1e-6
  JSOSolvers.finalize_subsolver!(sub)

  # x[2] does not appear: H + 0I has a null pivot
  nlp = ADNLPModel(x -> x[1]^2, [1.0, 1.0])
  sub = MUMPSR2NSubsolver(nlp)
  JSOSolvers.initialize!(sub, nlp, nlp.meta.x0)
  sub(similar(nlp.meta.x0), -grad(nlp, nlp.meta.x0), 0.0, 0.0, 0.0, 2)
  @test JSOSolvers.get_inertia(sub)[2] == 1
  JSOSolvers.finalize_subsolver!(sub)

  nlp = ADNLPModel(f, [-1.2; 1.0])
  solver = R2NSolver(nlp; subsolver = MUMPSR2NSubsolver(nlp))
  stats = GenericExecutionStats(nlp)
  solve!(solver, nlp, stats)
  SolverCore.reset!(solver, nlp)
  solve!(solver, nlp, stats)
  @test stats.status == :first_order
  JSOSolvers.finalize_subsolver!(solver.subsolver)
end
