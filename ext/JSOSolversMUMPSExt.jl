module JSOSolversMUMPSExt

using MUMPS, JSOSolvers, LinearAlgebra, NLPModels, SparseArrays

mutable struct MUMPSLDLR2NSubsolver{T, M} <: AbstractR2NSubsolver{T}
  mumps::M
  rows::Vector{Int}
  cols::Vector{Int}
  vals::Vector{T} # Hessian values followed by the shift σ on the diagonal
  n::Int
  nnzh::Int
  _finalized::Bool
end

function MUMPSLDLR2NSubsolver(nlp::AbstractNLPModel{T, V}) where {T, V}
  n, nnzh = nlp.meta.nvar, nlp.meta.nnzh
  rows = Vector{Int}(undef, nnzh + n)
  cols = Vector{Int}(undef, nnzh + n)
  hess_structure!(nlp, view(rows, 1:nnzh), view(cols, 1:nnzh))
  rows[(nnzh + 1):end] .= 1:n
  cols[(nnzh + 1):end] .= 1:n
  vals = [zeros(T, nnzh); ones(T, n)]

  # ICNTL(24) = 1: null pivots are counted in INFOG(28); ICNTL(13) = 1: INFOG(12) also counts
  # the negative pivots of the root node
  icntl = MUMPS.get_icntl(; null_pivots = true, tree_parallelism = false)
  icntl[13] = 1
  cntl = T == Float32 ? MUMPS.default_cntl32 : MUMPS.default_cntl64
  mumps = Mumps{T}(MUMPS.mumps_symmetric, icntl, cntl; backend = MUMPS.Sequential())
  sub = MUMPSLDLR2NSubsolver{T, typeof(mumps)}(mumps, rows, cols, vals, n, nnzh, false)
  finalizer(JSOSolvers.finalize_subsolver!, sub)
  return sub
end

JSOSolvers.MUMPSR2NSubsolver(nlp) = MUMPSLDLR2NSubsolver(nlp)

function JSOSolvers.finalize_subsolver!(sub::MUMPSLDLR2NSubsolver)
  sub._finalized && return nothing
  MUMPS.finalize!(sub.mumps)
  sub._finalized = true
  return nothing
end

function JSOSolvers.initialize!(sub::MUMPSLDLR2NSubsolver, nlp, x)
  hess_coord!(nlp, x, view(sub.vals, 1:(sub.nnzh)))
  return sub
end

function JSOSolvers.update_subsolver!(sub::MUMPSLDLR2NSubsolver, nlp, x)
  hess_coord!(nlp, x, view(sub.vals, 1:(sub.nnzh)))
  return sub
end

JSOSolvers.get_inertia(sub::MUMPSLDLR2NSubsolver) =
  Int(sub.mumps.infog[12]), Int(sub.mumps.infog[28])

function (sub::MUMPSLDLR2NSubsolver)(s, rhs, σ, atol, rtol, n; verbose = 0)
  sub.vals[(sub.nnzh + 1):end] .= σ
  # MUMPS reads the upper triangle of a symmetric matrix; NLPModels returns the lower one
  MUMPS.associate_matrix!(sub.mumps, sparse(sub.cols, sub.rows, sub.vals, n, n))
  # factorize! does nothing on an instance that is already factored: go back to the analyzed
  # state, as in MUMPS.mumps_det!, so that the analysis is reused (the pattern does not change)
  MUMPS.is_factored(sub.mumps.job) && MUMPS.set_job!(sub.mumps, MUMPS.ANALYZE)
  MUMPS.factorize!(sub.mumps)
  sub.mumps.err < 0 && return false, :subsolver_failed_mumps, 0, 0
  num_neg, num_zero = JSOSolvers.get_inertia(sub)
  (num_neg > 0 || num_zero > 0) && return false, :indefinite, 0, 0
  s .= MUMPS.solve(sub.mumps, rhs)
  sub.mumps.err < 0 && return false, :subsolver_failed_mumps, 0, 0
  return true, :first_order, 1, 0
end

JSOSolvers.get_model_hessian(sub::MUMPSLDLR2NSubsolver) = sub

function JSOSolvers.get_model_hessian_norm(sub::MUMPSLDLR2NSubsolver{T}) where {T}
  row_sums = zeros(T, sub.n)
  for k = 1:(sub.nnzh)
    i, j, v = sub.rows[k], sub.cols[k], abs(sub.vals[k])
    row_sums[i] += v
    i != j && (row_sums[j] += v)
  end
  return maximum(row_sums)
end

function LinearAlgebra.mul!(y::AbstractVector, sub::MUMPSLDLR2NSubsolver, x::AbstractVector)
  coo_sym_prod!(
    view(sub.rows, 1:(sub.nnzh)),
    view(sub.cols, 1:(sub.nnzh)),
    view(sub.vals, 1:(sub.nnzh)),
    x,
    y,
  )
end

function JSOSolvers.reset_subsolver!(sub::MUMPSLDLR2NSubsolver, nlp::AbstractNLPModel, x)
  JSOSolvers.finalize_subsolver!(sub)
  fresh = MUMPSLDLR2NSubsolver(nlp)
  for f in fieldnames(typeof(sub))
    setfield!(sub, f, getfield(fresh, f))
  end
  fresh._finalized = true # sub now owns the MUMPS instance
  JSOSolvers.initialize!(sub, nlp, x)
  return sub
end

end
