module JSOSolversCUDSSExt

using CUDSS, JSOSolvers, LinearAlgebra, NLPModels
using CUDSS.CUDACore: CuVector
using CUDSS.cuSPARSE: CuSparseMatrixCSR

mutable struct CUDSSLDLR2NSubsolver{T, V <: CuVector{T}} <: AbstractR2NSubsolver{T}
  solver::CudssSolver{T, Cint}
  K::CuSparseMatrixCSR{T, Cint}  # lower triangle of H + σI
  AK::CuSparseMatrixCSR{T, Cint} # nonzeros(K) = AK * vals + σ * dK
  dK::V
  H::CuSparseMatrixCSR{T, Cint}  # H with both triangles, for products
  AH::CuSparseMatrixCSR{T, Cint} # nonzeros(H) = AH * vals
  vals::V
  x::CudssMatrix{T, Cint}
  b::CudssMatrix{T, Cint}
  n::Int
  analyzed::Bool
  _finalized::Bool
end

device(x0, v) = copyto!(similar(x0, eltype(v), length(v)), v)

function pointers(idx, m)
  ptr = zeros(Int, m + 1)
  ptr[1] = 1
  for i in idx
    ptr[i + 1] += 1
  end
  return cumsum!(ptr, ptr)
end

# CSR pattern of the lower triangle (or of both triangles if `full`) of the symmetric matrix
# with coordinates (rows, cols), and the 0/1 matrix A such that nonzeros(M) = A * vals.
# Done once on the host; each update is then a sparse product on the GPU.
function csr_assembly(x0::CuVector{T}, rows, cols, n, full) where {T}
  r, c, k = Int[], Int[], Int[]
  for p in eachindex(rows, cols)
    j, i = minmax(rows[p], cols[p])
    push!(r, i)
    push!(c, j)
    push!(k, p)
    if full && i != j
      push!(r, j)
      push!(c, i)
      push!(k, p)
    end
  end
  keys = (r .- 1) .* n .+ c
  pattern = sort!(unique(full ? keys : [keys; (0:(n - 1)) .* (n + 1) .+ 1]))
  slot = searchsortedfirst.(Ref(pattern), keys)
  prow = (pattern .- 1) .÷ n .+ 1
  pcol = pattern .- (prow .- 1) .* n
  nnz = length(pattern)
  M = CuSparseMatrixCSR{T, Cint}(
    device(x0, Cint.(pointers(prow, n))),
    device(x0, Cint.(pcol)),
    fill!(similar(x0, nnz), zero(T)),
    (n, n),
  )
  A = CuSparseMatrixCSR{T, Cint}(
    device(x0, Cint.(pointers(slot, nnz))),
    device(x0, Cint.(k[sortperm(slot)])),
    fill!(similar(x0, length(k)), one(T)),
    (nnz, length(rows)),
  )
  return M, A, device(x0, T.(prow .== pcol))
end

function CUDSSLDLR2NSubsolver(nlp::AbstractNLPModel{T, V}) where {T, V}
  (T <: Union{Float32, Float64} && V <: CuVector{T}) || throw(
    ArgumentError("CUDSSR2NSubsolver requires a model with CuVector{Float32} or CuVector{Float64}"),
  )
  n, nnzh = nlp.meta.nvar, nlp.meta.nnzh
  x0 = nlp.meta.x0
  rows, cols = similar(x0, Int, nnzh), similar(x0, Int, nnzh)
  hess_structure!(nlp, rows, cols)
  rows, cols = Vector(rows), Vector(cols)
  K, AK, dK = csr_assembly(x0, rows, cols, n, false)
  H, AH, _ = csr_assembly(x0, rows, cols, n, true)
  solver = CudssSolver(K, "S", 'L')
  cudss_set(solver, "matching_alg", "none")
  vals = fill!(similar(x0, nnzh), zero(T))
  return CUDSSLDLR2NSubsolver{T, V}(
    solver,
    K,
    AK,
    dK,
    H,
    AH,
    vals,
    CudssMatrix(T, n),
    CudssMatrix(T, n),
    n,
    false,
    false,
  )
end

JSOSolvers.CUDSSR2NSubsolver(nlp) = CUDSSLDLR2NSubsolver(nlp)

function assemble!(sub::CUDSSLDLR2NSubsolver, σ)
  mul!(sub.K.nzVal, sub.AK, sub.vals)
  sub.K.nzVal .+= σ .* sub.dK
  return sub
end

function JSOSolvers.initialize!(sub::CUDSSLDLR2NSubsolver{T}, nlp, x) where {T}
  JSOSolvers.update_subsolver!(sub, nlp, x)
  if !sub.analyzed
    assemble!(sub, one(T))
    cudss("analysis", sub.solver, sub.x, sub.b)
    sub.analyzed = true
  end
  return sub
end

function JSOSolvers.update_subsolver!(sub::CUDSSLDLR2NSubsolver, nlp, x)
  hess_coord!(nlp, x, sub.vals)
  mul!(sub.H.nzVal, sub.AH, sub.vals)
  return sub
end

function JSOSolvers.get_inertia(sub::CUDSSLDLR2NSubsolver)
  npos, nneg = cudss_get(sub.solver, "inertia")
  return Int(nneg), sub.n - Int(npos) - Int(nneg)
end

function (sub::CUDSSLDLR2NSubsolver)(s, rhs, σ, atol, rtol, n; verbose = 0)
  assemble!(sub, σ)
  cudss_set(sub.solver, "info", 0)
  cudss("factorization", sub.solver, sub.x, sub.b; asynchronous = false)
  cudss_get(sub.solver, "info") == 0 || return false, :subsolver_failed_cudss, 0, 0
  num_neg, num_zero = JSOSolvers.get_inertia(sub)
  (num_neg > 0 || num_zero > 0) && return false, :indefinite, 0, 0
  cudss_update(sub.x, s)
  cudss_update(sub.b, rhs)
  cudss("solve", sub.solver, sub.x, sub.b)
  # sᵀ(H + σI)s = rhsᵀs: a negative value means the reported inertia is wrong
  dot(rhs, s) >= 0 || return false, :indefinite, 0, 0
  return true, :first_order, 1, 0
end

JSOSolvers.get_model_hessian(sub::CUDSSLDLR2NSubsolver) = sub

# ‖H‖_F, an upper bound on ‖H‖₂
JSOSolvers.get_model_hessian_norm(sub::CUDSSLDLR2NSubsolver) = norm(sub.H.nzVal)

LinearAlgebra.mul!(y::AbstractVector, sub::CUDSSLDLR2NSubsolver, x::AbstractVector) =
  mul!(y, sub.H, x)

function JSOSolvers.finalize_subsolver!(sub::CUDSSLDLR2NSubsolver)
  sub._finalized && return nothing
  sub._finalized = true
  finalize(sub.solver.data)
  return nothing
end

function JSOSolvers.reset_subsolver!(sub::CUDSSLDLR2NSubsolver, nlp::AbstractNLPModel, x)
  JSOSolvers.finalize_subsolver!(sub)
  fresh = CUDSSLDLR2NSubsolver(nlp)
  for f in fieldnames(typeof(sub))
    setfield!(sub, f, getfield(fresh, f))
  end
  JSOSolvers.update_subsolver!(sub, nlp, x)
  return sub
end

end
