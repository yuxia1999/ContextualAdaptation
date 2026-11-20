using LinearAlgebra
using SparseArrays
using Random
using IterativeSolvers

function calculate_p(edge_list, num_nodes)
    edge_list = Array(edge_list)
    P = zeros(num_nodes, num_nodes)
    in_degrees = zeros(num_nodes)

    for edge in edge_list
        source, target, weight = edge
        in_degrees[target + 1] += weight
    end

    if any(in_degrees .== 0)
        println("Error: in-degree is zero")
        return nothing
    end

    for edge in edge_list
        source, target, weight = edge
        P[target + 1, source + 1] = weight / in_degrees[target + 1]
    end

    return P
end

function edgeList2adjacencyMatrix(edge_list, num_nodes)
    adj_matrix = zeros(num_nodes, num_nodes)

    for edge in edge_list
        row, col, weight = edge[1] + 1, edge[2] + 1, edge[3]
        adj_matrix[row, col] = weight
    end

    return adj_matrix
end

function calculate_offset(group_list)
    offset = [0; cumsum(group_list)[1:end-1]]
    return offset
end

function calculate_D(edge_list, num_nodes, group_list, group_data, offset)
    D = zeros(sum(group_list), sum(group_list))
    for i in 1:num_nodes
        for m in 1:group_list[i]
            for j in 1:num_nodes
                for n in 1:group_list[j]
                    if ( j-1 in group_data[i][m])
                        D[m+offset[i], n+offset[j]] = 1
                    end
                end
            end
        end
    end
    return D
end

function calculate_A(D)
    D_transposed = transpose(D)
    row_sums = sum(D_transposed, dims=2)
    normalized_matrix = D_transposed ./ row_sums

    return normalized_matrix
end

function calculate_E(D)
    row_sums = sum(D, dims=2)
    normalized_matrix = D ./ row_sums
    return normalized_matrix
end

function adj2highorder_adj(adj, num_nodes, group_list, offset, group_data)
    group_list_np = Array(group_list)
    W = zeros(sum(group_list_np), num_nodes)

    for i in 1:num_nodes
        for m in 1:group_list[i]
            for j in 1:num_nodes
                if j - 1 in group_data[i][m]
                    W[m + offset[i] , j] = adj[i, j]
                end
            end
        end
    end

    return W
end

function multiple_payoffProcessing(PayoffMatrix, numOfStrategies)

    if (size(PayoffMatrix,1) != size(PayoffMatrix,2)) || (size(PayoffMatrix,1) != numOfStrategies) || (size(PayoffMatrix,2) != numOfStrategies)
        println("Wrong payoff matrix")
        return 0
    end

    a_yStar_bar = sum(PayoffMatrix, dims = 2)
    a_starY_bar = sum(PayoffMatrix, dims = 1)
    a_starStar_bar = 0
    a_bar = 0

    for z in 1:numOfStrategies
        a_starStar_bar += PayoffMatrix[z,z]
        for w in 1:numOfStrategies
            a_bar += PayoffMatrix[z,w]
        end
    end

    a_yStar_bar /= numOfStrategies
    a_starY_bar /= numOfStrategies
    a_starStar_bar /= numOfStrategies
    a_bar /= numOfStrategies^2

    return a_yStar_bar, a_starY_bar, a_starStar_bar, a_bar
end

function multiple_calculate_m_coefficient(A, num_nodes, offset, group_list, alpha, k,l,i,m,j,n)

    I = Diagonal(ones(num_nodes))
    sum_A_jnks = 0
    for s in 1:group_list[k]
        sum_A_jnks += A[n+offset[j], s + offset[k]]
    end

    m_kl_imjn = 1 / (num_nodes * group_list[j]) * A[n+offset[j], m+offset[i]] * ( I[i,k]*(I[l,m]*alpha + 1- alpha) - (alpha*A[n+offset[j], l+offset[k]] + (1-alpha) * sum_A_jnks) )

    return m_kl_imjn
end

function multiple_calculate_pi_mut(A, num_nodes, offset, group_list, mutation_rate)
    M = sum(group_list)
    coeff_matrix = zeros(M,M)
    b_vector = zeros(M,1)

    for i in 1:num_nodes
        for m in 1:group_list[i]
            b_vector[m+offset[i]] = -1 * mutation_rate * group_list[i] * num_nodes / M
            coeff_matrix[m+offset[i], m+offset[i]] = -1
            for j in 1:num_nodes
                for n in 1:group_list[j]
                    coeff_matrix[m+offset[i], n+offset[j]] += (1-mutation_rate) * A[n+offset[j], m+offset[i]] * group_list[i] / group_list[j]
                end
            end
        end
    end

    pi_mut_vector = idrs(coeff_matrix,b_vector)

    return pi_mut_vector
end

function multiple_calculate_omega(W, num_nodes, offset, group_list)
    M = sum(group_list)
    omega_matrix = zeros(M,M)

    W_sign = W .!= 0

    for i in 1:num_nodes
        for m in 1:group_list[i]
            for h in 1:num_nodes
                for s in 1:group_list[h]
                    omega_matrix[m+offset[i], s + offset[h]] = W[m+offset[i], h] * W_sign[s+offset[h], i]
                end
            end
        end
    end

    return omega_matrix

end

@inline num_distinct_triples(M::Int) = (M < 3) ? 0 : (M * (M - 1) * (M - 2)) ÷ 6

function build_L_vector(group_list)
    M = sum(group_list)
    L_vector = Vector{Int}(undef, M)
    pos = 1
    for gsz in group_list
        nxt = pos + gsz - 1
        L_vector[pos:nxt] .= gsz
        pos = nxt + 1
    end
    return L_vector
end

function build_sparse_rows(A, ::Type{T}=Float64) where {T}
    M = size(A, 1)
    row_cols = [Int[] for _ in 1:M]
    row_vals = [Vector{T}() for _ in 1:M]

    if issparse(A)
        rows, cols, vals = findnz(A)

        row_nnz_count = zeros(Int, M)
        for r in rows
            row_nnz_count[r] += 1
        end
        for i in 1:M
            sizehint!(row_cols[i], row_nnz_count[i])
            sizehint!(row_vals[i], row_nnz_count[i])
        end
        for t in eachindex(rows)
            r = rows[t]
            push!(row_cols[r], cols[t])
            push!(row_vals[r], T(vals[t]))
        end
    else
        for i in 1:M
            for j in 1:M
                v = A[i, j]
                if v != 0
                    push!(row_cols[i], j)
                    push!(row_vals[i], T(v))
                end
            end
        end
    end

    return row_cols, row_vals
end

function multiple_calculate_phi_secondOrder(A, num_nodes, offset, group_list, mutation_rate, numOfStrategies)
    M = sum(group_list)

    L_vector = build_L_vector(group_list)

    nnz_estimate = round(Int, M * (M - 1) / 2 * (3 + 2 * M) + M)
    I = Vector{Int}(undef, nnz_estimate)
    J = Vector{Int}(undef, nnz_estimate)
    V = Vector{Float64}(undef, nnz_estimate)
    k = 0

    b_phi_seconder = zeros(M^2)

    prefactor = 1.0 - mutation_rate
    mut_term = -mutation_rate / numOfStrategies

    for i in 1:M
        Li = L_vector[i]
        for j in i+1:M
            Lj = L_vector[j]

            index1 = (i - 1) * M + j
            index2 = (j - 1) * M + i

            b_phi_seconder[index1] = mut_term

            denom = Li + Lj

            k += 1; I[k] = index1; J[k] = index1; V[k] = -1.0

            k += 1; I[k] = index2; J[k] = index2; V[k] = 1.0
            k += 1; I[k] = index2; J[k] = index1; V[k] = -1.0

            inv_denom_prefactor = prefactor / denom
            for h in 1:M
                k += 1; I[k] = index1; J[k] = (h - 1) * M + j; V[k] = Lj * A[i, h] * inv_denom_prefactor
                k += 1; I[k] = index1; J[k] = (i - 1) * M + h; V[k] = Li * A[j, h] * inv_denom_prefactor
            end
        end
    end

    for i in 1:M
        index = (i - 1) * M + i
        b_phi_seconder[index] = 1.0
        k += 1; I[k] = index; J[k] = index; V[k] = 1.0
    end

    resize!.((I, J, V), k)

    coeff_matrix_phi_secondOrder = sparse(I, J, V, M^2, M^2)

    phi_secondOrder = idrs(coeff_matrix_phi_secondOrder, b_phi_seconder)
    phi_secondOrder_matrix = reshape(phi_secondOrder, (M, M))
    return phi_secondOrder_matrix
end

function multiple_calculate_phi_thirdOrder(A, num_nodes, offset, group_list, mutation_rate, numOfStrategies, phi_secondOrder_matrix)
    M = sum(group_list)
    M_cb = M^3

    L_vector = build_L_vector(group_list)

    nnz_estimate = round(Int, (M*(M-1)*(M-2)/6) * (12 + 3*M) + 3*M^2 + M)
    I = Vector{Int}(undef, nnz_estimate)
    J = Vector{Int}(undef, nnz_estimate)
    V = Vector{Float64}(undef, nnz_estimate)
    k_nnz = 0

    b_phi_thirdOrder = zeros(M_cb)

    prefactor = 1.0 - mutation_rate
    mut_div_numstrat = mutation_rate / numOfStrategies

    for i in 1:M
        Li = L_vector[i]
        inv_Li = 1.0 / Li
        for j in i+1:M
            Lj = L_vector[j]
            inv_Lj = 1.0 / Lj
            for k in j+1:M
                Lk = L_vector[k]
                inv_Lk = 1.0 / Lk

                idx_base = ((i-1)*M + j-1)*M + k

                b_phi_thirdOrder[idx_base] = -mut_div_numstrat * (phi_secondOrder_matrix[j, k] * inv_Li + phi_secondOrder_matrix[i, k] * inv_Lj + phi_secondOrder_matrix[i, j] * inv_Lk)

                k_nnz += 1; I[k_nnz] = idx_base; J[k_nnz] = idx_base; V[k_nnz] = -(inv_Li + inv_Lj + inv_Lk)

                permutations = [
                    ((i-1)*M + k-1)*M + j,
                    ((j-1)*M + i-1)*M + k,
                    ((j-1)*M + k-1)*M + i,
                    ((k-1)*M + i-1)*M + j,
                    ((k-1)*M + j-1)*M + i
                ]
                for idx_p in permutations
                    k_nnz += 1; I[k_nnz] = idx_p; J[k_nnz] = idx_p; V[k_nnz] = 1.0
                    k_nnz += 1; I[k_nnz] = idx_p; J[k_nnz] = idx_base; V[k_nnz] = -1.0
                end

                prefactor_inv_Li = prefactor * inv_Li
                prefactor_inv_Lj = prefactor * inv_Lj
                prefactor_inv_Lk = prefactor * inv_Lk
                for h in 1:M
                    if A[i, h] != 0.0
                        k_nnz += 1; I[k_nnz] = idx_base; J[k_nnz] = ((h-1)*M + j-1)*M + k; V[k_nnz] = A[i, h] * prefactor_inv_Li
                    end
                    if A[j, h] != 0.0
                        k_nnz += 1; I[k_nnz] = idx_base; J[k_nnz] = ((i-1)*M + h-1)*M + k; V[k_nnz] = A[j, h] * prefactor_inv_Lj
                    end
                    if A[k, h] != 0.0
                        k_nnz += 1; I[k_nnz] = idx_base; J[k_nnz] = ((i-1)*M + j-1)*M + h; V[k_nnz] = A[k, h] * prefactor_inv_Lk
                    end
                end
            end
        end
    end

    for i in 1:M
        for j in 1:M
            if i == j; continue; end
            val = phi_secondOrder_matrix[i, j]

            indices_to_set = [
                ((i-1)*M + i-1)*M + j,
                ((i-1)*M + j-1)*M + i,
                ((j-1)*M + i-1)*M + i,
            ]

            for idx in unique(indices_to_set)
                 b_phi_thirdOrder[idx] = val
                 k_nnz += 1; I[k_nnz] = idx; J[k_nnz] = idx; V[k_nnz] = 1.0
            end
        end
    end

    for i in 1:M
        index_diag = ((i-1)*M + i-1)*M + i
        b_phi_thirdOrder[index_diag] = 1.0
        k_nnz += 1; I[k_nnz] = index_diag; J[k_nnz] = index_diag; V[k_nnz] = 1.0
    end

    resize!.((I, J, V), k_nnz)
    coeff_matrix_phi_thirdOrder = sparse(I, J, V, M_cb, M_cb)

    x0 = rand(M_cb)
    for i in 1:M

        x0[((i-1)*M + i-1)*M + i] = 1.0
        for j in 1:M
            if i == j; continue; end

            val = phi_secondOrder_matrix[i, j]
            indices_to_set = [
                ((i-1)*M + i-1)*M + j,
                ((i-1)*M + j-1)*M + i,
                ((j-1)*M + i-1)*M + i,
            ]
            for idx in unique(indices_to_set)
                x0[idx] = val
            end
        end
    end

    phi_thirdOrder = idrs!(x0, coeff_matrix_phi_thirdOrder, b_phi_thirdOrder)
    return phi_thirdOrder
end

function multiple_calculate_phi_thirdOrder_v0325(
    A,
    num_nodes,
    offset,
    group_list,
    mutation_rate,
    numOfStrategies,
    phi_secondOrder_matrix
)
    M = sum(group_list)
    M_cb = M^3

    L_vector = build_L_vector(group_list)
    row_cols, row_vals = build_sparse_rows(A)
    nnzA = sum(length, row_cols)
    avg_deg = nnzA / M
    num_triples = num_distinct_triples(M)
    est_nnz = round(Int, num_triples * (11 + 3 * avg_deg) + 3 * M * (M - 1) + M)

    I = Int[]
    J = Int[]
    V = Float64[]
    sizehint!(I, est_nnz)
    sizehint!(J, est_nnz)
    sizehint!(V, est_nnz)

    b_phi_thirdOrder = zeros(Float64, M_cb)

    prefactor = 1.0 - mutation_rate
    mut_div_numstrat = mutation_rate / numOfStrategies

    @inline idx3(a, b, c) = ((a - 1) * M + (b - 1)) * M + c

    for i in 1:M
        inv_Li = 1.0 / L_vector[i]
        prefactor_inv_Li = prefactor * inv_Li

        for j in (i + 1):M
            inv_Lj = 1.0 / L_vector[j]
            prefactor_inv_Lj = prefactor * inv_Lj

            for k in (j + 1):M
                inv_Lk = 1.0 / L_vector[k]
                prefactor_inv_Lk = prefactor * inv_Lk

                idx_base = idx3(i, j, k)

                b_phi_thirdOrder[idx_base] =
                    -mut_div_numstrat * (
                        phi_secondOrder_matrix[j, k] * inv_Li +
                        phi_secondOrder_matrix[i, k] * inv_Lj +
                        phi_secondOrder_matrix[i, j] * inv_Lk
                    )

                push!(I, idx_base); push!(J, idx_base); push!(V, -(inv_Li + inv_Lj + inv_Lk))

                idx_ikj = idx3(i, k, j)
                idx_jik = idx3(j, i, k)
                idx_jki = idx3(j, k, i)
                idx_kij = idx3(k, i, j)
                idx_kji = idx3(k, j, i)

                push!(I, idx_ikj); push!(J, idx_ikj); push!(V, 1.0)
                push!(I, idx_ikj); push!(J, idx_base); push!(V, -1.0)

                push!(I, idx_jik); push!(J, idx_jik); push!(V, 1.0)
                push!(I, idx_jik); push!(J, idx_base); push!(V, -1.0)

                push!(I, idx_jki); push!(J, idx_jki); push!(V, 1.0)
                push!(I, idx_jki); push!(J, idx_base); push!(V, -1.0)

                push!(I, idx_kij); push!(J, idx_kij); push!(V, 1.0)
                push!(I, idx_kij); push!(J, idx_base); push!(V, -1.0)

                push!(I, idx_kji); push!(J, idx_kji); push!(V, 1.0)
                push!(I, idx_kji); push!(J, idx_base); push!(V, -1.0)

                cols_i = row_cols[i]
                vals_i = row_vals[i]
                for t in eachindex(cols_i)
                    h = cols_i[t]
                    push!(I, idx_base)
                    push!(J, idx3(h, j, k))
                    push!(V, vals_i[t] * prefactor_inv_Li)
                end

                cols_j = row_cols[j]
                vals_j = row_vals[j]
                for t in eachindex(cols_j)
                    h = cols_j[t]
                    push!(I, idx_base)
                    push!(J, idx3(i, h, k))
                    push!(V, vals_j[t] * prefactor_inv_Lj)
                end

                cols_k = row_cols[k]
                vals_k = row_vals[k]
                for t in eachindex(cols_k)
                    h = cols_k[t]
                    push!(I, idx_base)
                    push!(J, idx3(i, j, h))
                    push!(V, vals_k[t] * prefactor_inv_Lk)
                end
            end
        end
    end

    for i in 1:M
        for j in 1:M
            if i == j
                continue
            end

            val = phi_secondOrder_matrix[i, j]

            idx_iij = idx3(i, i, j)
            idx_iji = idx3(i, j, i)
            idx_jii = idx3(j, i, i)

            b_phi_thirdOrder[idx_iij] = val
            b_phi_thirdOrder[idx_iji] = val
            b_phi_thirdOrder[idx_jii] = val

            push!(I, idx_iij); push!(J, idx_iij); push!(V, 1.0)
            push!(I, idx_iji); push!(J, idx_iji); push!(V, 1.0)
            push!(I, idx_jii); push!(J, idx_jii); push!(V, 1.0)
        end
    end

    for i in 1:M
        idx_iii = idx3(i, i, i)
        b_phi_thirdOrder[idx_iii] = 1.0
        push!(I, idx_iii); push!(J, idx_iii); push!(V, 1.0)
    end

    coeff_matrix_phi_thirdOrder = sparse(I, J, V, M_cb, M_cb)

    x0 = copy(b_phi_thirdOrder)

    phi_thirdOrder = idrs!(x0, coeff_matrix_phi_thirdOrder, b_phi_thirdOrder)
    return phi_thirdOrder
end

function build_prefix_first(M::Int)
    prefix_first = zeros(Int, M)
    acc = 0
    for i in 2:M
        acc += ((M - (i - 1)) * (M - i)) ÷ 2
        prefix_first[i] = acc
    end
    return prefix_first
end

@inline function second_block_offset(M::Int, i::Int, j::Int)
    n = j - i - 1
    return (n <= 0) ? 0 : (n * (2M - i - j)) ÷ 2
end

@inline function triple_index_sorted(i::Int, j::Int, k::Int, M::Int, prefix_first::Vector{Int})

    return prefix_first[i] + second_block_offset(M, i, j) + (k - j)
end

@inline function sort3(a::Int, b::Int, c::Int)
    if a > b
        a, b = b, a
    end
    if b > c
        b, c = c, b
    end
    if a > b
        a, b = b, a
    end
    return a, b, c
end

@inline function inv_idx3(idx::Int, M::Int)
    t = idx - 1
    k = (t % M) + 1
    t ÷= M
    j = (t % M) + 1
    i = (t ÷ M) + 1
    return i, j, k
end

struct CompressedPhiThirdOrder{T} <: AbstractVector{T}
    x_distinct::Vector{T}
    phi_secondOrder_matrix
    M::Int
    prefix_first::Vector{Int}
end

Base.IndexStyle(::Type{<:CompressedPhiThirdOrder}) = IndexLinear()
Base.size(phi::CompressedPhiThirdOrder) = (phi.M^3,)
Base.length(phi::CompressedPhiThirdOrder) = phi.M^3
Base.eltype(::Type{CompressedPhiThirdOrder{T}}) where {T} = T

@inline function get_phi3(
    x::AbstractVector{T},
    a::Int, b::Int, c::Int,
    phi_secondOrder_matrix,
    M::Int,
    prefix_first::Vector{Int}
) where {T}
    if a == b
        if b == c
            return one(T)
        else
            return T(phi_secondOrder_matrix[a, c])
        end
    elseif a == c || b == c
        return T(phi_secondOrder_matrix[a, b])
    else
        i, j, k = sort3(a, b, c)
        return x[triple_index_sorted(i, j, k, M, prefix_first)]
    end
end

function Base.getindex(phi::CompressedPhiThirdOrder{T}, idx::Int) where {T}
    i, j, k = inv_idx3(idx, phi.M)
    return get_phi3(phi.x_distinct, i, j, k, phi.phi_secondOrder_matrix, phi.M, phi.prefix_first)
end

function Base.getindex(phi::CompressedPhiThirdOrder{T}, i::Int, j::Int, k::Int) where {T}
    return get_phi3(phi.x_distinct, i, j, k, phi.phi_secondOrder_matrix, phi.M, phi.prefix_first)
end

@inline function is_distinct_triple(a::Int, b::Int, c::Int)
    return (a != b) && (a != c) && (b != c)
end

@inline function get_distinct_x(
    x::AbstractVector{T},
    a::Int, b::Int, c::Int,
    M::Int,
    prefix_first::Vector{Int}
) where {T}
    i, j, k = sort3(a, b, c)
    return x[triple_index_sorted(i, j, k, M, prefix_first)]
end

function build_rhs_thirdOrder_distinct(
    A,
    group_list,
    mutation_rate,
    numOfStrategies,
    phi_secondOrder_matrix;
    T::Type = Float64
)
    M = sum(group_list)
    N3 = num_distinct_triples(M)

    L_vector = build_L_vector(group_list)
    prefix_first = build_prefix_first(M)
    row_cols, row_vals = build_sparse_rows(A, T)

    invL = Vector{T}(undef, M)
    for i in 1:M
        invL[i] = inv(T(L_vector[i]))
    end

    prefactor = T(1 - mutation_rate)
    mut_div_numstrat = T(mutation_rate / numOfStrategies)

    b = Vector{T}(undef, N3)
    empty_x = T[]

    idx = 0
    for i in 1:M
        inv_Li = invL[i]
        pref_i = prefactor * inv_Li
        cols_i = row_cols[i]
        vals_i = row_vals[i]

        for j in (i + 1):M
            inv_Lj = invL[j]
            pref_j = prefactor * inv_Lj
            cols_j = row_cols[j]
            vals_j = row_vals[j]

            for k in (j + 1):M
                idx += 1

                inv_Lk = invL[k]
                pref_k = prefactor * inv_Lk
                cols_k = row_cols[k]
                vals_k = row_vals[k]

                rhs = -mut_div_numstrat * (
                    T(phi_secondOrder_matrix[j, k]) * inv_Li +
                    T(phi_secondOrder_matrix[i, k]) * inv_Lj +
                    T(phi_secondOrder_matrix[i, j]) * inv_Lk
                )

                known_contrib = zero(T)

                @inbounds for t in eachindex(cols_i)
                    h = cols_i[t]
                    if !is_distinct_triple(h, j, k)
                        known_contrib += vals_i[t] * pref_i *
                            get_phi3(empty_x, h, j, k, phi_secondOrder_matrix, M, prefix_first)
                    end
                end

                @inbounds for t in eachindex(cols_j)
                    h = cols_j[t]
                    if !is_distinct_triple(i, h, k)
                        known_contrib += vals_j[t] * pref_j *
                            get_phi3(empty_x, i, h, k, phi_secondOrder_matrix, M, prefix_first)
                    end
                end

                @inbounds for t in eachindex(cols_k)
                    h = cols_k[t]
                    if !is_distinct_triple(i, j, h)
                        known_contrib += vals_k[t] * pref_k *
                            get_phi3(empty_x, i, j, h, phi_secondOrder_matrix, M, prefix_first)
                    end
                end

                b[idx] = rhs - known_contrib
            end
        end
    end

    return b, prefix_first, row_cols, row_vals, invL
end

function apply_A_thirdOrder_distinct!(
    y::AbstractVector{T},
    x::AbstractVector{T},
    row_cols,
    row_vals,
    invL::AbstractVector{T},
    M::Int,
    prefix_first::Vector{Int},
    mutation_rate
) where {T}
    prefactor = T(1 - mutation_rate)

    idx = 0
    for i in 1:M
        inv_Li = invL[i]
        pref_i = prefactor * inv_Li
        cols_i = row_cols[i]
        vals_i = row_vals[i]

        for j in (i + 1):M
            inv_Lj = invL[j]
            pref_j = prefactor * inv_Lj
            cols_j = row_cols[j]
            vals_j = row_vals[j]

            for k in (j + 1):M
                idx += 1

                inv_Lk = invL[k]
                pref_k = prefactor * inv_Lk
                cols_k = row_cols[k]
                vals_k = row_vals[k]

                s = -(inv_Li + inv_Lj + inv_Lk) * x[idx]

                @inbounds for t in eachindex(cols_i)
                    h = cols_i[t]
                    if is_distinct_triple(h, j, k)
                        s += vals_i[t] * pref_i * get_distinct_x(x, h, j, k, M, prefix_first)
                    end
                end

                @inbounds for t in eachindex(cols_j)
                    h = cols_j[t]
                    if is_distinct_triple(i, h, k)
                        s += vals_j[t] * pref_j * get_distinct_x(x, i, h, k, M, prefix_first)
                    end
                end

                @inbounds for t in eachindex(cols_k)
                    h = cols_k[t]
                    if is_distinct_triple(i, j, h)
                        s += vals_k[t] * pref_k * get_distinct_x(x, i, j, h, M, prefix_first)
                    end
                end

                y[idx] = s
            end
        end
    end

    return y
end

function bicgstab_matrixfree!(
    x::Vector{T},
    b::Vector{T},
    applyA!;
    tol::Float64 = 1e-8,
    max_iter::Int = 500,
    verbose::Bool = false,
    max_restarts::Int = 3,
    breakdown_tol::Float64 = 1e-14
) where {T}

    n = length(b)
    r = similar(b)
    Ax = similar(b)
    applyA!(Ax, x)
    @. r = b - Ax

    normb = max(norm(b), T(1e-12))
    res = norm(r) / normb

    if verbose
        println("BiCGSTAB iter = 0, relres = $res")
    end
    if res < tol
        return x
    end

    rhat = copy(r)
    p = zeros(T, n)
    v = zeros(T, n)
    s = zeros(T, n)
    t = zeros(T, n)

    rho_old = one(T)
    alpha = one(T)
    omega = one(T)

    restart_count = 0

    iter = 0
    while iter < max_iter
        iter += 1

        rho_new = dot(rhat, r)

        if !isfinite(rho_new) || abs(rho_new) < breakdown_tol
            restart_count += 1
            if restart_count > max_restarts
                error("BiCGSTAB breakdown: rho ≈ 0 after $max_restarts restarts")
            end

            if verbose
                println("BiCGSTAB restart due to rho ≈ 0 at iter = $iter")
            end

            copyto!(rhat, r)
            fill!(p, zero(T))
            fill!(v, zero(T))
            rho_old = one(T)
            alpha = one(T)
            omega = one(T)

            continue
        end

        if iter == 1 || restart_count > 0 && all(iszero, p)
            copyto!(p, r)
        else
            if !isfinite(omega) || abs(omega) < breakdown_tol
                restart_count += 1
                if restart_count > max_restarts
                    error("BiCGSTAB breakdown: omega ≈ 0 after $max_restarts restarts")
                end

                if verbose
                    println("BiCGSTAB restart due to omega ≈ 0 at iter = $iter")
                end

                copyto!(rhat, r)
                fill!(p, zero(T))
                fill!(v, zero(T))
                rho_old = one(T)
                alpha = one(T)
                omega = one(T)
                continue
            end

            beta = (rho_new / rho_old) * (alpha / omega)
            @. p = r + beta * (p - omega * v)
        end

        applyA!(v, p)
        denom = dot(rhat, v)

        if !isfinite(denom) || abs(denom) < breakdown_tol
            restart_count += 1
            if restart_count > max_restarts
                error("BiCGSTAB breakdown: dot(rhat,v) ≈ 0 after $max_restarts restarts")
            end

            if verbose
                println("BiCGSTAB restart due to dot(rhat,v) ≈ 0 at iter = $iter")
            end

            copyto!(rhat, r)
            fill!(p, zero(T))
            fill!(v, zero(T))
            rho_old = one(T)
            alpha = one(T)
            omega = one(T)
            continue
        end

        alpha = rho_new / denom
        @. s = r - alpha * v

        res_s = norm(s) / normb
        if res_s < tol
            @. x = x + alpha * p
            if verbose
                println("BiCGSTAB iter = $iter, relres = $res_s")
            end
            return x
        end

        applyA!(t, s)
        tt = dot(t, t)

        if !isfinite(tt) || abs(tt) < breakdown_tol
            restart_count += 1
            if restart_count > max_restarts
                error("BiCGSTAB breakdown: dot(t,t) ≈ 0 after $max_restarts restarts")
            end

            if verbose
                println("BiCGSTAB restart due to dot(t,t) ≈ 0 at iter = $iter")
            end

            copyto!(rhat, r)
            fill!(p, zero(T))
            fill!(v, zero(T))
            rho_old = one(T)
            alpha = one(T)
            omega = one(T)
            continue
        end

        omega = dot(t, s) / tt

        if !isfinite(omega) || abs(omega) < breakdown_tol
            restart_count += 1
            if restart_count > max_restarts
                error("BiCGSTAB breakdown: omega ≈ 0 after $max_restarts restarts")
            end

            if verbose
                println("BiCGSTAB restart due to omega ≈ 0 at iter = $iter")
            end

            copyto!(rhat, r)
            fill!(p, zero(T))
            fill!(v, zero(T))
            rho_old = one(T)
            alpha = one(T)
            omega = one(T)
            continue
        end

        @. x = x + alpha * p + omega * s
        @. r = s - omega * t

        res = norm(r) / normb
        if verbose && (iter == 1 || iter % 10 == 0 || res < tol)
            println("BiCGSTAB iter = $iter, relres = $res")
        end
        if res < tol
            return x
        end

        rho_old = rho_new
    end

    if verbose
        println("Warning: BiCGSTAB reached max_iter without convergence.")
    end
    return x
end

function solve_phi_thirdOrder_distinct_krylov(
    A,
    group_list,
    mutation_rate,
    numOfStrategies,
    phi_secondOrder_matrix;
    max_iter::Int = 500,
    tol::Float64 = 1e-8,
    verbose::Bool = false,
    T::Type = Float64,
    x0 = nothing
)
    M = sum(group_list)
    N3 = num_distinct_triples(M)

    if N3 == 0
        return T[], build_prefix_first(M)
    end

    b, prefix_first, row_cols, row_vals, invL =
        build_rhs_thirdOrder_distinct(
            A,
            group_list,
            mutation_rate,
            numOfStrategies,
            phi_secondOrder_matrix;
            T = T
        )

    x = x0 === nothing ? zeros(T, N3) : T.(copy(x0))

    applyA! = (y, xin) -> apply_A_thirdOrder_distinct!(
        y, xin,
        row_cols, row_vals, invL,
        M, prefix_first,
        mutation_rate
    )

    bicgstab_matrixfree!(
        x, b, applyA!;
        tol = tol,
        max_iter = max_iter,
        verbose = verbose,
        max_restarts = 5,
        breakdown_tol = 1e-14
    )

    return x, prefix_first
end

function multiple_calculate_phi_thirdOrder_v0326(
    A,
    num_nodes,
    offset,
    group_list,
    mutation_rate,
    numOfStrategies,
    phi_secondOrder_matrix;
    max_iter::Int = 500,
    tol::Float64 = 1e-8,
    damping::Float64 = 0.5,
    verbose::Bool = false,
    T::Type = Float64,
    x0 = nothing
)
    M = sum(group_list)

    x_distinct, prefix_first = solve_phi_thirdOrder_distinct_krylov(
        A,
        group_list,
        mutation_rate,
        numOfStrategies,
        phi_secondOrder_matrix;
        max_iter = max_iter,
        tol = tol,
        verbose = verbose,
        T = T,
        x0 = x0
    )

    return CompressedPhiThirdOrder{T}(x_distinct, phi_secondOrder_matrix, M, prefix_first)
end

function _calculate_structure_coefficient(phi_solver, edge_list, num_nodes, group_list, group_data, numOfStrategies, mutation_rate)
    offset = calculate_offset(group_list)
    D = calculate_D(edge_list, num_nodes, group_list, group_data, offset)
    A = calculate_A(D)
    adj = edgeList2adjacencyMatrix(edge_list, num_nodes)
    W = adj2highorder_adj(adj, num_nodes, group_list, offset, group_data)
    M = sum(group_list)

    pi_mut = multiple_calculate_pi_mut(A, num_nodes, offset, group_list, mutation_rate)

    omega_matrix = multiple_calculate_omega(W, num_nodes, offset, group_list)

    phi_secondOrder_matrix = multiple_calculate_phi_secondOrder(A, num_nodes, offset, group_list, mutation_rate, numOfStrategies)

    phi_thirdOrder = phi_solver(A, num_nodes, offset, group_list, mutation_rate, numOfStrategies, phi_secondOrder_matrix)

    N = numOfStrategies
    mu = mutation_rate

    phi_3_tensor = reshape(phi_thirdOrder, (M, M, M))

    node_of_member = Vector{Int}(undef, M)
    for i in 1:num_nodes
        node_of_member[(offset[i]+1):(offset[i]+group_list[i])] .= i
    end

    A_node_sum = zeros(M, num_nodes)
    for k_node in 1:num_nodes
        node_members = (1:group_list[k_node]) .+ offset[k_node]
        A_node_sum[:, k_node] = sum(A[:, node_members], dims=2)
    end

    omega_row_sum = sum(omega_matrix, dims=2)

    S_o_p2_uw = phi_secondOrder_matrix * transpose(omega_matrix)

    S_o_p2_ww = sum(omega_matrix .* phi_secondOrder_matrix, dims=2)

    lambda1, lambda2, lambda3 = 0.0, 0.0, 0.0

    C_denom = mutation_rate * (N - 1) * (N - 2)
    mu_term = N * mu
    one_minus_mu = 1 - mu
    N_sq = N^2
    N_sq_1_mu = N_sq * one_minus_mu

    @inbounds for w in 1:M
        w_node = node_of_member[w]

        weighted_phi3 = phi_3_tensor[:, w, :] * omega_matrix[w, :]

        for v in 1:M
            v_node = node_of_member[v]

            phi2_vw = phi_secondOrder_matrix[v, w]
            S_o_p2_vw_val = S_o_p2_uw[v, w]

            @inbounds for u in 1:M
                A_uv = A[u, v]
                if A_uv == 0.0 continue end

                u_node = node_of_member[u]

                m_val = A_uv * ( (v_node == w_node) - A_node_sum[u, w_node] )
                if m_val == 0.0 continue end

                term_common = pi_mut[u] / (num_nodes * group_list[u_node]) * m_val
                if term_common == 0.0 continue end

                phi2_uw = phi_secondOrder_matrix[u, w]
                phi2_wx = S_o_p2_ww[w]

                l1_val = ( -N_sq * weighted_phi3[u] + N_sq_1_mu * weighted_phi3[v]
                         + N * phi2_uw * omega_row_sum[w] + N * S_o_p2_uw[u, w]
                         - N * one_minus_mu * phi2_vw * omega_row_sum[w] - N * one_minus_mu * S_o_p2_vw_val
                         + mu_term * phi2_wx - 2 * mu )

                l2_val = ( -N_sq * weighted_phi3[u] + N_sq_1_mu * weighted_phi3[v]
                         + N * phi2_uw * omega_row_sum[w] + N * (N-1) * S_o_p2_uw[u, w]
                         - N * one_minus_mu * phi2_vw * omega_row_sum[w] - N * (N-1) * one_minus_mu * S_o_p2_vw_val
                         + mu_term * phi2_wx - mu_term )

                l3_val = ( 2*N_sq * weighted_phi3[u] - 2*N_sq_1_mu * weighted_phi3[v]
                         - N_sq * phi2_uw * omega_row_sum[w] - N_sq * S_o_p2_uw[u, w]
                         + N_sq_1_mu * phi2_vw * omega_row_sum[w] + N_sq_1_mu * S_o_p2_vw_val
                         - 2 * mu_term * phi2_wx + 2 * mu_term )

                lambda1 += term_common * l1_val
                lambda2 += term_common * l2_val
                lambda3 += term_common * l3_val
            end
        end
    end

    scaling_factor = 1.0 / C_denom
    lambda1 *= scaling_factor
    lambda2 *= scaling_factor
    lambda3 *= scaling_factor

    return lambda1, lambda2, lambda3
end

function multiple_calculate_structure_coefficient(edge_list, num_nodes, group_list, group_data, numOfStrategies, mutation_rate, alpha=0)
    return _calculate_structure_coefficient(multiple_calculate_phi_thirdOrder,
        edge_list, num_nodes, group_list, group_data, numOfStrategies, mutation_rate)
end

function multiple_calculate_structure_coefficient_v0325(edge_list, num_nodes, group_list, group_data, numOfStrategies, mutation_rate, alpha=0)
    return _calculate_structure_coefficient(multiple_calculate_phi_thirdOrder_v0325,
        edge_list, num_nodes, group_list, group_data, numOfStrategies, mutation_rate)
end

function multiple_calculate_structure_coefficient_v0326(edge_list, num_nodes, group_list, group_data, numOfStrategies, mutation_rate, alpha=0)
    return _calculate_structure_coefficient(multiple_calculate_phi_thirdOrder_v0326,
        edge_list, num_nodes, group_list, group_data, numOfStrategies, mutation_rate)
end

function ultimatumGame_payoffMatrix(k)
    PM = zeros(k^2,k^2)
    for py in 0:k-1
        for qy in 0:k-1
            for pz in 0:k-1
                for qz in 0:k-1
                    if (py >= qz) && (pz >=qy)
                        PM[(py)*k+qy+1, (pz)*k+qz+1] = 1-py/(k-1) + pz/(k-1)
                    elseif (py >= qz) && (pz <qy)
                        PM[(py)*k+qy+1, (pz)*k+qz+1] = 1-py/(k-1)
                    elseif (py < qz) && (pz >=qy)
                        PM[(py)*k+qy+1, (pz)*k+qz+1] = pz/(k-1)
                    else
                        PM[(py)*k+qy+1, (pz)*k+qz+1] = 0
                    end
                end
            end
        end
    end
    return PM
end

function ultimatumGame_payoffProcessing(k)
    a_yStar_bar = zeros(k^2)
    a_Stary_bar = zeros(k^2)
    a_bar_1 = 0
    a_bar_2 = 0
    for py in 0:k-1
        for qy in 0:k-1
            a_yStar_bar[py*k+qy+1] = ( (k^2 - (k^2-k)*qy/(k-1))*(1+qy/(k-1))/2 + (k + (k^2-k)*py/(k-1))*(1-py/(k-1)))/k^2
            a_Stary_bar[py*k+qy+1] = ( (k^2 - (k^2-k)*qy/(k-1))*(1-qy/(k-1))/2 + (k + (k^2-k)*py/(k-1))*(py/(k-1)))/k^2
        end
        a_bar_1 += (k^2/2+(3/2*k-k^2)*py/(k-1)+(3/2*k^2-3/2*k)*(py/(k-1))^2)/k^3
        a_bar_2 += (k^2/2 + k -(3/2*k-k^2)*py/(k-1)-(3/2*k^2-3/2*k)*(py/(k-1))^2)/k^3
    end
    return a_yStar_bar, a_Stary_bar,a_bar_1 ,a_bar_2
end

function ultimatumGame_pq_frequency_discrete(lambda1, lambda2, lambda3, k, selection_intensity)
    p = 1/2 + selection_intensity * ( lambda1*(1/12 + 1/(12*k)) + lambda2*(-5/12 +7/(12*k) + (k-3)*(2*k-1)/(6*k*(k-1))) + lambda3*(1//(12*k) - 1/(6*(k-1))) )
    q = 1/2 + selection_intensity * ( lambda1*(-1/12-1/(12*k))  + lambda2*(1/(6*(k-1)) - 1/(12*k))                      + lambda3*(1/(12*(k-1)) - 1/(12*k) - 1/24) )
    return p,q
end

function ultimatumGame_pq_frequency_continual(lambda1, lambda2, lambda3, selection_intensity)
    p = 1/2 + selection_intensity * ( lambda1*1/12     - lambda2*1/12)
    q = 1/2 + selection_intensity * ( lambda1*(-1/12)  - lambda3*(-1/24) )
    return p,q
end

function multiple_donationGame_K1K2(edge_list, num_nodes, group_list, group_data, mutation_rate, alpha)
    offset = calculate_offset(group_list)
    D = calculate_D(edge_list, num_nodes, group_list, group_data, offset)
    A = calculate_A(D)
    adj = edgeList2adjacencyMatrix(edge_list, num_nodes)
    W = adj2highorder_adj(adj, num_nodes, group_list, offset, group_data)
    M = sum(group_list)
    omega_matrix = multiple_calculate_omega(W, num_nodes, offset, group_list)

    omega_sum = sum(omega_matrix, dims=2)
    omega_sum_columnMatrix = repeat(reshape(omega_sum, (1,M)), inner=(M, 1))

    L_vector = vcat([repeat([x], x) for x in group_list]...)

    pi_mut = multiple_calculate_pi_mut(A, num_nodes, offset, group_list, mutation_rate)

    pi_over_L = reshape(pi_mut./L_vector, (M,1))
    pi_over_L_rowMatrix = repeat(pi_over_L, inner=(1, M))

    A_imjn_times_pi_im_over_L_im = pi_over_L_rowMatrix .* A

    delta_jn_kl_matrix = zeros(M,M)
    for i in 1:num_nodes
        m_offset = offset[i]
        group_size = group_list[i]
        delta_jn_kl_matrix[m_offset+1:m_offset+group_size, m_offset+1:m_offset+group_size] .= 1
    end

    A_sum_l = zeros(M, M)
    for i in 1:M
        for k in 1:num_nodes
            sum_A_im_kl_for_l = sum(A[i, offset[k]+1: (offset[k]+group_list[k])])
            A_sum_l[i, offset[k]+1: (offset[k]+group_list[k])] .= sum_A_im_kl_for_l
        end
    end

    K11 = 0
    K12 = 0
    K13 = 0
    K14 = 0
    K15 = 0
    K16 = 0

    K21 = 0
    K22 = 0
    K23 = 0
    K24 = 0
    K25 = 0
    K26 = 0

    phi_secondOrder_matrix = multiple_calculate_phi_secondOrder(A, num_nodes, offset, group_list, mutation_rate, 2)

    K11_temp = omega_sum_columnMatrix .* phi_secondOrder_matrix .* delta_jn_kl_matrix
    K11 = sum(A_imjn_times_pi_im_over_L_im * K11_temp) *2 * (1-mutation_rate) /(mutation_rate * num_nodes)

    K12_temp1 = omega_sum_columnMatrix .* phi_secondOrder_matrix
    K12_temp2 = A_imjn_times_pi_im_over_L_im * delta_jn_kl_matrix
    K12 = sum(K12_temp1 .* K12_temp2) * 2 / (num_nodes * mutation_rate)

    K13_temp = omega_sum_columnMatrix .* delta_jn_kl_matrix
    K13 = sum(A_imjn_times_pi_im_over_L_im * K13_temp) / num_nodes

    K14_temp = A_imjn_times_pi_im_over_L_im * phi_secondOrder_matrix
    K14 = sum(K14_temp .* omega_sum_columnMatrix .* A_sum_l) *2 *(1-mutation_rate) / (num_nodes*mutation_rate)

    K15_temp = A_sum_l .* phi_secondOrder_matrix .* omega_sum_columnMatrix
    K15 = sum(sum(K15_temp, dims=2) .* sum(A_imjn_times_pi_im_over_L_im, dims=2)) *2/(num_nodes *mutation_rate)

    K16_temp = A_sum_l .*omega_sum_columnMatrix
    K16 = sum( sum(K16_temp, dims=2) .* sum(A_imjn_times_pi_im_over_L_im, dims=2)) /num_nodes

    K21_temp1 = delta_jn_kl_matrix * omega_matrix
    K21_temp2 = K21_temp1 .* phi_secondOrder_matrix
    K21 = sum(A_imjn_times_pi_im_over_L_im * K21_temp2) * 2 * (1-mutation_rate)/ (num_nodes*mutation_rate)

    K22_temp1 = delta_jn_kl_matrix * omega_matrix
    K22_temp2 = A_imjn_times_pi_im_over_L_im * K22_temp1
    K22 = sum(K22_temp2 .* phi_secondOrder_matrix) *2 / (num_nodes * mutation_rate)

    K23 = sum(A_imjn_times_pi_im_over_L_im * delta_jn_kl_matrix * omega_matrix)/num_nodes

    K24_temp1 = omega_matrix * phi_secondOrder_matrix
    K24_temp2 = A_sum_l * K24_temp1
    K24 = sum(K24_temp2 .* A_imjn_times_pi_im_over_L_im) *2 * (1-mutation_rate) / (num_nodes * mutation_rate)

    K25_temp1 = omega_matrix * phi_secondOrder_matrix
    K25_temp2 = A_sum_l .* transpose(K25_temp1)
    K25 = sum(sum(A_imjn_times_pi_im_over_L_im, dims=2) .* sum(K25_temp2, dims=2)) *2/(num_nodes*mutation_rate)

    K26_temp1 = A_sum_l * omega_matrix
    K26 = sum(sum(A_imjn_times_pi_im_over_L_im, dims=2) .* sum(K26_temp1, dims=2)) /num_nodes

    K1 = K11 - K12 + K13 - K14 + K15 - K16
    K2 = K21 - K22 + K23 - K24 + K25 - K26

    return K1, K2
end

function multiple_calculate_structure_coefficient_BD(edge_list, num_nodes, group_list, group_data, numOfStrategies, mutation_rate, alpha=0)
    offset = calculate_offset(group_list)
    D = calculate_D(edge_list, num_nodes, group_list, group_data, offset)
    adj = edgeList2adjacencyMatrix(edge_list, num_nodes)
    W = adj2highorder_adj(adj, num_nodes, group_list, offset, group_data)
    M = sum(group_list)
    E = calculate_E(D)
    I = Diagonal(ones(num_nodes))

    omega_matrix = multiple_calculate_omega(W, num_nodes, offset, group_list)
    Ndeath_rate_vector = multiple_calculate_Ndeath_rate_vector(M, num_nodes, offset, group_list, E)
    pi_mut = multiple_calculate_pi_mut_BD(E, num_nodes, offset, group_list, mutation_rate, Ndeath_rate_vector)
    phi_secondOrder_matrix = multiple_calculate_phi_secondOrder_BD(E, num_nodes, offset, group_list, mutation_rate, numOfStrategies, Ndeath_rate_vector)
    phi_thirdOrder = multiple_calculate_phi_thirdOrder_BD(E, num_nodes, offset, group_list, mutation_rate, numOfStrategies, phi_secondOrder_matrix, Ndeath_rate_vector)

    lambda1 = 0
    lambda2 = 0
    lambda3 = 0

    for i in 1:num_nodes
        for m in 1:group_list[i]
            for j in 1:num_nodes
                Lj = group_list[j]
                for n in 1:group_list[j]
                    for k in 1:num_nodes
                        for l in 1:group_list[k]
                            for h in 1:num_nodes
                                for s in 1:group_list[h]
                                    lambda1 += 1/mutation_rate * pi_mut[m+offset[i]] * ( 1/(num_nodes*Lj) * E[n + offset[j], m+offset[i]] * (I[j,k] - 1/num_nodes)) * omega_matrix[l + offset[k], s+offset[h]] * ( -numOfStrategies^2 * phi_thirdOrder[((m + offset[i] -1) * M + (l + offset[k] ) -1)*M + (s + offset[h])] + numOfStrategies^2 * (1-mutation_rate)* phi_thirdOrder[((n + offset[j] -1) * M + (l + offset[k] ) -1)*M + (s + offset[h])] + numOfStrategies*phi_secondOrder_matrix[m+offset[i], l+offset[k]] +  numOfStrategies*phi_secondOrder_matrix[m+offset[i], s+offset[h]] - numOfStrategies* (1-mutation_rate)*phi_secondOrder_matrix[n+offset[j], l+offset[k]] - numOfStrategies* (1-mutation_rate)*phi_secondOrder_matrix[n+offset[j], s+offset[h]] + numOfStrategies*mutation_rate*phi_secondOrder_matrix[l+offset[k], s+offset[h]] -2*mutation_rate )/( (numOfStrategies-1)*(numOfStrategies-2))
                                    lambda2 += 1/mutation_rate * pi_mut[m+offset[i]] * ( 1/(num_nodes*Lj) * E[n + offset[j], m+offset[i]] * (I[j,k] - 1/num_nodes)) * omega_matrix[l + offset[k], s+offset[h]] * ( -numOfStrategies^2 * phi_thirdOrder[((m + offset[i] -1) * M + (l + offset[k] ) -1)*M + (s + offset[h])] + numOfStrategies^2 * (1-mutation_rate)* phi_thirdOrder[((n + offset[j] -1) * M + (l + offset[k] ) -1)*M + (s + offset[h])] + numOfStrategies*phi_secondOrder_matrix[m+offset[i], l+offset[k]] +  numOfStrategies*(numOfStrategies-1)*phi_secondOrder_matrix[m+offset[i], s+offset[h]] - numOfStrategies* (1-mutation_rate)*phi_secondOrder_matrix[n+offset[j], l+offset[k]] - numOfStrategies*(numOfStrategies-1)* (1-mutation_rate)*phi_secondOrder_matrix[n+offset[j], s+offset[h]] + numOfStrategies*mutation_rate*phi_secondOrder_matrix[l+offset[k], s+offset[h]] -numOfStrategies*mutation_rate )/( (numOfStrategies-1)*(numOfStrategies-2))
                                    lambda3 += 1/mutation_rate * pi_mut[m+offset[i]] * ( 1/(num_nodes*Lj) * E[n + offset[j], m+offset[i]] * (I[j,k] - 1/num_nodes)) * omega_matrix[l + offset[k], s+offset[h]] * ( 2*numOfStrategies^2 * phi_thirdOrder[((m + offset[i] -1) * M + (l + offset[k] ) -1)*M + (s + offset[h])] - 2*numOfStrategies^2 * (1-mutation_rate)* phi_thirdOrder[((n + offset[j] -1) * M + (l + offset[k] ) -1)*M + (s + offset[h])] - numOfStrategies^2*phi_secondOrder_matrix[m+offset[i], l+offset[k]] -  numOfStrategies^2*phi_secondOrder_matrix[m+offset[i], s+offset[h]] + numOfStrategies^2 * (1-mutation_rate)*phi_secondOrder_matrix[n+offset[j], l+offset[k]] + numOfStrategies^2* (1-mutation_rate)*phi_secondOrder_matrix[n+offset[j], s+offset[h]] - 2*numOfStrategies*mutation_rate*phi_secondOrder_matrix[l+offset[k], s+offset[h]] +2*numOfStrategies*mutation_rate  )/( (numOfStrategies-1)*(numOfStrategies-2))
                                end
                            end
                        end
                    end
                end
            end
        end
    end

    return lambda1, lambda2, lambda3
end

function multiple_donationGame_K1K2_BD(edge_list, num_nodes, group_list, group_data, mutation_rate, alpha=0)
    offset = calculate_offset(group_list)
    D = calculate_D(edge_list, num_nodes, group_list, group_data, offset)
    adj = edgeList2adjacencyMatrix(edge_list, num_nodes)
    W = adj2highorder_adj(adj, num_nodes, group_list, offset, group_data)
    M = sum(group_list)
    E = calculate_E(D)
    I = Diagonal(ones(num_nodes))
    omega_matrix = multiple_calculate_omega(W, num_nodes, offset, group_list)

    K1 = 0
    K2 = 0

    if mutation_rate > 0
        Ndeath_rate_vector = multiple_calculate_Ndeath_rate_vector(M, num_nodes, offset, group_list, E)
        pi_mut = multiple_calculate_pi_mut_BD(E, num_nodes, offset, group_list, mutation_rate, Ndeath_rate_vector)
        phi_secondOrder_matrix = multiple_calculate_phi_secondOrder_BD(E, num_nodes, offset, group_list, mutation_rate, 2, Ndeath_rate_vector)

        for i in 1:num_nodes
            for m in 1:group_list[i]
                for j in 1:num_nodes
                    Lj = group_list[j]
                    for n in 1:group_list[j]
                        for k in 1:num_nodes
                            for l in 1:group_list[k]
                                for h in 1:num_nodes
                                    for s in 1:group_list[h]
                                        K1 += 1/mutation_rate * pi_mut[m + offset[i]] * ( 1/(num_nodes*Lj) * E[n + offset[j], m+offset[i]] * (I[j,k] - 1/num_nodes)) * omega_matrix[l + offset[k], s + offset[h]] * ( 2*(1-mutation_rate)*phi_secondOrder_matrix[n+offset[j], l + offset[k]] - 2 *phi_secondOrder_matrix[m + offset[i], l + offset[k]] + mutation_rate )
                                        K2 += 1/mutation_rate * pi_mut[m + offset[i]] * ( 1/(num_nodes*Lj) * E[n + offset[j], m+offset[i]] * (I[j,k] - 1/num_nodes)) * omega_matrix[l + offset[k], s + offset[h]] * ( 2*(1-mutation_rate)*phi_secondOrder_matrix[n+offset[j], s + offset[h]] - 2 *phi_secondOrder_matrix[m + offset[i], s + offset[h]] + mutation_rate )
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end

    else
        println("Wrong mutation rate")
        return 0
    end

    return K1, K2

end

function multiple_donationGame_K1K2_BD_new(edge_list, num_nodes, group_list, group_data, mutation_rate, alpha=0)
    offset = calculate_offset(group_list)
    D = calculate_D(edge_list, num_nodes, group_list, group_data, offset)
    adj = edgeList2adjacencyMatrix(edge_list, num_nodes)
    W = adj2highorder_adj(adj, num_nodes, group_list, offset, group_data)
    M = sum(group_list)
    E = calculate_E(D)
    omega_matrix = multiple_calculate_omega(W, num_nodes, offset, group_list)

    Ndeath_rate_vector = multiple_calculate_Ndeath_rate_vector(M, num_nodes, offset, group_list, E)
    pi_mut = multiple_calculate_pi_mut_BD(E, num_nodes, offset, group_list, mutation_rate, Ndeath_rate_vector)
    phi_secondOrder_matrix = multiple_calculate_phi_secondOrder_BD(E, num_nodes, offset, group_list, mutation_rate, 2, Ndeath_rate_vector)

    delta_matrix = zeros(M,M)
    for i in 1:num_nodes
        m_offset = offset[i]
        group_size = group_list[i]
        delta_matrix[m_offset+1:m_offset+group_size, m_offset+1:m_offset+group_size] .= 1
    end

    L_vector = vcat([repeat([x], x) for x in group_list]...)
    pi_matrix = repeat(pi_mut', length(pi_mut), 1)
    L_matrix = repeat(L_vector, 1, M)
    M1 = pi_matrix ./L_matrix .* E

    K11 = sum(transpose(M1) * (delta_matrix.*phi_secondOrder_matrix) * omega_matrix ) *2 *(1-mutation_rate) / (num_nodes*mutation_rate)
    K12 = sum(transpose(M1) * (phi_secondOrder_matrix * omega_matrix)) *2 *(1-mutation_rate) / (num_nodes^2*mutation_rate)
    K13 = sum(((transpose(M1) * delta_matrix) .* phi_secondOrder_matrix) * omega_matrix ) *2/ (num_nodes*mutation_rate)
    K14 = sum(M1 * phi_secondOrder_matrix * omega_matrix) *2 / (num_nodes^2*mutation_rate)
    K15 = sum(transpose(M1) * delta_matrix * omega_matrix) /num_nodes
    K16 = sum(M1)*sum(omega_matrix)/num_nodes^2

    K21 = sum( transpose(M1) * ((delta_matrix * omega_matrix) .* phi_secondOrder_matrix)) *2 *(1-mutation_rate) / (num_nodes*mutation_rate)
    K22 = sum(omega_matrix * transpose(phi_secondOrder_matrix) * M1) *2 *(1-mutation_rate) / (num_nodes^2*mutation_rate)
    K23 = sum( (M1 * phi_secondOrder_matrix) .* (delta_matrix * omega_matrix) )*2/ (num_nodes*mutation_rate)
    K24 = sum(M1 * phi_secondOrder_matrix * transpose(omega_matrix)) *2 / (num_nodes^2*mutation_rate)
    K25 = sum(transpose(M1)  * delta_matrix * omega_matrix) /num_nodes
    K26 = K16

    K1 = K11 - K12 - K13 + K14 + K15 - K16
    K2 = K21 - K22 - K23 + K24 + K25 - K26

    return K1, K2

end

function multiple_calculate_pi_mut_BD(E, num_nodes, offset, group_list, mutation_rate, Ndeath_rate_vector)
    M = sum(group_list)
    coeff_matrix = zeros(M,M)
    b_vector = zeros(M,1)

    for i in 1:num_nodes
        Li = group_list[i]
        for m in 1:group_list[i]
            b_vector[m+offset[i]] = - mutation_rate * num_nodes / M
            coeff_matrix[m+offset[i], m+offset[i]] = - Ndeath_rate_vector[m+offset[i]]
            for j in 1:num_nodes
                for n in 1:group_list[j]
                    coeff_matrix[m+offset[i], n+offset[j]] += (1-mutation_rate)/Li * E[m+offset[i], n+offset[j]]
                end
            end
        end
    end

    pi_mut_vector = idrs(coeff_matrix,b_vector)
    return pi_mut_vector
end

function multiple_calculate_Ndeath_rate_vector(M, num_nodes, offset, group_list, E)
    L_vector = vcat([repeat([x], x) for x in group_list]...)
    num_columns = length(M)
    L_matrix = repeat(L_vector, 1, num_columns)
    E_over_lk = E ./ L_matrix
    Ndeath_rate_vector = sum(E_over_lk, dims=1)

    return Ndeath_rate_vector
end

function multiple_calculate_Ndeath_rate_vector_ori(M, num_nodes, offset, group_list, E)
    Ndeath_rate_vector = zeros(M)

    for i in 1:num_nodes
        for m in 1:group_list[i]
            for k in 1:num_nodes
                for l in 1:group_list[k]
                    Ndeath_rate_vector[m+offset[i]] += E[l+offset[k], m+offset[i]] / group_list[k]
                end
            end
        end
    end

    return Ndeath_rate_vector
end

function multiple_calculate_phi_secondOrder_BD(E, num_nodes, offset, group_list, mutation_rate, numOfStrategies, Ndeath_rate_vector)
    M = sum(group_list)
    coeff_matrix_phi_secondOrder = spzeros(M^2, M^2)
    b_phi_seconder = zeros(M^2)

    for i in 1:num_nodes
        for m in 1:group_list[i]
            for j in 1:num_nodes
                for n in 1:group_list[j]
                    index = (m + offset[i] -1) * M + (n + offset[j] )

                    if (i==j)&&(m==n)
                        coeff_matrix_phi_secondOrder[index,index] = 1
                        b_phi_seconder[index] = 1
                    else
                        coeff_matrix_phi_secondOrder[index,index] = -1
                        b_phi_seconder[index] = -mutation_rate / numOfStrategies

                        for h in 1:num_nodes
                            Lh = group_list[h]
                            for s in 1:group_list[h]
                                coeff_matrix_phi_secondOrder[index, (s + offset[h] -1) * M + (n + offset[j] )] += E[s+offset[h], m+offset[i]]/Lh * (1-mutation_rate)/ ( Ndeath_rate_vector[m+offset[i]] + Ndeath_rate_vector[n+offset[j]] )
                                coeff_matrix_phi_secondOrder[index, (m + offset[i] -1) * M + (s + offset[h] )] += E[s+offset[h], n+offset[j]]/Lh * (1-mutation_rate)/ ( Ndeath_rate_vector[m+offset[i]] + Ndeath_rate_vector[n+offset[j]] )
                            end
                        end
                    end
                end
            end
        end
    end

    phi_secondOrder = idrs(coeff_matrix_phi_secondOrder, b_phi_seconder)
    phi_secondOrder_matrix = reshape(phi_secondOrder, (M, M))
    return phi_secondOrder_matrix
end

function multiple_calculate_phi_thirdOrder_BD(E, num_nodes, offset, group_list, mutation_rate, numOfStrategies, phi_secondOrder_matrix, Ndeath_rate_vector)
    M = sum(group_list)
    coeff_matrix_phi_thirdOrder = spzeros(M^3, M^3)
    b_phi_thirdOrder = zeros(M^3)
    L_vector = vcat([repeat([x], x) for x in group_list]...)

    Ndeath_rate_vector_resize = Ndeath_rate_vector
    for i in 1:M
        for j in i+1:M
            for k in j+1:M

                index1 = ((i -1) * M + (j ) -1)*M + (k)
                index2 = ((i -1) * M + (k ) -1)*M + (j)
                index3 = ((j -1) * M + (i ) -1)*M + (k)
                index4 = ((k -1) * M + (i ) -1)*M + (j)
                index5 = ((j -1) * M + (k ) -1)*M + (i)
                index6 = ((k -1) * M + (j ) -1)*M + (i)
                coeff_matrix_phi_thirdOrder[index1, index1] = -1
                coeff_matrix_phi_thirdOrder[index2, index2] = 1
                coeff_matrix_phi_thirdOrder[index3, index3] = 1
                coeff_matrix_phi_thirdOrder[index4, index4] = 1
                coeff_matrix_phi_thirdOrder[index5, index5] = 1
                coeff_matrix_phi_thirdOrder[index6, index6] = 1

                b_phi_thirdOrder[index1] = -mutation_rate/(numOfStrategies * (Ndeath_rate_vector_resize[i] + Ndeath_rate_vector_resize[j] + Ndeath_rate_vector_resize[k])) * ( Ndeath_rate_vector_resize[i]*phi_secondOrder_matrix[j, k] + Ndeath_rate_vector_resize[j]*phi_secondOrder_matrix[i, k] + Ndeath_rate_vector_resize[k]*phi_secondOrder_matrix[i, j] )
                b_phi_thirdOrder[index2] = 0
                b_phi_thirdOrder[index3] = 0
                b_phi_thirdOrder[index4] = 0
                b_phi_thirdOrder[index5] = 0
                b_phi_thirdOrder[index6] = 0
                coeff_matrix_phi_thirdOrder[index2, index1] = -1
                coeff_matrix_phi_thirdOrder[index3, index1] = -1
                coeff_matrix_phi_thirdOrder[index4, index1] = -1
                coeff_matrix_phi_thirdOrder[index5, index1] = -1
                coeff_matrix_phi_thirdOrder[index6, index1] = -1

                for h in 1:M
                    Lh = L_vector[h]
                    coeff_matrix_phi_thirdOrder[index1, ((h -1) * M + (j ) -1)*M + (k)] += (1-mutation_rate) / (Lh * (Ndeath_rate_vector_resize[i] + Ndeath_rate_vector_resize[j] + Ndeath_rate_vector_resize[k])) * E[h,i]
                    coeff_matrix_phi_thirdOrder[index1, ((i -1) * M + (h ) -1)*M + (k)] += (1-mutation_rate) / (Lh * (Ndeath_rate_vector_resize[i] + Ndeath_rate_vector_resize[j] + Ndeath_rate_vector_resize[k])) * E[h,j]
                    coeff_matrix_phi_thirdOrder[index1, ((i -1) * M + (j ) -1)*M + (h)] += (1-mutation_rate) / (Lh * (Ndeath_rate_vector_resize[i] + Ndeath_rate_vector_resize[j] + Ndeath_rate_vector_resize[k])) * E[h,k]
                end
            end
        end
    end

    for i in 1:M
        for j in 1:M
            index1 = ((i -1) * M + (i ) -1)*M + (j)
            index2 = ((i -1) * M + (j ) -1)*M + (i)
            index3 = ((i -1) * M + (j ) -1)*M + (j)
            coeff_matrix_phi_thirdOrder[index1, index1] = 1
            coeff_matrix_phi_thirdOrder[index2, index2] = 1
            coeff_matrix_phi_thirdOrder[index3, index3] = 1
            b_phi_thirdOrder[index1] = phi_secondOrder_matrix[ i, j ]
            b_phi_thirdOrder[index2] = phi_secondOrder_matrix[ i, j ]
            b_phi_thirdOrder[index3] = phi_secondOrder_matrix[ i, j ]
        end
        index_diag = ((i -1) * M + (i ) -1)*M + (i)
        b_phi_thirdOrder[index_diag] = 1
    end

    phi_thirdOrder = idrs(coeff_matrix_phi_thirdOrder , b_phi_thirdOrder)
    return phi_thirdOrder
end

function multiple_calculate_structure_coefficient_PC(edge_list, num_nodes, group_list, group_data, numOfStrategies, mutation_rate, alpha=0)
    offset = calculate_offset(group_list)
    D = calculate_D(edge_list, num_nodes, group_list, group_data, offset)
    A = calculate_A(D)
    adj = edgeList2adjacencyMatrix(edge_list, num_nodes)
    W = adj2highorder_adj(adj, num_nodes, group_list, offset, group_data)
    M = sum(group_list)

    pi_mut = multiple_calculate_pi_mut_PC(A, num_nodes, offset, group_list, mutation_rate)
    omega_matrix = multiple_calculate_omega(W, num_nodes, offset, group_list)
    phi_secondOrder_matrix = multiple_calculate_phi_secondOrder_PC(A, num_nodes, offset, group_list, mutation_rate, numOfStrategies)
    phi_thirdOrder = multiple_calculate_phi_thirdOrder_PC(A, num_nodes, offset, group_list, mutation_rate, numOfStrategies, phi_secondOrder_matrix)
    I = Diagonal(ones(num_nodes))

    lambda1 = 0
    lambda2 = 0
    lambda3 = 0

    for i in 1:num_nodes
        for m in 1:group_list[i]
            for j in 1:num_nodes
                for n in 1:group_list[j]
                    for k in 1:num_nodes
                        for l in 1:group_list[k]
                            for h in 1:num_nodes
                                for s in 1:group_list[h]
                                    lambda1 += 1/mutation_rate * pi_mut[m+offset[i]] * multiple_calculate_m_coefficient_PC(A, I, num_nodes, offset, group_list, alpha, k,l,j,n,i,m) * omega_matrix[l + offset[k], s+offset[h]] * ( -numOfStrategies^2 * phi_thirdOrder[((m + offset[i] -1) * M + (l + offset[k] ) -1)*M + (s + offset[h])] + numOfStrategies^2 * (1-mutation_rate)* phi_thirdOrder[((n + offset[j] -1) * M + (l + offset[k] ) -1)*M + (s + offset[h])] + numOfStrategies*phi_secondOrder_matrix[m+offset[i], l+offset[k]] +  numOfStrategies*phi_secondOrder_matrix[m+offset[i], s+offset[h]] - numOfStrategies* (1-mutation_rate)*phi_secondOrder_matrix[n+offset[j], l+offset[k]] - numOfStrategies* (1-mutation_rate)*phi_secondOrder_matrix[n+offset[j], s+offset[h]] + numOfStrategies*mutation_rate*phi_secondOrder_matrix[l+offset[k], s+offset[h]] -2*mutation_rate )/( (numOfStrategies-1)*(numOfStrategies-2))
                                    lambda2 += 1/mutation_rate * pi_mut[m+offset[i]] * multiple_calculate_m_coefficient_PC(A, I, num_nodes, offset, group_list, alpha, k,l,j,n,i,m) * omega_matrix[l + offset[k], s+offset[h]] * ( -numOfStrategies^2 * phi_thirdOrder[((m + offset[i] -1) * M + (l + offset[k] ) -1)*M + (s + offset[h])] + numOfStrategies^2 * (1-mutation_rate)* phi_thirdOrder[((n + offset[j] -1) * M + (l + offset[k] ) -1)*M + (s + offset[h])] + numOfStrategies*phi_secondOrder_matrix[m+offset[i], l+offset[k]] +  numOfStrategies*(numOfStrategies-1)*phi_secondOrder_matrix[m+offset[i], s+offset[h]] - numOfStrategies* (1-mutation_rate)*phi_secondOrder_matrix[n+offset[j], l+offset[k]] - numOfStrategies*(numOfStrategies-1)* (1-mutation_rate)*phi_secondOrder_matrix[n+offset[j], s+offset[h]] + numOfStrategies*mutation_rate*phi_secondOrder_matrix[l+offset[k], s+offset[h]] -numOfStrategies*mutation_rate )/( (numOfStrategies-1)*(numOfStrategies-2))
                                    lambda3 += 1/mutation_rate * pi_mut[m+offset[i]] * multiple_calculate_m_coefficient_PC(A, I, num_nodes, offset, group_list, alpha, k,l,j,n,i,m) * omega_matrix[l + offset[k], s+offset[h]] * ( 2*numOfStrategies^2 * phi_thirdOrder[((m + offset[i] -1) * M + (l + offset[k] ) -1)*M + (s + offset[h])] - 2*numOfStrategies^2 * (1-mutation_rate)* phi_thirdOrder[((n + offset[j] -1) * M + (l + offset[k] ) -1)*M + (s + offset[h])] - numOfStrategies^2*phi_secondOrder_matrix[m+offset[i], l+offset[k]] -  numOfStrategies^2*phi_secondOrder_matrix[m+offset[i], s+offset[h]] + numOfStrategies^2 * (1-mutation_rate)*phi_secondOrder_matrix[n+offset[j], l+offset[k]] + numOfStrategies^2* (1-mutation_rate)*phi_secondOrder_matrix[n+offset[j], s+offset[h]] - 2*numOfStrategies*mutation_rate*phi_secondOrder_matrix[l+offset[k], s+offset[h]] +2*numOfStrategies*mutation_rate  )/( (numOfStrategies-1)*(numOfStrategies-2))
                                end
                            end
                        end
                    end
                end
            end
        end
    end

    return lambda1, lambda2, lambda3
end

function multiple_calculate_pi_mut_PC(A, num_nodes, offset, group_list, mutation_rate)
    M = sum(group_list)
    coeff_matrix = zeros(M,M)
    b_vector = zeros(M,1)

    for i in 1:num_nodes
        for m in 1:group_list[i]
            b_vector[m+offset[i]] = -2 * mutation_rate * group_list[i] * num_nodes / (M * (1+mutation_rate))
            coeff_matrix[m+offset[i], m+offset[i]] = -1
            for j in 1:num_nodes
                for n in 1:group_list[j]
                    coeff_matrix[m+offset[i], n+offset[j]] += (1-mutation_rate)/(1+mutation_rate) * A[n+offset[j], m+offset[i]] * group_list[i] / group_list[j]
                end
            end
        end
    end

    pi_mut_vector = idrs(coeff_matrix,b_vector)

    return pi_mut_vector
end

function multiple_calculate_phi_secondOrder_PC(A, num_nodes, offset, group_list, mutation_rate, numOfStrategies)
    M = sum(group_list)

    coeff_matrix_phi_secondOrder = spzeros(M^2, M^2)
    b_phi_seconder = zeros(M^2)

    for i in 1:num_nodes
        Li = group_list[i]
        for m in 1:group_list[i]
            for j in 1:num_nodes
                Lj = group_list[j]
                for n in 1:group_list[j]
                    index = (m + offset[i] -1) * M + (n + offset[j] )

                    if (i==j)&&(m==n)
                        coeff_matrix_phi_secondOrder[index,index] = 1
                        b_phi_seconder[index] = 1
                    else
                        coeff_matrix_phi_secondOrder[index,index] = -1
                        b_phi_seconder[index] = -2*mutation_rate / (numOfStrategies * (1+mutation_rate))

                        for h in 1:num_nodes
                            for s in 1:group_list[h]
                                coeff_matrix_phi_secondOrder[index, (s + offset[h] -1) * M + (n + offset[j] )] += Lj * A[m+offset[i], s+offset[h]] * (1-mutation_rate)/((Li + Lj) * (1+mutation_rate))
                                coeff_matrix_phi_secondOrder[index, (m + offset[i] -1) * M + (s + offset[h] )] += Li * A[n+offset[j], s+offset[h]] * (1-mutation_rate)/((Li + Lj) * (1+mutation_rate))
                            end
                        end
                    end
                end
            end
        end
    end

    phi_secondOrder = idrs(coeff_matrix_phi_secondOrder, b_phi_seconder)

    phi_secondOrder_matrix = reshape(phi_secondOrder, (M, M))
    return phi_secondOrder_matrix
end

function multiple_calculate_phi_thirdOrder_PC(A, num_nodes, offset, group_list, mutation_rate, numOfStrategies, phi_secondOrder_matrix)
    M = sum(group_list)
    coeff_matrix_phi_thirdOrder = spzeros(M^3, M^3)
    b_phi_thirdOrder = zeros(M^3)
    L_vector = vcat([repeat([x], x) for x in group_list]...)

    for i in 1:M
        Li = L_vector[i]
        for j in i+1:M
            Lj = L_vector[j]
            for k in j+1:M
                Lk = L_vector[k]

                index1 = ((i -1) * M + (j ) -1)*M + (k)
                index2 = ((i -1) * M + (k ) -1)*M + (j)
                index3 = ((j -1) * M + (i ) -1)*M + (k)
                index4 = ((k -1) * M + (i ) -1)*M + (j)
                index5 = ((j -1) * M + (k ) -1)*M + (i)
                index6 = ((k -1) * M + (j ) -1)*M + (i)
                coeff_matrix_phi_thirdOrder[index1, index1] = -1*(1/Li + 1/Lj + 1/Lk)
                coeff_matrix_phi_thirdOrder[index2, index2] = 1
                coeff_matrix_phi_thirdOrder[index3, index3] = 1
                coeff_matrix_phi_thirdOrder[index4, index4] = 1
                coeff_matrix_phi_thirdOrder[index5, index5] = 1
                coeff_matrix_phi_thirdOrder[index6, index6] = 1
                b_phi_thirdOrder[index1] = -2*mutation_rate/(1+mutation_rate) * ( phi_secondOrder_matrix[ j, k ]/(numOfStrategies * Li) + phi_secondOrder_matrix[ i, k ]/(numOfStrategies * Lj) + phi_secondOrder_matrix[i, j ]/(numOfStrategies * Lk))
                b_phi_thirdOrder[index2] = 0
                b_phi_thirdOrder[index3] = 0
                b_phi_thirdOrder[index4] = 0
                b_phi_thirdOrder[index5] = 0
                b_phi_thirdOrder[index6] = 0
                coeff_matrix_phi_thirdOrder[index2, index1] = -1
                coeff_matrix_phi_thirdOrder[index3, index1] = -1
                coeff_matrix_phi_thirdOrder[index4, index1] = -1
                coeff_matrix_phi_thirdOrder[index5, index1] = -1
                coeff_matrix_phi_thirdOrder[index6, index1] = -1

                for h in 1:M
                    coeff_matrix_phi_thirdOrder[index1, ((h -1) * M + (j ) -1)*M + (k)] += (1-mutation_rate)/(1+mutation_rate) * A[i, h] / Li
                    coeff_matrix_phi_thirdOrder[index1, ((i -1) * M + (h ) -1)*M + (k)] += (1-mutation_rate)/(1+mutation_rate) * A[j, h] / Lj
                    coeff_matrix_phi_thirdOrder[index1, ((i -1) * M + (j ) -1)*M + (h)] += (1-mutation_rate)/(1+mutation_rate) * A[k, h] / Lk
                end
            end
        end
    end

    for i in 1:M
        for j in 1:M
            index1 = ((i -1) * M + (i ) -1)*M + (j)
            index2 = ((i -1) * M + (j ) -1)*M + (i)
            index3 = ((i -1) * M + (j ) -1)*M + (j)
            coeff_matrix_phi_thirdOrder[index1, index1] = 1
            coeff_matrix_phi_thirdOrder[index2, index2] = 1
            coeff_matrix_phi_thirdOrder[index3, index3] = 1
            b_phi_thirdOrder[index1] = phi_secondOrder_matrix[ i, j ]
            b_phi_thirdOrder[index2] = phi_secondOrder_matrix[ i, j ]
            b_phi_thirdOrder[index3] = phi_secondOrder_matrix[ i, j ]
        end
        index_diag = ((i -1) * M + (i ) -1)*M + (i)
        b_phi_thirdOrder[index_diag] = 1
    end

    phi_thirdOrder = idrs(coeff_matrix_phi_thirdOrder , b_phi_thirdOrder)
    return phi_thirdOrder
end

function multiple_calculate_m_coefficient_PC(A, I, num_nodes, offset, group_list, alpha, k,l,i,m,j,n)

    if (i==j)&&(m==n)
        sum_A_jn_kg = 0
        for g in 1:group_list[k]
            sum_A_jn_kg += A[n+offset[j], g+offset[k]]
        end
        m_kl_im_jn=(I[j,k] - sum_A_jn_kg)/(4*num_nodes*group_list[j])

    else
        m_kl_im_jn= A[n+offset[j], m+offset[i]]*(I[i,k] - I[j,k])/(4*num_nodes*group_list[j])
    end

    return m_kl_im_jn
end

function multiple_calculate_m_coefficient_PC_vector(A, I, num_nodes, offset, group_list)
    M = sum(group_list)
    m_klimjn = zeros(M^3)
    for i in 1:num_nodes
        for m in 1:group_list[i]
            for j in 1:num_nodes
                for n in 1:group_list[j]
                    for k in 1:num_nodes
                        for l in 1:group_list[k]

                            if (i==j)&&(m==n)
                                sum_A_jn_kg = 0
                                for g in 1:group_list[k]
                                    sum_A_jn_kg += A[n+offset[j], g+offset[k]]
                                end
                                m_klimjn[ ((l + offset[k] -1) * M + (m + offset[i] ) -1)*M + (n + offset[j]) ]=(I[j,k] - sum_A_jn_kg)/(4*num_nodes*group_list[j])

                            else
                                m_klimjn[ ((l + offset[k] -1) * M + (m + offset[i] ) -1)*M + (n + offset[j]) ]= A[n+offset[j], m+offset[i]]*(I[i,k] - I[j,k])/(4*num_nodes*group_list[j])
                            end
                        end
                    end
                end
            end
        end
    end

    return m_klimjn
end

function multiple_donationGame_K1K2_PC(edge_list, num_nodes, group_list, group_data, mutation_rate, alpha=0)
    offset = calculate_offset(group_list)
    D = calculate_D(edge_list, num_nodes, group_list, group_data, offset)
    A = calculate_A(D)
    adj = edgeList2adjacencyMatrix(edge_list, num_nodes)
    W = adj2highorder_adj(adj, num_nodes, group_list, offset, group_data)
    omega_matrix = multiple_calculate_omega(W, num_nodes, offset, group_list)
    I = Diagonal(ones(num_nodes))

    K1 = 0
    K2 = 0

    if mutation_rate > 0

        pi_mut = multiple_calculate_pi_mut_PC(A, num_nodes, offset, group_list, mutation_rate)

        phi_secondOrder_matrix = multiple_calculate_phi_secondOrder_PC(A, num_nodes, offset, group_list, mutation_rate, 2)

        for i in 1:num_nodes
            for m in 1:group_list[i]
                for j in 1:num_nodes
                    for n in 1:group_list[j]
                        for k in 1:num_nodes
                            for l in 1:group_list[k]
                                for h in 1:num_nodes
                                    for s in 1:group_list[h]
                                        K1 += 1/mutation_rate * pi_mut[m + offset[i]] * multiple_calculate_m_coefficient_PC(A, I, num_nodes, offset, group_list, alpha, k,l,j,n,i,m) * omega_matrix[l + offset[k], s + offset[h]] * ( 2*(1-mutation_rate)*phi_secondOrder_matrix[n+offset[j], l + offset[k]] - 2 *phi_secondOrder_matrix[m + offset[i], l + offset[k]] + mutation_rate )
                                        K2 += 1/mutation_rate * pi_mut[m + offset[i]] * multiple_calculate_m_coefficient_PC(A, I, num_nodes, offset, group_list, alpha, k,l,j,n,i,m) * omega_matrix[l + offset[k], s + offset[h]] * ( 2*(1-mutation_rate)*phi_secondOrder_matrix[n+offset[j], s + offset[h]] - 2 *phi_secondOrder_matrix[m + offset[i], s + offset[h]] + mutation_rate )
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end

    else
        println("Wrong mutation rate")
        return 0
    end

    return K1, K2

end

function multiple_calculate_frequencyOfStrategy_vector_structureCoefficientKonwn(PayoffMatrix, numOfStrategies, lambda1, lambda2, lambda3, selection_intensity)
    a_yStar_bar, a_starY_bar, a_starStar_bar, a_bar = multiple_payoffProcessing(PayoffMatrix, numOfStrategies)

    frequency_vector = zeros(numOfStrategies)

    for y in 1:numOfStrategies
        frequency_vector[y] = 1/numOfStrategies + selection_intensity * 1/numOfStrategies * (lambda1 * (PayoffMatrix[y,y] - a_starStar_bar) +lambda2 * (a_yStar_bar[y] - a_starY_bar[y]) + lambda3*( a_yStar_bar[y] - a_bar))
    end

    return frequency_vector
end
