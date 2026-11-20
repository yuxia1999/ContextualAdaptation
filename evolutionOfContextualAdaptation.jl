using Random
using SparseArrays
using Distributions: Categorical

function _contextual_neighbors(edge_list, num_nodes)
    adjacency = spzeros(num_nodes, num_nodes)
    for (i, j, weight) in edge_list
        i != j || throw(ArgumentError("self-loops are not supported"))
        adjacency[i + 1, j + 1] = weight
    end

    neighbors = [Int[] for _ in 1:num_nodes]
    weights = [Float64[] for _ in 1:num_nodes]
    for (i, j, weight) in zip(findnz(adjacency)...)
        iszero(adjacency[j, i]) && throw(ArgumentError("each edge must have a reverse edge"))
        push!(neighbors[i], j - 1)
        push!(weights[i], weight)
    end
    return neighbors, weights
end

function _contextual_stable_repartition(groups, new_count)
    degree = sum(length, groups)
    base_size, remainder = divrem(degree, new_count)
    target_sizes = [base_size + (i <= remainder) for i in 1:new_count]
    pool = Int[]

    if new_count >= length(groups)
        new_groups = copy.(groups)
        append!(new_groups, [Int[] for _ in 1:(new_count - length(groups))])
    else
        order = sortperm(length.(groups); rev=true)
        new_groups = copy.(groups[sort(order[1:new_count])])
        for i in order[(new_count + 1):end]
            append!(pool, groups[i])
        end
    end

    for (group, target) in zip(new_groups, target_sizes)
        while length(group) > target
            push!(pool, pop!(group))
        end
    end
    for (group, target) in zip(new_groups, target_sizes)
        while length(group) < target
            push!(group, pop!(pool))
        end
    end
    return new_groups
end

function _contextual_payoff(person, edge_strategies, neighbors, weights, payoff_matrix)
    total = 0.0
    for (neighbor, weight) in zip(neighbors[person], weights[person])
        own = edge_strategies[person][neighbor]
        other = edge_strategies[neighbor + 1][person - 1]
        total += weight * payoff_matrix[own, other]
    end
    return total
end

function _contextual_update!(groups, edge_strategies, neighbors, weights, payoff_matrix,
                             delta, beta, mutation_rate, mutation_rate_group)
    person = rand(1:length(groups))
    isempty(groups[person]) && return 0
    group_index = rand(1:length(groups[person]))
    update_strategy = rand() < beta

    payoffs = [_contextual_payoff(neighbor + 1, edge_strategies, neighbors, weights, payoff_matrix)
               for neighbor in neighbors[person]]
    scaled = delta .* payoffs
    fitness = exp.(scaled .- maximum(scaled))
    model = neighbors[person][rand(Categorical(fitness ./ sum(fitness)))] + 1

    if update_strategy
        strategy = rand() <= mutation_rate ? rand(1:2) : edge_strategies[model][person - 1]
        for neighbor in groups[person][group_index]
            edge_strategies[person][neighbor] = strategy
        end
        return 0
    end

    degree = length(neighbors[person])
    model_mean = length(neighbors[model]) / length(groups[model])
    if rand() < mutation_rate_group
        model_mean = clamp(model_mean + rand([-1, 1]), 1.0, Float64(degree))
    end
    old_count = length(groups[person])
    new_count = clamp(round(Int, degree / model_mean), 1, degree)
    groups[person] = _contextual_stable_repartition(groups[person], new_count)
    return new_count - old_count
end

function evolution_of_contextual_adaptation(edge_list, group_data, payoff_matrix, delta, mutation_rate,
                                            iteration_number::Int, beta;
                                            mutation_rate_group=0.0, sample_points::Int=100_000)
    iteration_number > 0 || throw(ArgumentError("iteration_number must be positive"))
    sample_points >= 0 || throw(ArgumentError("sample_points must be nonnegative"))
    num_nodes = length(group_data)
    neighbors, weights = _contextual_neighbors(edge_list, num_nodes)
    edge_count = sum(length, neighbors)
    edge_count > 0 || throw(ArgumentError("the network must have at least one edge"))

    groups = [[collect(Int, group) for group in node_groups if !isempty(group)]
              for node_groups in group_data]
    edge_strategies = [Dict{Int,Int}() for _ in 1:num_nodes]
    for person in 1:num_nodes
        sort!(reduce(vcat, groups[person]; init=Int[])) == neighbors[person] ||
            throw(ArgumentError("groups must partition the neighbors of node $(person - 1)"))
        for group in groups[person]
            strategy = rand(1:2)
            for neighbor in group
                edge_strategies[person][neighbor] = strategy
            end
        end
    end

    cooperation_sum = 0.0
    active_groups = sum(length, groups)
    active_group_counts = Vector{Int}(undef, sample_points)
    sample_index = 1
    for step in 1:iteration_number
        active_groups += _contextual_update!(groups, edge_strategies, neighbors, weights,
                                             payoff_matrix, delta, beta,
                                             mutation_rate, mutation_rate_group)
        while sample_index <= sample_points && step >= cld(sample_index * iteration_number, sample_points)
            active_group_counts[sample_index] = active_groups
            sample_index += 1
        end
        cooperating_edges = sum(strategies -> count(==(1), values(strategies)), edge_strategies)
        cooperation_sum += cooperating_edges / edge_count
    end

    return (cooperation_rate=cooperation_sum / iteration_number, group_list=length.(groups),
            group_data=groups, active_group_counts=active_group_counts)
end

# Demo:

# if abspath(PROGRAM_FILE) == @__FILE__
#     Random.seed!(42)
#     links = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0), (0, 2), (0, 3), (0, 4)]
#     edge_list = [(i, j, 1) for (u, v) in links for (i, j) in ((u, v), (v, u))]
#     group_data = [[[j for (i, j, _) in edge_list if i == node]] for node in 0:5]
#     payoff_matrix = [2.0 -1.0; 3.0 0.0]
#     result = evolution_of_contextual_adaptation(edge_list, group_data, payoff_matrix,
#                                                 0.005, 0.01, 10_000, 0.99; sample_points=10)
#     active_counts = [sum(length, group_data); result.active_group_counts]
#     println("Active groups per individual: ", active_counts ./ length(group_data))
#     println("Mean cooperation rate: ", result.cooperation_rate)
# end
