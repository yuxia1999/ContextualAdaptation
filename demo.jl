include("frequencyPrediction.jl")
include("networkModification.jl")

alpha = 0
numOfStrategies = 3
mutation_rate = 0.01

num_nodes = 50
degree = 4
edge_list = generate_and_export_power_graph(num_nodes, degree, 1)

M = 100
gamma = 1.0
group_list, group_data = split_edges(edge_list, num_nodes, M, :weighted_absolute_deterministic, gamma)

lambda1, lambda2, lambda3 = multiple_calculate_structure_coefficient(
    edge_list, num_nodes, group_list, group_data, numOfStrategies, mutation_rate, alpha,
)
println("lambda1:$(lambda1)\tlambda2:$(lambda2)\tlambda3:$(lambda3)")

K1, K2 = multiple_donationGame_K1K2(edge_list, num_nodes, group_list, group_data, mutation_rate, alpha)
println("K1:$(K1)\tK2:$(K2)")

println("bc_critical: $(K1/K2)")
println("bc_critical: $((lambda1+lambda2+lambda3)/(lambda1-lambda2))")
