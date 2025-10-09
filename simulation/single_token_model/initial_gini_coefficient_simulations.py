import networkx as nx
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colormaps as cm
import random
import matplotlib.colors as colors
import time
from tqdm import tqdm

"""
------------------THEORY/FUNCTION DESCRIPTIONS----------------------

-------------------- Scale-Free Network

Function: networkx.barabasi_albert_graph(n, m)
N: number of nodes in the graph
M: number of edges each new node forms with existing nodes (must be ≤ n)
Mechanism: Uses preferential attachment, meaning new nodes are more likely to connect to already well-connected nodes (rich-get-richer phenomenon)

--------------------- Small-World Networks

Function: networkx.newman_watts_strogatz_graph(n, k, p)
N: number of nodes
K: each node is initially connected to k nearest neighbors in a ring.
P: probability of adding shortcuts (random edges) between nodes.
Mechanism: Starts with a ring lattice where each node is connected to k neighbors. Then, with probability p, additional shortcuts (random edges) are added.

---------------------- Random Graphs

Function: networkx.erdos_renyi_graph(n, p)
N: number of nodes
P: probability of an edge existing between any two nodes
Small p (0.01): sparse, disconnected components
Large p (0.5): dense, well-connected graph
Mechanism: Each possible edge between n nodes is added with independent probability p

----------------------- Community Structure/Affinity Networks

Function: networkx.stochastic_block_model(sizes, p_matrix)
Sizes: list of integers representing the number of nodes in each community
P_matrix: a 2D matrix where p_matrix[i][j] is the probability of edges between community i and j.
Mechanism: Divides nodes into predefined blocks (communities) and assigns intra- and inter-community edge probabilities based on a matrix.
-----------------------------------------------------------------------
"""

def calcAnalyticalStateSol(column_stochastic_matrix):
    eigenvalues, eigenvectors = np.linalg.eig(column_stochastic_matrix)
    idx = np.argmin(np.abs(eigenvalues-1))
    steady_state_analytical = np.real(eigenvectors[:, idx])

    # print(f"Eigenvalue of matrix: {eigenvalues[idx]}")
    # print(f"Eigenvector of eigenvalue 1 of matrix: {steady_state_analytical}")

    steady_state_analytical /= np.sum(steady_state_analytical)
    return steady_state_analytical

def hasSteadyState(matrix):
    """
    Takes a matrix, stochastic or not, and uses eigenvectors to 
    predict if there will be a steady state solution.
    """
    # normalize the rows
    # print(matrix.sum(axis=1, keepdims=True))
    if np.allclose(matrix.sum(axis=1, keepdims=True), 1):
        try:
            row_sums = matrix.sum(axis=1, keepdims=True)
            row_stochastic_matrix = matrix / row_sums
            column_stochastic_matrix = np.transpose(row_stochastic_matrix)
            # Calculate the eigenvectors to see if it has a steady state
            return matrix, calcAnalyticalStateSol(column_stochastic_matrix)
        except Exception:
            return Exception
        
    # normalize the columns
    elif np.allclose(matrix.sum(axis=0, keepdims=True), 1):
        try:

            # Calculate the eigenvectors to see if it has a steady state
            return np.transpose(matrix), calcAnalyticalStateSol(matrix)

        except Exception:
            return Exception

    # normalize the rows if in doubt?
    else:
        row_sums = matrix.sum(axis=1, keepdims=True)
        row_stochastic_matrix = matrix / row_sums
        try:

            # Calculate the eigenvectors to see if it has a steady state
            column_stochastic_matrix = np.transpose(row_stochastic_matrix)
            return row_stochastic_matrix, calcAnalyticalStateSol(column_stochastic_matrix)

        except Exception:
            return Exception

def calcIterativeStateSol(matrix, initial_token_dist, graph):
    """
    Input: row-stochastic matrix, initial_distribution_vector
    """
    num_nodes = matrix.shape[0]
    G = graph
    
    token_dist = initial_token_dist.copy()

    max_iters = 100

    node_order = [i for i in range(num_nodes)]
    prob_dict = {node_order[i]: initial_token_dist[i] for i in range(len(node_order))}

    plt.ion()
    fig, ax = plt.subplots(figsize=(10,8))
    try:

        for i in range(max_iters):

            prob_dict = {node_order[i]: token_dist[i] for i in range(len(node_order))}
            
            nx.set_node_attributes(G, prob_dict, name="token_prob")
            ax.cla()

            pos = nx.spring_layout(G, seed=42, k=1.5)
            # pos = nx.circulant_graph(G)

            probs = [G.nodes[n]["token_prob"] for n in G.nodes]

            nodes = nx.draw_networkx_nodes(G, pos,
                                        node_color=probs,
                                        cmap=cm['viridis'],
                                        vmin=VMIN,
                                        vmax=VMAX,
                                        node_size=1000
            )

            nx.draw_networkx_edges(G, pos, arrows=True, arrowsize=30, edge_color='gray')

            # edge_labels = {(u, v): f"{d['weight']:.2f}" for u, v, d in G.edges(data=True)}
            # nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels)

            labels = {n: f"{n}\n{G.nodes[n]['token_prob']:.2f}" for n in G.nodes}

            nx.draw_networkx_labels(G, pos, labels=labels, font_size=10)

            plt.title(f"Round {i+1}")
            plt.pause(1)

            # distribution vector is on the left side so weight matrix must be row-stochastic
            # numpy gives you right eigenvectors by default so use transpose of weighted matrix to find left eigenvectors
            new_dist = np.matmul(token_dist, matrix)

            # Round the array values for speed.
            if np.allclose(new_dist, token_dist, atol=1e-2):
                print(f"Converged in {i+1} iterations")
                break

            token_dist = new_dist

        plt.ioff()  # turn off interactive mode when done
        plt.show()

        # print(f"Steady State Solution Found in Iteration {i+1}")
        # prob_dict = {node_order[i]: token_dist[i] for i in range(len(node_order))}
        # for node, p in prob_dict.items():
        #     print(f" node {node}:  p = {p:.3f}")

        return token_dist

    except KeyboardInterrupt:
        print("\nCtrl+C detected. Exiting loop gracefully.")

def run_sim(matrix):
    try:
        row_stochastic_matrix, steady_state_analytical = hasSteadyState(matrix)
    except Exception as e:
        print(f"This matrix does not have a steady state solution.")
        return
    
    print("\n")
    print("Analytical steady state:")
    for i,p in enumerate(steady_state_analytical):
        print(f"node {chr(65 + i)}:  p = {p:.3f}")

    print("\n")
    print("This matrix has a steady state solution!")

    G = nx.from_numpy_array(row_stochastic_matrix, create_using=nx.DiGraph)
    num_nodes = matrix.shape[0]
    initial_distribution_vector = np.zeros(num_nodes)
    initial_distribution_vector[random.randint(0, num_nodes-1)] = 1
    token_dist = calcIterativeStateSol(row_stochastic_matrix, initial_distribution_vector, G)
    return token_dist

def run_analytics(matrix):
    try:
        row_stochastic_matrix, steady_state_analytical = hasSteadyState(matrix)
        return row_stochastic_matrix, steady_state_analytical
    except Exception as e:
        # print(f"This matrix does not have a steady state solution.")
        return None
    
    # print("\n")
    # print("Analytical steady state:")
    # for i,p in enumerate(steady_state_analytical):
    #     print(f"node {chr(65 + i)}:  p = {p:.3f}")

def gini_coefficient(values):
    array = np.array(values)
    # Avoid negative or NaN values
    array = array[array >= 0]
    if len(array) == 0:
        return 0.0
    mean = np.mean(array)
    if mean == 0:
        return 0.0
    diff_sum = np.sum(np.abs(array[:, None] - array[None, :]))
    return diff_sum / (2 * len(array)**2 * mean)

def various_rounds(num_rounds):
    list_of_gini_coefficients = []
    for _ in range(NUM_ROUNDS):
        G = nx.barabasi_albert_graph(10, 4)
        matrix = nx.to_numpy_array(G)
        token_dist = run_analytics(matrix)
        list_of_gini_coefficients.append(gini_coefficient(token_dist))
        # print(f"Gini Index Coefficient for Run[{_}]: {gini_coefficient(token_dist)}")

    avg_gini = np.sum(np.array(list_of_gini_coefficients)) / len(list_of_gini_coefficients)
    print(f"Average Gini Index For Scale-Free Network: {avg_gini}")

    list_of_gini_coefficients = []
    for _ in range(NUM_ROUNDS):
        G = nx.newman_watts_strogatz_graph(n=10, k=2, p=0.35)
        matrix = nx.to_numpy_array(G)
        token_dist = run_analytics(matrix)
        list_of_gini_coefficients.append(gini_coefficient(token_dist))
        # print(f"Gini Index Coefficient for Run[{_}]: {gini_coefficient(token_dist)}")

    avg_gini = np.sum(np.array(list_of_gini_coefficients)) / len(list_of_gini_coefficients)
    print(f"Average Gini Index For Small-World Network: {avg_gini}")

    list_of_gini_coefficients = []
    for _ in range(NUM_ROUNDS):
        G = nx.erdos_renyi_graph(n=10, p=0.30)
        matrix = nx.to_numpy_array(G)
        token_dist = run_analytics(matrix)
        try:
            gini_coeff = gini_coefficient(token_dist)
            list_of_gini_coefficients.append(gini_coefficient(token_dist))
            # print(f"Gini Index Coefficient for Run[{_}]: {gini_coefficient(token_dist)}")
        except Exception:
            pass

    avg_gini = np.sum(np.array(list_of_gini_coefficients)) / len(list_of_gini_coefficients)
    print(f"Average Gini Index For Random Network: {avg_gini}")

def draw_fig(G, pos, token_dist, num_nodes, ax, vmin, vmax, cmap):
    token_dist = token_dist.copy()

    node_order = [i for i in range(num_nodes)]
    prob_dict = {node_order[i]: token_dist[i] for i in range(len(node_order))}

    prob_dict = {node_order[i]: token_dist[i] for i in range(len(node_order))}
    
    nx.set_node_attributes(G, prob_dict, name="token_prob")
    ax.cla()

    probs = [G.nodes[n]["token_prob"] for n in G.nodes]

    nx.draw_networkx_nodes(G, pos,
                        node_color=probs,
                        cmap=cmap,
                        vmin=vmin,vmax=vmax,
                        node_size=1000, ax=ax,
    )

    nx.draw_networkx_edges(G, pos, arrows=True, arrowsize=30, edge_color='gray', ax=ax)

    labels = {n: f"{n}\n{G.nodes[n]['token_prob']:.2f}" for n in G.nodes}

    nx.draw_networkx_labels(G, pos, labels=labels, font_size=10, ax=ax)

def single_round():
    total_token_dists = []

    fig, axs = plt.subplots(1, 3, figsize=(24,5))

    G_scale = nx.barabasi_albert_graph(NUM_NODES, NUM_EDGE_TO_OTHER_EDGES)
    matrix = nx.to_numpy_array(G_scale)
    row_stochastic_matrix, scale_token_dist = run_analytics(matrix)
    for token in scale_token_dist:
        total_token_dists.append(token)
    print(f"Average Gini Index For Scale-Free Network: {gini_coefficient(scale_token_dist)}")

    pos = nx.spring_layout(G_scale, seed=42)

    G_small = nx.newman_watts_strogatz_graph(n=NUM_NODES, k=JOIN_TO_K_NEAREST_NEIGHBORS, p=PROB_ADD_EDGE_TO_NEW_EDGE)
    matrix = nx.to_numpy_array(G_small)
    row_stochastic_matrix, small_token_dist = run_analytics(matrix)
    for token in small_token_dist:
        total_token_dists.append(token)
    print(f"Average Gini Index For Small-World Network: {gini_coefficient(small_token_dist)}")

    running = True
    while running:
        try:
            G_random = nx.erdos_renyi_graph(n=NUM_NODES, p=RANDOM_P)
            matrix = nx.to_numpy_array(G_random)
            row_stochastic_matrix, rand_token_dist = run_analytics(matrix)
            for token in rand_token_dist:
                total_token_dists.append(token)
            print(f"Average Gini Index For Random Network: {gini_coefficient(rand_token_dist)}")
            running=False
        except Exception:
            pass
    
    vmin = min(total_token_dists)
    vmax = max(total_token_dists)

    norm = colors.Normalize(vmin=vmin, vmax=vmax, clip=True)
    cmap = cm["viridis"]

    draw_fig(G_scale, pos, scale_token_dist, NUM_NODES, axs[0], vmin, vmax, cmap)
    draw_fig(G_small, pos, small_token_dist, NUM_NODES, axs[1], vmin, vmax, cmap)
    draw_fig(G_random, pos, rand_token_dist, NUM_NODES, axs[2], vmin, vmax, cmap)

    plt.show()

    # Token and Degree Correlation?
    # tokens = nx.get_node_attributes(G_scale, 'token_prob')
    # degrees = dict(G_scale.degree())

    # plt.scatter([degrees[n] for n in G_scale.nodes()],
    #             [tokens[n] for n in G_scale.nodes()])
    # plt.xlabel("Degree")
    # plt.ylabel("Tokens")
    # plt.title("Degree vs. Tokens")
    # plt.show()

def plotGiniPerRoundStaticParams(num_rounds):

    rounds = [i for i in range(num_rounds)]

    all_bara_ginis = []
    all_new_ginis = []
    all_erd_ginis = []

    for i in range(25):
        bara_ginis = []
        G = nx.barabasi_albert_graph(10, 3, seed=SEED)
        matrix = nx.to_numpy_array(G)
        dist = np.zeros(10)
        dist[0] = 1

        for round in rounds:
            dist = np.matmul(dist, matrix)
            bara_ginis.append(gini_coefficient(dist))
        
        all_bara_ginis.append(bara_ginis)

    plt.plot(rounds, np.mean(all_bara_ginis, axis=0), color="blue", label="Scale-free Network")

    for j in range(25):
        new_ginis = []
        G = nx.newman_watts_strogatz_graph(10, 3, 0.3, seed=SEED)
        matrix = nx.to_numpy_array(G)
        dist = np.zeros(10)
        dist[0] = 1

        for round in rounds:
            dist = np.matmul(dist, matrix)
            new_ginis.append(gini_coefficient(dist))
        
        all_new_ginis.append(new_ginis)
        
    plt.plot(rounds, np.mean(all_new_ginis, axis=0), color="green", label="Small-world Network")

    for k in range(25):
        erd_ginis = []
        G = nx.erdos_renyi_graph(10, 0.3, seed=SEED)
        matrix = nx.to_numpy_array(G)
        dist = np.zeros(10)
        dist[0] = 1

        for round in rounds:
            dist = np.matmul(dist, matrix)
            erd_ginis.append(gini_coefficient(dist))
        
        all_erd_ginis.append(erd_ginis)

    plt.plot(rounds, np.mean(all_erd_ginis, axis=0), color="red", label="Random Network")

    plt.title("Gini Coefficient Per Round With Static Parameters")
    plt.xlabel("Round")
    plt.ylabel("Gini Coefficient (High Equality to Low Equality)")
    plt.legend()
    plt.show()

def plotGiniPerRoundVariableParams(num_rounds, which_node):
    rounds = [i for i in range(num_rounds)]

    all_bara_ginis = []
    all_new_ginis = []
    all_erd_ginis = []

    print("Starting Scale-free Network...")

    total_bara_sims = sum(n-1 for n in range(SF_LOW_NUM_NODES, SF_HIGH_NUM_NODES))

    with tqdm(total=total_bara_sims, desc="Simulations", unit="sim") as pbar:
        for num_nodes in range(SF_LOW_NUM_NODES, SF_HIGH_NUM_NODES):
            for num_edges_to_create in range(1, num_nodes):
                G = nx.barabasi_albert_graph(num_nodes, num_edges_to_create, seed=SEED)
                matrix = nx.to_numpy_array(G)
                bara_ginis = []
                dist = np.zeros(num_nodes)

                if (which_node==("random")):
                    # randomly assigned node
                    dist[random.randint(0,num_nodes-1)] = 1

                elif (which_node==("most_connected")):
                    # most central node
                    most_connected = max(G.degree, key=lambda x: x[1])
                    dist[most_connected[0]] = 1
                
                else:
                    # randomly assigned node
                    dist[random.randint(0,num_nodes-1)] = 1

                for round in rounds:
                    dist = np.matmul(dist, matrix)
                    bara_ginis.append(gini_coefficient(dist))
                
                all_bara_ginis.append(bara_ginis)

                pbar.update(1)

    q25 = np.percentile(all_bara_ginis, 25, axis=0)
    q75 = np.percentile(all_bara_ginis, 75, axis=0)
    plt.fill_between(rounds, q25, q75, color="blue", alpha=0.3, label="Scale-free IQR (25–75%)")
    plt.plot(rounds, np.mean(all_bara_ginis, axis=0), color="blue", label="Scale-free Network")
    print("Finished Scale-free Network")

    print("Starting Small-world Network...")

    total_small_sims = 0
    for i in range(SW_LOW_NUM_NODES, SW_HIGH_NUM_NODES):
        for j in range(SW_NUM_EDGES_LOW, i, SW_NUM_EDGES_STEP):
            for k in range(SW_LOW_PROB, SW_HIGH_PROB):
                total_small_sims += 1

    with tqdm(total=total_small_sims, desc="Simulations", unit="sim") as pbar:
        for num_nodes in range(SW_LOW_NUM_NODES, SW_HIGH_NUM_NODES):
            for num_edges_to_create in range(SW_NUM_EDGES_LOW, num_nodes, SW_NUM_EDGES_STEP):
                for prob in range(SW_LOW_PROB, SW_HIGH_PROB):
                    G = nx.newman_watts_strogatz_graph(num_nodes, num_edges_to_create, prob/10, seed=SEED)
                    matrix = nx.to_numpy_array(G)
                    new_ginis = []
                    dist = np.zeros(num_nodes)

                    if (which_node==("random")):
                    # randomly assigned node
                        dist[random.randint(0,num_nodes-1)] = 1

                    elif (which_node==("most_connected")):
                        # most central node
                        most_connected = max(G.degree, key=lambda x: x[1])
                        dist[most_connected[0]] = 1
                    
                    else:
                        # randomly assigned node
                        dist[random.randint(0,num_nodes-1)] = 1

                    for round in rounds:
                        dist = np.matmul(dist, matrix)
                        new_ginis.append(gini_coefficient(dist))
                    
                    all_new_ginis.append(new_ginis)

                    pbar.update(1)

    q25 = np.percentile(all_new_ginis, 25, axis=0)
    q75 = np.percentile(all_new_ginis, 75, axis=0)
    plt.fill_between(rounds, q25, q75, color="green", alpha=0.3, label="Small-World IQR (25–75%)")
    plt.plot(rounds, np.mean(all_new_ginis, axis=0), color="green", label="Small-world Network")
    print("Finished Small-world Network")

    print("Starting Random Network...")

    total_rand_sims = 0
    for i in range(R_NUM_NODES_LOW, R_NUM_NODES_HIGH):
        for j in range(R_PROB_LOW, R_PROB_HIGH):
            total_rand_sims += 1

    with tqdm(total=total_rand_sims, desc="Simulations", unit="sim") as pbar:
        for num_nodes in range(R_NUM_NODES_LOW, R_NUM_NODES_HIGH):
            for prob in range(R_PROB_LOW, R_PROB_HIGH):
                G = nx.erdos_renyi_graph(num_nodes, prob/100, seed=SEED)
                matrix = nx.to_numpy_array(G)
                erd_ginis = []
                dist = np.zeros(num_nodes)

                if (which_node==("random")):
                    # randomly assigned node
                    dist[random.randint(0,num_nodes-1)] = 1

                elif (which_node==("most_connected")):
                    # most central node
                    most_connected = max(G.degree, key=lambda x: x[1])
                    dist[most_connected[0]] = 1
                    
                else:
                    # randomly assigned node
                    dist[random.randint(0,num_nodes-1)] = 1

                for round in rounds:
                    dist = np.matmul(dist, matrix)
                    erd_ginis.append(gini_coefficient(dist))
                
                all_erd_ginis.append(erd_ginis)

                pbar.update(1)

    q25 = np.percentile(all_erd_ginis, 25, axis=0)
    q75 = np.percentile(all_erd_ginis, 75, axis=0)
    plt.fill_between(rounds, q25, q75, color="red", alpha=0.3, label="Random IQR (25–75%)")
    plt.plot(rounds, np.mean(all_erd_ginis, axis=0), color="red", label="Random Network")

    print("Finished Random Network")

    # plt.title("Gini Coefficient Per Round With Variable Parameters")
    plt.xlabel("Round")
    plt.ylabel("Gini Coefficient (High Equality to Low Equality)")
    plt.legend()
    plt.show()

def test_scale_free_network(ax, string):
    # 1 <= m < n, or the initial graph number of nodes m0 does not satisfy m <= m0 <= n

    degree_per_node = []
    gini_coefficients = []

    most_equal_coefficient = 1
    most_equal_network_graph = None
    equality_num_nodes = 0

    most_inequal_coefficient = 0
    most_inequal_graph = None
    inequality_num_nodes = 0

    for num_nodes in range(LOW_NUM_NODES, HIGH_NUM_NODES):
        for num_edges_to_create in range(1, num_nodes):
                G = nx.barabasi_albert_graph(num_nodes, num_edges_to_create, seed=SEED)
                matrix = nx.to_numpy_array(G)
                row_stochastic_matrix, token_dist = run_analytics(matrix)
                if not nx.is_aperiodic(nx.DiGraph(G)):
                    pass
                else:

                    gini_coeff = gini_coefficient(token_dist)
                    gini_coefficients.append(gini_coeff)
                    avg_degree = 2 * G.number_of_edges() / G.number_of_nodes()
                    degree_per_node.append(avg_degree)

                    if gini_coeff < most_equal_coefficient:
                        most_equal_coefficient = gini_coeff
                        most_equal_network_graph = G
                        equality_num_nodes = num_nodes
                        most_equal_matrix = row_stochastic_matrix
                    if gini_coeff > most_inequal_coefficient:
                        most_inequal_coefficient = gini_coeff
                        most_inequal_graph = G
                        inequality_num_nodes = num_nodes
                        most_inequal_matrix = row_stochastic_matrix
    
    if (string=="iterate"):
        print("Most Equal Network")
        print(f"Coefficient:{most_equal_coefficient}")
        equal_initial_tokens = np.zeros(equality_num_nodes)
        equal_initial_tokens[0] = 1
        calcIterativeStateSol(most_equal_matrix, equal_initial_tokens, most_equal_network_graph)

        print("\n")

        print("Most Inequal Network")
        print(f"Coefficient: {most_inequal_coefficient}")
        inequal_initial_tokens = np.zeros(inequality_num_nodes)
        inequal_initial_tokens[0] = 1
        calcIterativeStateSol(most_inequal_matrix, inequal_initial_tokens, most_inequal_graph)

    if (string=="degreePerNode"):
        """ Degree Per Node vs. Gini Coefficients """
        ax.scatter(gini_coefficients, degree_per_node, color='yellow')
        ax.set_title("Scale-free Network")
        ax.set_xlabel("Gini Coefficients (High Equality -> Low Equality)")
        ax.set_ylabel("Degree Per Node")

def test_small_world_network(ax, string):

    gini_coefficients = []
    degree_per_node = []

    most_equal_coefficient = 1
    most_equal_network_graph = None
    equality_num_nodes = 0

    most_inequal_coefficient = 0
    most_inequal_graph = None
    inequality_num_nodes = 0

    for num_nodes in range(SW_LOW_NUM_NODES, SW_HIGH_NUM_NODES):
        for num_edges_to_create in range(SW_NUM_EDGES_LOW, num_nodes, SW_NUM_EDGES_STEP):
            for prob in range(SW_LOW_PROB, SW_HIGH_PROB):
                G = nx.newman_watts_strogatz_graph(num_nodes, num_edges_to_create, prob/10, seed=SEED)
                matrix = nx.to_numpy_array(G)
                row_stochastic_matrix, token_dist = run_analytics(matrix)
                if not nx.is_aperiodic(nx.DiGraph(G)):
                    pass
                else:

                    gini_coeff = gini_coefficient(token_dist)
                    gini_coefficients.append(gini_coeff)
                    avg_degree = 2 * G.number_of_edges() / G.number_of_nodes()
                    degree_per_node.append(avg_degree)

                    if gini_coeff < most_equal_coefficient:
                        most_equal_coefficient = gini_coeff
                        most_equal_network_graph = G
                        equality_num_nodes = num_nodes
                        most_equal_matrix = row_stochastic_matrix
                    if gini_coeff > most_inequal_coefficient:
                        most_inequal_coefficient = gini_coeff
                        most_inequal_graph = G
                        inequality_num_nodes = num_nodes
                        most_inequal_matrix = row_stochastic_matrix

    if (string=="iterate"):
        print("Most Equal Network")
        print(f"Coefficient:{most_equal_coefficient}")
        equal_initial_tokens = np.zeros(equality_num_nodes)
        equal_initial_tokens[0] = 1
        calcIterativeStateSol(most_equal_matrix, equal_initial_tokens, most_equal_network_graph)

        print("\n")

        print("Most Inequal Network")
        print(f"Coefficient: {most_inequal_coefficient}")
        inequal_initial_tokens = np.zeros(inequality_num_nodes)
        inequal_initial_tokens[0] = 1
        calcIterativeStateSol(most_inequal_matrix, inequal_initial_tokens, most_inequal_graph)

    if (string=="degreePerNode"):
        """ Degree Per Node vs. Gini Coefficients """
        ax.scatter(gini_coefficients, degree_per_node, color='lightblue')
        ax.set_title("Small-world Network")
        ax.set_xlabel("Gini Coefficients (High Equality -> Low Equality)")
        ax.set_ylabel("Degree Per Node")

def test_random_network(ax, string):
    
    gini_coefficients = []
    degree_per_node = []

    most_equal_coefficient = 1
    most_equal_network_graph = None
    equality_num_nodes = 0

    most_inequal_coefficient = 0
    most_inequal_graph = None
    inequality_num_nodes = 0

    for num_nodes in range(R_NUM_NODES_LOW, R_NUM_NODES_HIGH):
        for prob in range(R_PROB_LOW, R_PROB_HIGH):
            G = nx.erdos_renyi_graph(num_nodes, prob/100, seed=SEED)
            matrix = nx.to_numpy_array(G)
            if (run_analytics(matrix) is None):
                pass
            else:
                row_stochastic_matrix, token_dist = run_analytics(matrix)
                if not nx.is_aperiodic(nx.DiGraph(G)):
                    pass
                else:

                    gini_coeff = gini_coefficient(token_dist)
                    gini_coefficients.append(gini_coeff)
                    avg_degree = 2 * G.number_of_edges() / G.number_of_nodes()
                    degree_per_node.append(avg_degree)

                    if gini_coeff < most_equal_coefficient:
                        most_equal_coefficient = gini_coeff
                        most_equal_network_graph = G
                        equality_num_nodes = num_nodes
                        most_equal_matrix = row_stochastic_matrix
                    if gini_coeff > most_inequal_coefficient:
                        most_inequal_coefficient = gini_coeff
                        most_inequal_graph = G
                        inequality_num_nodes = num_nodes
                        most_inequal_matrix = row_stochastic_matrix

    if (string=="iterate"):
        print("Most Equal Network")
        print(f"Coefficient:{most_equal_coefficient}")
        equal_initial_tokens = np.zeros(equality_num_nodes)
        equal_initial_tokens[0] = 1
        calcIterativeStateSol(most_equal_matrix, equal_initial_tokens, most_equal_network_graph)

        print("\n")

        print("Most Inequal Network")
        print(f"Coefficient: {most_inequal_coefficient}")
        inequal_initial_tokens = np.zeros(inequality_num_nodes)
        inequal_initial_tokens[0] = 1
        calcIterativeStateSol(most_inequal_matrix, inequal_initial_tokens, most_inequal_graph)

    if (string=="degreePerNode"):
        """ Degree Per Node vs. Gini Coefficients """
        ax.scatter(gini_coefficients, degree_per_node, color='green')
        ax.set_title("Random Network")
        ax.set_xlabel("Gini Coefficients (High Equality -> Low Equality)")
        ax.set_ylabel("Degree Per Node")

""" GLOBALS FOR CONSISTENCY + NORMALIZATION """
VMIN = 0
VMAX = 1.0
SEED = 5

""" Global Variables for Static Parameter Function """
NUM_ROUNDS = 10
NUM_NODES = 20

# Scale-free
NUM_EDGE_TO_OTHER_EDGES = 3

# Small-world
PROB_ADD_EDGE_TO_NEW_EDGE = 0.2
JOIN_TO_K_NEAREST_NEIGHBORS = 2

# Random
RANDOM_P = 0.2

""" Limits for Exhaustive Search Per Network """
# Scale-free
SF_LOW_NUM_NODES = 5
SF_HIGH_NUM_NODES = 100

# Small-world
SW_LOW_NUM_NODES = 5
SW_HIGH_NUM_NODES = 100

SW_LOW_PROB = 1     # 10%
SW_HIGH_PROB = 10   # 100%

SW_NUM_EDGES_LOW = 2
SW_NUM_EDGES_STEP = 2

# Random
R_NUM_NODES_LOW = 5
R_NUM_NODES_HIGH = 100

R_PROB_LOW = 1
R_PROB_HIGH = 50

""" Plot Gini Coefficient Per Round """
# You have the choice of whether to assign initial token to most highly connected node or a random one.
# which_one = "random"
which_one = "most_connected"

num_rounds = 25
# plotGiniPerRoundStaticParams(num_rounds, which_one)          # Static Parameters
plotGiniPerRoundVariableParams(num_rounds, which_one)          # Limited Exhaustive Search

""" Visually Demonstrate the Most and Least Equal Networks (Limited Exhaustive Search) """
# fig, axs = plt.subplots(1, 3, figsize=(24,5))
# string = "iterate"
# test_scale_free_network(axs[0], string)
# test_small_world_network(axs[1], string)
# test_random_network(axs[2], string)

""" Degree per node vs. Gini Coefficient (Limited Exhaustive Search) """
# fig, axs = plt.subplots(1, 3, figsize=(24,5))
# string = "degreePerNode"
# fig.suptitle("Degree Per Node vs. Gini Coefficient")
# for ax in axs:
#     ax.set_xlim(0, 0.5)
#     ax.set_ylim(0, 60)
# test_scale_free_network(axs[0], string)
# test_small_world_network(axs[1], string)
# test_random_network(axs[2], string)
# plt.show()

""" --------------------------------------------
FUTURE WORK 

Inequality Over Time
There is a few ways to do this:

Per network type, one graph goes from highest degree node out, one from lowest degree node out, and random? (Initial Distribution + Conv. Time)

For all 3 network types, convergence time as well as final gini coefficient?

Convergence Time + Inequality Fluctuation For First 50 Iterations? (even if no steady state solution?) Just one network graph per type vs. several
- Plot Gini coefficient per round until convergence (max 50 iterations)
    - 10 per network type?
- Different colors per network types

Is there a graph that would be beneficial for the values to be superimposed over each other?

-------------------

Remember the  value of a gini coefficient index:
0.0 -> perfect equality
1.0 -> perfect inequality

Small - Large Gini Index
... Small-World -> Random -> Scale-free ...

What conditions result in the best gini index coefficients for each network setup?

--------------------------------------------- """