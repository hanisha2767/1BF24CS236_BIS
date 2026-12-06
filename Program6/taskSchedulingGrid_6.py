
import random

# Execution time of each task on each machine
# Rows = Tasks, Columns = Machines
ETC = [
    [4, 6, 5],  # T1
    [7, 3, 4],  # T2
    [5, 4, 6],  # T3
    [6, 8, 3],  # T4
    [3, 5, 4],  # T5
    [8, 4, 5]   # T6
]

NUM_TASKS = len(ETC)
NUM_MACHINES = len(ETC[0])

GRID_SIZE = 4
GENERATIONS = 100
MUTATION_RATE = 0.1

# Calculate machine workloads and makespan
def fitness(chromosome):
    workload = [0] * NUM_MACHINES

    for task in range(NUM_TASKS):
        machine = chromosome[task]
        workload[machine] += ETC[task][machine]

    return max(workload)


# Generate a random chromosome
def create_chromosome():
    return [random.randint(0, NUM_MACHINES - 1)
            for _ in range(NUM_TASKS)]


# Get Von Neumann (L5) neighborhood
def get_neighbors(population, r, c):
    positions = [
        (r, c),
        ((r - 1) % GRID_SIZE, c),
        ((r + 1) % GRID_SIZE, c),
        (r, (c - 1) % GRID_SIZE),
        (r, (c + 1) % GRID_SIZE)
    ]

    return [population[i][j] for i, j in positions]


# One-point crossover
def crossover(parent1, parent2):
    point = random.randint(1, NUM_TASKS - 1)

    child = parent1[:point] + parent2[point:]
    return child


# Mutation
def mutation(chromosome):
    if random.random() < MUTATION_RATE:
        pos = random.randint(0, NUM_TASKS - 1)
        chromosome[pos] = random.randint(0, NUM_MACHINES - 1)

    return chromosome


# Simple local search: improve by moving one task
def local_search(chromosome):
    best = chromosome[:]
    best_cost = fitness(best)

    for task in range(NUM_TASKS):
        for machine in range(NUM_MACHINES):
            new_solution = best[:]
            new_solution[task] = machine

            cost = fitness(new_solution)

            if cost < best_cost:
                best = new_solution
                best_cost = cost

    return best


# Initialize 4 x 4 population
population = [
    [create_chromosome() for _ in range(GRID_SIZE)]
    for _ in range(GRID_SIZE)
]

# Find initial best solution
best_solution = None
best_cost = float('inf')

# Main PA-CGA algorithm
for generation in range(GENERATIONS):

    # Random order gives asynchronous updating
    positions = [
        (r, c)
        for r in range(GRID_SIZE)
        for c in range(GRID_SIZE)
    ]
    random.shuffle(positions)

    for r, c in positions:

        # Get current cell's neighborhood
        neighbors = get_neighbors(population, r, c)

        # Select two best neighbors as parents
        neighbors.sort(key=fitness)
        parent1 = neighbors[0]
        parent2 = neighbors[1]

        # Create offspring
        child = crossover(parent1, parent2)
        child = mutation(child)
        child = local_search(child)

        # Replace current cell if offspring is better
        if fitness(child) < fitness(population[r][c]):
            population[r][c] = child

        # Update global best
        current = population[r][c]
        if fitness(current) < best_cost:
            best_cost = fitness(current)
            best_solution = current[:]

# Calculate final machine workloads
workload = [0] * NUM_MACHINES

for task in range(NUM_TASKS):
    machine = best_solution[task]
    workload[machine] += ETC[task][machine]

# Display result
print("Best Task Assignment:")
for task in range(NUM_TASKS):
    print("Task", task + 1, "-> Machine", best_solution[task] + 1)

print("\nMachine Workloads:")
for machine in range(NUM_MACHINES):
    print("Machine", machine + 1, ":", workload[machine])

print("\nMinimum Makespan:", best_cost)
