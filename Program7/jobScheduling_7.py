import random

# Job processing times
jobs = [4, 7, 3, 8, 5, 6, 2, 4]

# Number of machines
num_machines = 3

# GA parameters
population_size = 10
mutation_rate = 0.1
crossover_rate = 0.8
generations = 30


# Create one chromosome
def create_chromosome():
    chromosome = []

    for i in range(len(jobs)):
        chromosome.append(random.randint(0, num_machines - 1))

    return chromosome


# Create initial population
def create_population():
    population = []

    for i in range(population_size):
        population.append(create_chromosome())

    return population


# Calculate workload of each machine
def calculate_workload(chromosome):
    workload = [0] * num_machines

    for i in range(len(jobs)):
        machine = chromosome[i]
        workload[machine] += jobs[i]

    return workload


# Calculate makespan
def calculate_makespan(chromosome):
    workload = calculate_workload(chromosome)

    return max(workload)


# Fitness function
def fitness(chromosome):
    makespan = calculate_makespan(chromosome)

    return 1 / makespan


# Selection using tournament selection
def selection(population):
    candidate1 = random.choice(population)
    candidate2 = random.choice(population)

    if fitness(candidate1) > fitness(candidate2):
        return candidate1
    else:
        return candidate2


# Crossover
def crossover(parent1, parent2):

    if random.random() < crossover_rate:

        point = random.randint(1, len(jobs) - 1)

        child1 = parent1[:point] + parent2[point:]
        child2 = parent2[:point] + parent1[point:]

        return child1, child2

    return parent1[:], parent2[:]


# Mutation
def mutation(chromosome):

    for i in range(len(chromosome)):

        if random.random() < mutation_rate:
            chromosome[i] = random.randint(0, num_machines - 1)

    return chromosome


# Genetic Algorithm
def genetic_algorithm():

    population = create_population()

    best_solution = None
    best_makespan = float('inf')

    for generation in range(generations):

        # Find best solution
        for chromosome in population:

            makespan = calculate_makespan(chromosome)

            if makespan < best_makespan:

                best_makespan = makespan
                best_solution = chromosome[:]

        print("Generation", generation + 1,
              ": Best Makespan =", best_makespan)

        # Create new population
        new_population = []

        while len(new_population) < population_size:

            parent1 = selection(population)
            parent2 = selection(population)

            child1, child2 = crossover(parent1, parent2)

            child1 = mutation(child1)
            child2 = mutation(child2)

            new_population.append(child1)

            if len(new_population) < population_size:
                new_population.append(child2)

        population = new_population

    return best_solution, best_makespan


# Run GA
best_solution, best_makespan = genetic_algorithm()


# Final result
print("\n===================================")
print("        FINAL RESULT")
print("===================================")

print("Best Chromosome:", best_solution)
print("Minimum Makespan:", best_makespan)

workload = calculate_workload(best_solution)

print("\nMachine Schedule:")

for machine in range(num_machines):

    print("Machine", machine + 1, end=": ")

    for i in range(len(jobs)):

        if best_solution[i] == machine:
            print("J" + str(i + 1), end=" ")

    print("-> Total Time =", workload[machine])