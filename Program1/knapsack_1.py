import random

# -----------------------------------------
# 1. DEFINE THE PROBLEM
# -----------------------------------------

weights = [2, 3, 5, 7, 1, 4]
values = [6, 5, 10, 14, 3, 8]

capacity = 15

# Number of items
num_items = len(weights)


# -----------------------------------------
# 2. INITIALIZE PARAMETERS
# -----------------------------------------

population_size = 10
mutation_rate = 0.1
crossover_rate = 0.8
generations = 30


# -----------------------------------------
# 3. CREATE INITIAL POPULATION
# -----------------------------------------

def create_chromosome():
    # Each gene is either 0 or 1
    return [random.randint(0, 1)
            for _ in range(num_items)]


def create_population():
    return [create_chromosome()
            for _ in range(population_size)]


# -----------------------------------------
# 4. EVALUATE FITNESS
# -----------------------------------------

def calculate_weight(chromosome):
    total_weight = 0

    for i in range(num_items):
        if chromosome[i] == 1:
            total_weight += weights[i]

    return total_weight


def calculate_value(chromosome):
    total_value = 0

    for i in range(num_items):
        if chromosome[i] == 1:
            total_value += values[i]

    return total_value


def fitness(chromosome):

    total_weight = calculate_weight(chromosome)
    total_value = calculate_value(chromosome)

    # If solution exceeds capacity,
    # apply a penalty.
    if total_weight > capacity:
        penalty = (total_weight - capacity) * 10
        return total_value - penalty

    return total_value


# -----------------------------------------
# 5. SELECTION
# -----------------------------------------

def selection(population):

    # Tournament selection
    candidate1 = random.choice(population)
    candidate2 = random.choice(population)

    if fitness(candidate1) > fitness(candidate2):
        return candidate1

    return candidate2


# -----------------------------------------
# 6. CROSSOVER
# -----------------------------------------

def crossover(parent1, parent2):

    if random.random() < crossover_rate:

        # Choose a random crossover point
        point = random.randint(1, num_items - 1)

        child1 = parent1[:point] + parent2[point:]
        child2 = parent2[:point] + parent1[point:]

        return child1, child2

    return parent1[:], parent2[:]


# -----------------------------------------
# 7. MUTATION
# -----------------------------------------

def mutation(chromosome):

    for i in range(num_items):

        if random.random() < mutation_rate:

            # Flip the bit
            chromosome[i] = 1 - chromosome[i]

    return chromosome


# -----------------------------------------
# 8. GENETIC ALGORITHM
# -----------------------------------------

def genetic_algorithm():

    population = create_population()

    best_solution = None
    best_value = -float('inf')

    for generation in range(generations):

        # Find best solution in current population
        for chromosome in population:

            total_weight = calculate_weight(chromosome)
            total_value = calculate_value(chromosome)

            # Only consider valid solutions
            if total_weight <= capacity:

                if total_value > best_value:
                    best_value = total_value
                    best_solution = chromosome[:]

        # Create next generation
        new_population = []

        while len(new_population) < population_size:

            # Selection
            parent1 = selection(population)
            parent2 = selection(population)

            # Crossover
            child1, child2 = crossover(parent1, parent2)

            # Mutation
            child1 = mutation(child1)
            child2 = mutation(child2)

            new_population.append(child1)

            if len(new_population) < population_size:
                new_population.append(child2)

        population = new_population

        print(
            f"Generation {generation + 1}: "
            f"Best Value = {best_value}"
        )

    return best_solution, best_value


# -----------------------------------------
# 9. OUTPUT THE BEST SOLUTION
# -----------------------------------------

best_solution, best_value = genetic_algorithm()

best_weight = calculate_weight(best_solution)

print("\n===================================")
print("        FINAL RESULT")
print("===================================")

print("Best Chromosome:", best_solution)

print("Selected Items:")

for i in range(num_items):

    if best_solution[i] == 1:
        print(
            f"Item {i + 1}: "
            f"Weight = {weights[i]}, "
            f"Value = {values[i]}"
        )

print("\nTotal Weight:", best_weight)
print("Total Value:", best_value)
print("Knapsack Capacity:", capacity)