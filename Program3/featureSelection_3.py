
import numpy as np
import random

# Sample dataset: 10 students and 6 features
data = np.array([
    [80, 5, 75, 7, 2, 165],
    [70, 4, 68, 8, 3, 170],
    [90, 7, 88, 6, 1, 175],
    [60, 3, 55, 9, 4, 160],
    [85, 6, 82, 7, 2, 172],
    [75, 5, 72, 8, 3, 168],
    [95, 8, 92, 6, 1, 180],
    [65, 3, 60, 9, 4, 162],
    [88, 7, 85, 7, 2, 176],
    [72, 4, 70, 8, 3, 166]
])

feature_names = [
    "Attendance",
    "Study_Hours",
    "Assignment_Marks",
    "Sleep_Hours",
    "Favourite_Number",
    "Height"
]

num_features = data.shape[1]

# Parameters based on the research paper
NUM_ANTS = num_features
NUM_CYCLES = 50
NUM_FEATURES_PER_ANT = 3
NUM_SELECTED = 3

INITIAL_PHEROMONE = 0.2
RHO = 0.2
Q0 = 0.7
BETA = 1

random.seed(10)
np.random.seed(10)


# Step 1: Calculate cosine similarity
def calculate_similarity(data):
    similarity = np.zeros((num_features, num_features))

    for i in range(num_features):
        for j in range(num_features):
            a = data[:, i]
            b = data[:, j]

            denominator = np.linalg.norm(a) * np.linalg.norm(b)

            if denominator == 0:
                similarity[i][j] = 0
            else:
                similarity[i][j] = abs(
                    np.dot(a, b) / denominator
                )

    return similarity


similarity = calculate_similarity(data)

# Step 2: Initialize pheromone
pheromone = np.full(num_features, INITIAL_PHEROMONE)


# Step 3: ACO feature selection
for cycle in range(NUM_CYCLES):

    feature_counter = np.zeros(num_features)

    for ant in range(NUM_ANTS):

        # Place ant randomly on a feature
        current = random.randrange(num_features)
        visited = {current}
        selected = []

        # Each ant selects a fixed number of features
        for step in range(NUM_FEATURES_PER_ANT):

            candidates = [
                i for i in range(num_features)
                if i not in visited
            ]

            if not candidates:
                break

            # Heuristic = inverse of feature similarity
            heuristic = np.array([
                1 / (similarity[current][j] + 1e-10)
                for j in candidates
            ])

            # Calculate selection values
            values = np.array([
                pheromone[j] * (heuristic[k] ** BETA)
                for k, j in enumerate(candidates)
            ])

            q = random.random()

            # Greedy selection or probabilistic selection
            if q <= Q0:
                chosen = candidates[np.argmax(values)]
            else:
                probabilities = values / np.sum(values)
                chosen = random.choices(
                    candidates,
                    weights=probabilities,
                    k=1
                )[0]

            selected.append(chosen)
            visited.add(chosen)

            # Update feature counter
            feature_counter[chosen] += 1

            current = chosen

    # Step 4: Global pheromone update
    total = np.sum(feature_counter)

    if total > 0:
        pheromone = (
            (1 - RHO) * pheromone
            + feature_counter / total
        )

# Step 5: Rank features by pheromone
ranked_features = np.argsort(-pheromone)

best_features = ranked_features[:NUM_SELECTED]

# Display results
print("Feature Pheromone Values:")
for i in range(num_features):
    print(feature_names[i], ":", round(pheromone[i], 4))

print("\nSelected Features:")
for i in best_features:
    print(feature_names[i])

# Create reduced dataset
reduced_data = data[:, best_features]

print("\nOriginal Dataset Shape:", data.shape)
print("Reduced Dataset Shape:", reduced_data.shape)

print("\nReduced Dataset:")
print(reduced_data)
