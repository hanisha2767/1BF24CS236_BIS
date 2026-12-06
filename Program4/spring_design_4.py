
import numpy as np
import math

# Parameters
N = 25
Pa = 0.25
iterations = 100
alpha = 0.01
lam = 1.5

# Levy flight
def levy_flight():
    sigma = (
        math.gamma(1 + lam) * math.sin(math.pi * lam / 2)
        / (math.gamma((1 + lam) / 2) * lam
           * 2 ** ((lam - 1) / 2))
    ) ** (1 / lam)

    u = np.random.normal(0, sigma)
    v = np.random.normal(0, 1)

    return u / abs(v) ** (1 / lam)


# Spring design fitness function
def fitness(x):
    d, D, n = x

    # Minimize spring material volume (approximation)
    cost = (n + 2) * D * d**2

    # Design constraints
    g1 = 1 - (D**3 * n) / (71785 * d**4)

    g2 = (
        (4 * D**2 - d * D) /
        (12566 * (D * d**3 - d**4))
        + 1 / (5108 * d**2) - 1
    )

    g3 = 1 - (140.45 * d) / (D**2 * n)

    g4 = (D + d) / 1.5 - 1

    penalty = 1000 * sum(
        max(0, g)**2 for g in [g1, g2, g3, g4]
    )

    return cost + penalty


# Initialize nests
lower = np.array([0.05, 0.25, 2.0])
upper = np.array([2.0, 1.3, 15.0])

nests = np.random.uniform(lower, upper, (N, 3))

# Main Cuckoo Search
for t in range(iterations):

    for i in range(N):

        new = nests[i] + alpha * np.array(
            [levy_flight() for _ in range(3)]
        )

        new = np.clip(new, lower, upper)

        j = np.random.randint(N)

        if fitness(new) < fitness(nests[j]):
            nests[j] = new

    # Abandon worst nests
    scores = np.array([fitness(x) for x in nests])
    count = max(1, int(Pa * N))

    worst = np.argsort(scores)[-count:]

    nests[worst] = np.random.uniform(
        lower, upper, (count, 3)
    )

# Best solution
best = nests[np.argmin([fitness(x) for x in nests])]

print("Optimal Spring Design")
print("Wire diameter:", best[0])
print("Coil diameter:", best[1])
print("Active coils:", best[2])
print("Fitness:", fitness(best))
