
import random
import math

# Parameters
AREA = 100
NUM_SENSORS = 3
SENSOR_RANGE = 25
NUM_PARTICLES = 10
ITERATIONS = 50

w = 0.5
c1 = 1.5
c2 = 1.5

# Calculate distance between two sensors
def distance(x1, y1, x2, y2):
    return math.sqrt((x2-x1)**2 + (y2-y1)**2)

# Calculate fitness
def fitness(position):
    covered = 0
    total = 1000

    # Check coverage using random test points
    for _ in range(total):
        x = random.uniform(0, AREA)
        y = random.uniform(0, AREA)

        for i in range(0, len(position), 2):
            if distance(x, y, position[i], position[i+1]) <= SENSOR_RANGE:
                covered += 1
                break

    C = covered / total

    # Normalized energy based on sensor-to-center distance
    energy = 0
    for i in range(0, len(position), 2):
        energy += distance(position[i], position[i+1], 50, 50)

    E = energy / (NUM_SENSORS * 71)

    # Connectivity: sensors within communication range
    connected = 0
    pairs = 0
    for i in range(0, len(position), 2):
        for j in range(i+2, len(position), 2):
            pairs += 1
            if distance(position[i], position[i+1],
                        position[j], position[j+1]) <= 60:
                connected += 1

    CR = connected / pairs

    # Fitness function (minimize)
    return 0.6*(1-C) + 0.25*E + 0.15*(1-CR)


# Initialize particles
particles = [
    [random.uniform(0, AREA) for _ in range(NUM_SENSORS*2)]
    for _ in range(NUM_PARTICLES)
]

velocities = [
    [random.uniform(-5, 5) for _ in range(NUM_SENSORS*2)]
    for _ in range(NUM_PARTICLES)
]

pbest = [p[:] for p in particles]
pbest_fit = [fitness(p) for p in particles]

best_index = pbest_fit.index(min(pbest_fit))
gbest = pbest[best_index][:]
gbest_fit = pbest_fit[best_index]

# PSO iterations
for iteration in range(ITERATIONS):

    for i in range(NUM_PARTICLES):

        for j in range(NUM_SENSORS*2):
            r1 = random.random()
            r2 = random.random()

            velocities[i][j] = (
                w * velocities[i][j]
                + c1 * r1 * (pbest[i][j] - particles[i][j])
                + c2 * r2 * (gbest[j] - particles[i][j])
            )

            particles[i][j] += velocities[i][j]

            # Keep sensors inside the area
            particles[i][j] = max(0, min(AREA, particles[i][j]))

        current_fit = fitness(particles[i])

        # Update personal best
        if current_fit < pbest_fit[i]:
            pbest[i] = particles[i][:]
            pbest_fit[i] = current_fit

        # Update global best
        if current_fit < gbest_fit:
            gbest = particles[i][:]
            gbest_fit = current_fit

    print("Iteration", iteration+1, "Best Fitness =", round(gbest_fit, 4))


# Final result
print("\nBest Sensor Arrangement:")
for i in range(NUM_SENSORS):
    print("Sensor", i+1, ":",
          round(gbest[2*i], 2),
          round(gbest[2*i+1], 2))

print("Best Fitness =", round(gbest_fit, 4))
print("Coverage =", round(1 - (gbest_fit), 4),
      "(fitness-based estimate only)")
