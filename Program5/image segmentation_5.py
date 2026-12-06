# install library pip install numpy matplotlib pillow
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import math

# Parameters
N = 20
Pa = 0.25
iterations = 100
alpha = 0.1
lam = 1.5

# Load grayscale medical image
image = Image.open("brain_mri.png").convert("L")
img = np.array(image)

# Calculate histogram
hist, _ = np.histogram(
    img.flatten(), bins=256, range=(0, 256)
)

prob = hist / hist.sum()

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


# Otsu fitness function
def fitness(x):

    t1, t2 = sorted(np.clip(x, 1, 254).astype(int))

    if t1 == t2:
        return 0

    bins = np.arange(256)
    total_mean = np.sum(bins * prob)

    thresholds = [0, t1 + 1, t2 + 1, 256]

    variance = 0

    for i in range(3):

        p = prob[thresholds[i]:thresholds[i+1]]

        weight = np.sum(p)

        if weight == 0:
            continue

        mean = np.sum(
            bins[thresholds[i]:thresholds[i+1]] * p
        ) / weight

        variance += weight * (mean - total_mean)**2

    return variance


# Initialize nests with two thresholds
nests = np.random.uniform(1, 254, (N, 2))


# Cuckoo Search
for t in range(iterations):

    for i in range(N):

        # Generate new solution using Levy flight
        new = nests[i] + alpha * np.array(
            [levy_flight(), levy_flight()]
        )

        new = np.clip(new, 1, 254)

        j = np.random.randint(N)

        # Maximize Otsu fitness
        if fitness(new) > fitness(nests[j]):
            nests[j] = new

    # Abandon worst nests
    scores = np.array([fitness(x) for x in nests])

    count = max(1, int(Pa * N))

    worst = np.argsort(scores)[:count]

    nests[worst] = np.random.uniform(
        1, 254, (count, 2)
    )


# Find best nest
best = nests[np.argmax([fitness(x) for x in nests])]

t1, t2 = sorted(best.astype(int))

print("Optimal Thresholds:", t1, t2)
print("Best Fitness:", fitness(best))


# Segment the image
segmented = np.zeros_like(img)

segmented[img <= t1] = 0
segmented[(img > t1) & (img <= t2)] = 127
segmented[img > t2] = 255


# Display results
plt.figure(figsize=(12, 4))

plt.subplot(1, 2, 1)
plt.imshow(img, cmap="gray")
plt.title("Original MRI Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(segmented, cmap="gray")
plt.title("Cuckoo Search Segmentation")
plt.axis("off")

plt.show()
