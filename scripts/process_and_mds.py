import pandas as pd, numpy as np
import matplotlib.pyplot as plt

df = pd.read_csv("dissimilarity_ratings.csv")

names = sorted(set(df.sound_a) | set(df.sound_b))
idx = {n: i for i, n in enumerate(names)}
sums = np.zeros((len(names), len(names)))
counts = np.zeros_like(sums)

for a, b, r in zip(df.sound_a, df.sound_b, df.rating):
    i, j = idx[a], idx[b]
    sums[i, j] += r; sums[j, i] += r 
    counts[i, j] += 1; counts[j, i] += 1

D = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0) / 9.0
np.fill_diagonal(D, 0)
assert (counts[np.triu_indices(len(names), 1)] > 0).all(), "missing pairs"

from sklearn.manifold import MDS
results = {}
for k in range(1, 5):
    mds = MDS(n_components=k, dissimilarity="precomputed", metric=False,
              n_init=8, random_state=0, normalized_stress="auto")
    results[k] = (mds.fit_transform(D), mds.stress_)
    print(k, results[k][1])

coords2, stress2 = results[2]
space = pd.DataFrame(coords2, columns=["dim1", "dim2"], index=names)
space.to_csv("timbre_space_2d.csv")
print(space)

fig, ax = plt.subplots(figsize=(7, 7))
ax.scatter(space.dim1, space.dim2)
for n, (x, y) in space.iterrows():
    ax.annotate(n, (x, y), fontsize=8)
ax.set_aspect("equal")
plt.show()
