import numpy as np

txt = "a280-n1395.txt"      # adjust full path if needed

data = []
with open(txt, "r") as f:
    for line in f:
        parts = line.strip().split()
        if len(parts) < 2:
            continue
        try:
            t, p = float(parts[0]), float(parts[1])
            data.append([t, p])
        except ValueError:
            continue

pop = np.array(data)
print("Population size:", pop.shape[0])

# quick non-dominated filtering
def dominates(a, b):
    return (a[0] <= b[0] and a[1] <= b[1]) and (a[0] < b[0] or a[1] < b[1])

nd = []
for i in range(len(pop)):
    if not any(dominates(pop[j], pop[i]) for j in range(len(pop)) if j != i):
        nd.append(pop[i])

nd = np.array(nd)
print("Non-dominated points:", nd.shape[0])
print(nd)
