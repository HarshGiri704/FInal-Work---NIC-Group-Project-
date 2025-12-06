import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.cm as cm


# ==========================================
# CONFIGURATION
# ==========================================

class CONFIG:
    ROOT_DIR = "."

    INSTANCES = [
        "a280-n279",
        "a280-n1395",
        "a280-n2790",
        "fnl4461-n4460",
        "fnl4461-n22300",
        "fnl4461-n44600",
        "pla33810-n169045",
        "pla33810-n338090",
        "pla33810-n33809",
    ]

    ALGORITHMS = {
        "SMS-EMOA": "RES_{inst}.f",
        "NSGA-II": "NSGA-II_{inst}.f",
        "Memetic": "{inst}.f",
    }

    SUBDIRS = {
        "SMS-EMOA": ".",
        "NSGA-II": ".",
        "Memetic": ".",
    }

    MARKER_SIZE = 26
    DPI = 250


# ==========================================
# UTILITY FUNCTIONS
# ==========================================

def load_front(path):
    if not os.path.isfile(path):
        return None

    try:
        data = np.loadtxt(path)
    except Exception as e:
        print(f"[WARN] Could not read {path}: {e}")
        return None

    if data.ndim == 1:
        if data.size < 2:
            return None
        data = data.reshape(-1, 2)
    elif data.shape[1] > 2:
        data = data[:, :2]

    return data


def get_non_dominated(F):
    if F is None or len(F) == 0:
        return F

    idx = np.argsort(F[:, 0])
    F_sorted = F[idx]

    nd_mask = np.ones(F_sorted.shape[0], dtype=bool)
    best_f2 = np.inf

    for i, (_, f2) in enumerate(F_sorted):
        if f2 <= best_f2:
            best_f2 = f2
        else:
            nd_mask[i] = False

    return F_sorted[nd_mask]


def hypervolume_2d(front, ref_point):
    if front is None or len(front) == 0:
        return 0.0

    mask = (front[:, 0] <= ref_point[0]) & (front[:, 1] <= ref_point[1])
    front = front[mask]

    if len(front) == 0:
        return 0.0

    front = front[np.argsort(front[:, 0])]
    hv = 0.0

    for i in range(len(front)):
        if i == len(front) - 1:
            width = ref_point[0] - front[i, 0]
        else:
            width = front[i + 1, 0] - front[i, 0]

        height = ref_point[1] - front[i, 1]

        if width > 0 and height > 0:
            hv += width * height

    return hv


# ==========================================
# MAIN COMPARISON LOGIC
# ==========================================

def compare_instances():
    cmap = cm.get_cmap("tab10", len(CONFIG.ALGORITHMS))
    hv_summary = {}

    for inst in CONFIG.INSTANCES:
        print(f"\n=== Instance: {inst} ===")

        # -------------------------------
        # Load all algorithms
        # -------------------------------
        fronts = {}
        for algo_name, pattern in CONFIG.ALGORITHMS.items():
            subdir = CONFIG.SUBDIRS.get(algo_name, ".")
            fname = pattern.format(inst=inst)
            path = os.path.join(CONFIG.ROOT_DIR, subdir, fname)

            F = load_front(path)
            if F is None or len(F) == 0:
                print(f"[WARN] Missing/empty front for {algo_name} on {inst}: {path}")
            else:
                fronts[algo_name] = F
                print(f"  Loaded {algo_name:<8} | {F.shape[0]:4d} points from {path}")

        if not fronts:
            print(f"[SKIP] No data for {inst}")
            continue

        # -------------------------------
        # Global non-dominated set
        # -------------------------------
        all_points = np.vstack(list(fronts.values()))
        global_nd = get_non_dominated(all_points)

        ideal = np.min(global_nd, axis=0)
        nadir = np.max(global_nd, axis=0)

        diff = nadir - ideal
        diff[diff == 0] = 1.0

        ref_norm = np.array([1.1, 1.1])

        print(f"  Ideal point : {ideal}")
        print(f"  Nadir point : {nadir}")

        # -------------------------------
        # Compute hypervolume per algorithm
        # -------------------------------
        hv_summary[inst] = {}
        for algo_name, F in fronts.items():
            nd = get_non_dominated(F)
            norm = (nd - ideal) / diff
            hv = hypervolume_2d(norm, ref_norm)
            hv_summary[inst][algo_name] = hv
            print(f"  HV({algo_name}) = {hv:.6f}")

        # -------------------------------
        # Plot the fronts together
        # -------------------------------
        plt.figure(figsize=(7, 5))

        print(inst)
        print("=" * 60)
        plt.title(inst + "\n" + "=" * 60, loc="left")

        markers = ["o", "s", "D"]
        xs, ys = [], []

        for i, (algo_name, F) in enumerate(fronts.items()):
            color = cmap(i)
            marker = markers[i % len(markers)]
            label = f"{algo_name}"
            plt.scatter(
                F[:, 0],
                F[:, 1],
                label=label,
                s=CONFIG.MARKER_SIZE,
                edgecolors=color,
                facecolors="none",
                marker=marker,
                alpha=0.85,
                linewidths=1.0,
            )
            xs.append(F[:, 0])
            ys.append(F[:, 1])

        # global limits that keep all algorithms visible
        all_x = np.concatenate(xs)
        all_y = np.concatenate(ys)

        x_min, x_max = np.min(all_x), np.max(all_x)
        y_min, y_max = np.min(all_y), np.max(all_y)

        x_margin = 0.05 * (x_max - x_min) if x_max > x_min else 1.0
        y_margin = 0.05 * (y_max - y_min) if y_max > y_min else 1.0

        plt.xlim(x_min - x_margin, x_max + x_margin)
        plt.ylim(y_min - y_margin, y_max + y_margin)
        plt.xlabel("time")
        plt.ylabel("negative profit")
        plt.grid(True, alpha=0.3)
        plt.legend(frameon=True, loc="best")
        plt.tight_layout()

        out_name = f"COMPARE_ALL_{inst}.png"
        plt.savefig(out_name, dpi=CONFIG.DPI)
        plt.close()
        print(f"  Plot saved to {out_name}")

    # -------------------------------
    # Hypervolume summary
    # -------------------------------
    print("\n================ HYPERVOLUME SUMMARY ================")
    for inst in CONFIG.INSTANCES:
        if inst not in hv_summary:
            continue
        print(f"\nInstance: {inst}")
        ranking = sorted(hv_summary[inst].items(), key=lambda x: -x[1])
        for algo, hv in ranking:
            print(f"  {algo:<10} HV = {hv:.6f}")
        best_algo, best_hv = ranking[0]
        print(f"  -> Best: {best_algo} (HV = {best_hv:.6f})")


# ==========================================
# ENTRY POINT
# ==========================================

if __name__ == "__main__":
    compare_instances()
