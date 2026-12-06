from pathlib import Path
from scipy.io import loadmat
import numpy as np

DATA_DIR = Path("data/raw/paderborn/extracted")
NOMINAL_DT = 1 / 64000

rows = []

for path in sorted(DATA_DIR.glob("*/*.mat")):
    loaded = loadmat(path, simplify_cells=True)
    recording = next(
        value for key, value in loaded.items()
        if not key.startswith("__")
    )

    axis = next(
        item for item in recording["X"]
        if item["Raster"] == "HostService"
    )

    time = np.asarray(axis["Data"], dtype=float).ravel()
    intervals = np.diff(time)

    rows.append({
        "bearing": path.parent.name,
        "file": path.name,
        "samples": len(time),
        "median_us": np.median(intervals) * 1e6,
        "short_count": int(np.sum(intervals < NOMINAL_DT * 0.5)),
        "short_percent": np.mean(intervals < NOMINAL_DT * 0.5) * 100,
        "normal_percent": np.mean(
            np.abs(intervals - NOMINAL_DT) <= NOMINAL_DT * 0.02
        ) * 100,
        "min_us": np.min(intervals) * 1e6,
    })

print("=" * 75)
print("TIMESTAMP QUALITY ACROSS ALL 60 RECORDINGS")
print("=" * 75)

for bearing in ["K001", "KA04", "KI04"]:
    group = [r for r in rows if r["bearing"] == bearing]

    short_percentages = [r["short_percent"] for r in group]
    normal_percentages = [r["normal_percent"] for r in group]

    print(f"\n{bearing}")
    print(f"  Recordings: {len(group)}")
    print(
        f"  Median short-interval percentage: "
        f"{np.median(short_percentages):.3f}%"
    )
    print(
        f"  Maximum short-interval percentage: "
        f"{max(short_percentages):.3f}%"
    )
    print(
        f"  Median intervals within 2% of 64 kHz spacing: "
        f"{np.median(normal_percentages):.3f}%"
    )

print("\n" + "=" * 75)
print("MOST IRREGULAR RECORDINGS")
print("=" * 75)

for r in sorted(rows, key=lambda x: x["short_percent"], reverse=True)[:15]:
    print(
        f"{r['file']}: "
        f"samples={r['samples']}, "
        f"short intervals={r['short_count']}, "
        f"short percentage={r['short_percent']:.3f}%, "
        f"median interval={r['median_us']:.4f} us, "
        f"minimum={r['min_us']:.4f} us"
    )

print("\n" + "=" * 75)
print("OVERALL")
print("=" * 75)
print(f"Total recordings: {len(rows)}")
print(f"Recordings containing short intervals: {sum(r['short_count'] > 0 for r in rows)}")
print(f"Recordings with no short intervals: {sum(r['short_count'] == 0 for r in rows)}")
print(f"Total short intervals: {sum(r['short_count'] for r in rows)}")
