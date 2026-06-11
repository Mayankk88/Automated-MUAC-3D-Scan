import open3d as o3d
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN

pcd = o3d.io.read_point_cloud("human_only.ply")
points = np.asarray(pcd.points)
z_min  = points[:, 2].min()
z_max  = points[:, 2].max()
height = z_max - z_min

print(f"Height: {height*100:.1f} cm  |  Z: {z_min:.3f} to {z_max:.3f}")

pcts = [0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]
fig, axes = plt.subplots(2, 4, figsize=(22, 11))
axes = axes.flatten()

colors6 = ['tab:red','tab:blue','tab:green','tab:orange','tab:purple','tab:brown']

for idx, pct in enumerate(pcts):
    slice_z = z_min + pct * height
    xy = points[
        (points[:, 2] >= slice_z - 0.015) &
        (points[:, 2] <= slice_z + 0.015)
    ][:, :2]

    ax = axes[idx]

    if len(xy) < 5:
        ax.set_title(f"{int(pct*100)}%: no pts"); continue

    lb = DBSCAN(eps=0.02, min_samples=3).fit(xy).labels_
    unique = sorted(set(lb) - {-1})
    body_c = xy.mean(axis=0)

    for i, l in enumerate(unique):
        pts = xy[lb == l]
        c   = pts.mean(axis=0)
        d   = np.linalg.norm(pts - c, axis=1)
        db  = np.linalg.norm(c - body_c) * 100
        r   = d.mean() * 100
        mu  = 2 * np.pi * r
        ax.scatter(pts[:, 0], pts[:, 1],
                   s=15, color=colors6[i % 6],
                   label=f"C{l}:n={len(pts)},r={r:.1f}cm,d={db:.0f}cm")

    if np.sum(lb == -1) > 0:
        ax.scatter(xy[lb == -1, 0], xy[lb == -1, 1],
                   c='lightgray', s=3, alpha=0.4)
    ax.scatter(*body_c, c='black', s=100, marker='x', linewidths=2, zorder=10)

    ax.set_title(f"{int(pct*100)}% height  Z={slice_z:.3f}m\n"
                 f"{len(xy)} pts  |  {len(unique)} clusters")
    ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)")
    ax.axis('equal'); ax.grid(True)
    ax.legend(fontsize=5, loc='upper left')

    # print summary
    print(f"\n{int(pct*100)}%  Z={slice_z:.3f}  pts={len(xy)}  clusters={len(unique)}")
    for l in unique:
        pts = xy[lb == l]
        c = pts.mean(axis=0)
        d = np.linalg.norm(pts - c, axis=1)
        db = np.linalg.norm(c - body_c) * 100
        print(f"  C{l}: n={len(pts)}, r={d.mean()*100:.2f}cm, "
              f"std={d.std()*100:.2f}cm, dist={db:.1f}cm, "
              f"cx={c[0]:.3f}, MUAC={2*np.pi*d.mean()*100:.2f}cm")

# last panel: side-view XZ to understand body posture
ax_last = axes[7]
ax_last.scatter(points[:, 0], points[:, 2], s=0.3, alpha=0.2, c='steelblue')
for pct in pcts:
    slice_z = z_min + pct * height
    ax_last.axhline(y=slice_z, color='red', lw=0.8, alpha=0.7,
                    label=f"{int(pct*100)}% Z={slice_z:.2f}")
ax_last.set_title("Side View (X-Z)\nRed lines = slices")
ax_last.set_xlabel("X (m)"); ax_last.set_ylabel("Z (m)")
ax_last.grid(True); ax_last.legend(fontsize=5)

plt.tight_layout()
plt.savefig('slice_investigation.png', dpi=130, bbox_inches='tight')
print("\n✅ Saved: slice_investigation.png")
