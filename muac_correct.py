import open3d as o3d
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN

print("=" * 65)
print("MUAC — CORRECT LOCATION: 70% HEIGHT + STRICT ARM ISOLATION")
print("=" * 65)

# ── 1. Load ──────────────────────────────────────────────────────
pcd = o3d.io.read_point_cloud("human_only.ply")
points = np.asarray(pcd.points)

z_min  = points[:, 2].min()
z_max  = points[:, 2].max()
height = z_max - z_min

print(f"\nBody height : {height*100:.1f} cm")
print(f"Z_min (feet): {z_min:.4f} m")
print(f"Z_max (head): {z_max:.4f} m")

# ── 2. Slice at 70% height ──────────────────────────────────────
slice_z   = z_min + 0.70 * height      # = -0.388 + 0.7*0.99 = 0.305 m
thickness = 0.02                        # ±1 cm → total 2 cm slice

sl_mask = (points[:, 2] >= slice_z - thickness / 2) & \
          (points[:, 2] <= slice_z + thickness / 2)
sl      = points[sl_mask]
xy      = sl[:, :2]

print(f"\nSlice @ 70% height : Z = {slice_z:.4f} m  (±{thickness/2*100:.0f} cm)")
print(f"Points in slice    : {len(xy)}")

# ── 3. DBSCAN — eps=0.02 gives best cluster separation ──────────
body_center = xy.mean(axis=0)
labels      = DBSCAN(eps=0.02, min_samples=3).fit(xy).labels_

unique = sorted(set(labels) - {-1})
print(f"\nDBSCAN clusters found: {len(unique)}")
print(f"Body center: X={body_center[0]:.3f}  Y={body_center[1]:.3f}")
print()

# ── 4. Analyse every cluster ─────────────────────────────────────
print(f"{'Cluster':>8} | {'Size':>5} | {'CX':>7} | {'CY':>7} | "
      f"{'Radius(cm)':>10} | {'Std(cm)':>8} | {'DistBody(cm)':>13} | {'MUAC(cm)':>9}")
print("-" * 80)

clusters = []
for lbl in unique:
    pts = xy[labels == lbl]
    c   = pts.mean(axis=0)
    d   = np.linalg.norm(pts - c, axis=1)
    db  = np.linalg.norm(c - body_center) * 100
    r   = d.mean() * 100
    std = d.std()  * 100
    mu  = 2 * np.pi * d.mean() * 100
    clusters.append(dict(label=lbl, pts=pts, center=c,
                         radius=d.mean(), std=d.std(), dist=db,
                         muac=mu, r_cm=r, std_cm=std))
    print(f"{lbl:>8} | {len(pts):>5} | {c[0]:>7.3f} | {c[1]:>7.3f} | "
          f"{r:>10.2f} | {std:>8.2f} | {db:>13.1f} | {mu:>9.2f}")

noise_n = int(np.sum(labels == -1))
print(f"  Noise points: {noise_n}")

# ── 5. Select arm cluster ────────────────────────────────────────
# Criteria (strict):
#   • dist from body center > 20 cm  (away from torso)
#   • radius 1.5–5.5 cm              (arm-sized cross-section)
#   • std < 2.5 cm                   (roughly circular)
#   • size >= 10 points
arm_cands = [c for c in clusters
             if c['dist']   > 20
             and 1.5 <= c['r_cm'] <= 5.5
             and c['std_cm'] < 2.5
             and len(c['pts']) >= 10]

if not arm_cands:
    # Relax: dist > 15, radius < 6.5
    print("\n⚠  Strict criteria found nothing — relaxing thresholds...")
    arm_cands = [c for c in clusters
                 if c['dist']   > 15
                 and c['r_cm'] <= 6.5
                 and len(c['pts']) >= 8]

if not arm_cands:
    print("❌ Could not isolate arm cluster.")
    exit()

# Pick the one with smallest std (most circular = cleanest arm cross-section)
best = min(arm_cands, key=lambda x: x['std'])

print(f"\n✅ Selected arm cluster : {best['label']}")
print(f"   Size      : {len(best['pts'])} points")
print(f"   Radius    : {best['r_cm']:.2f} cm")
print(f"   Std       : {best['std_cm']:.2f} cm")
print(f"   Dist body : {best['dist']:.1f} cm")

# ── 6. Final MUAC ────────────────────────────────────────────────
print("\n" + "=" * 65)
print(f"  ✅ FINAL MUAC = {best['muac']:.2f} cm")
print(f"     (Circle fit on cluster {best['label']}, "
      f"radius = {best['r_cm']:.2f} cm)")
print("=" * 65)

# ── 7. Visualisation (3 panels) ──────────────────────────────────
colors = ['tab:red', 'tab:blue', 'tab:green',
          'tab:orange', 'tab:purple', 'tab:brown', 'tab:pink']

fig, axes = plt.subplots(1, 3, figsize=(20, 6))

# Panel 1 — all clusters colour-coded
ax1 = axes[0]
for i, cl in enumerate(clusters):
    is_arm = (cl['label'] == best['label'])
    ax1.scatter(cl['pts'][:, 0], cl['pts'][:, 1],
                s=25 if is_arm else 8,
                color=colors[i % len(colors)],
                alpha=0.9 if is_arm else 0.5,
                zorder=5 if is_arm else 2,
                label=f"C{cl['label']}: n={len(cl['pts'])}, "
                      f"r={cl['r_cm']:.1f}cm, "
                      f"d={cl['dist']:.0f}cm"
                      + (" ← ARM" if is_arm else ""))
if noise_n > 0:
    ax1.scatter(xy[labels == -1, 0], xy[labels == -1, 1],
                c='lightgray', s=3, alpha=0.4, label='Noise')
ax1.scatter(*body_center, c='black', s=200, marker='x',
            linewidths=3, label='Body centre', zorder=10)
ax1.set_title(f"All DBSCAN Clusters @ 70% height\n"
              f"Z = {slice_z:.3f} m  |  eps = 0.02")
ax1.set_xlabel("X (m)"); ax1.set_ylabel("Y (m)")
ax1.axis('equal'); ax1.grid(True)
ax1.legend(fontsize=6, loc='upper left')

# Panel 2 — selected arm with circle overlaid on full slice
ax2 = axes[1]
ax2.scatter(xy[:, 0], xy[:, 1],
            c='lightgray', s=4, alpha=0.35, label='All slice pts')
ax2.scatter(best['pts'][:, 0], best['pts'][:, 1],
            c='steelblue', s=35, zorder=5,
            label=f"ARM pts (n={len(best['pts'])})")
circ1 = plt.Circle(best['center'], best['radius'],
                   fill=False, color='red', lw=2.5,
                   label=f"Circle fit  r={best['r_cm']:.2f} cm")
ax2.add_patch(circ1)
ax2.scatter(*best['center'], c='red', s=160, marker='x',
            linewidths=3, zorder=10, label='Arm centre')
ax2.scatter(*body_center, c='black', s=120, marker='+',
            linewidths=3, zorder=10, label='Body centre')
ax2.set_title(f"ARM Cluster {best['label']} on Full Slice\n"
              f"MUAC = {best['muac']:.2f} cm")
ax2.set_xlabel("X (m)"); ax2.set_ylabel("Y (m)")
ax2.axis('equal'); ax2.grid(True); ax2.legend(fontsize=7)

# Panel 3 — zoomed into arm cross-section
ax3 = axes[2]
ac  = best['center']
ar  = best['radius']
ap  = best['pts']
margin = max(ar * 3.0, 0.05)

ax3.scatter(ap[:, 0], ap[:, 1],
            c='steelblue', s=60, zorder=5,
            label=f"{len(ap)} arm points")
circ2 = plt.Circle(ac, ar, fill=False, color='red', lw=2.5,
                   label=f"MUAC = {best['muac']:.2f} cm")
ax3.add_patch(circ2)
# draw radius lines to each point
for pt in ap:
    ax3.plot([ac[0], pt[0]], [ac[1], pt[1]],
             color='gray', lw=0.5, alpha=0.4)
ax3.scatter(*ac, c='red', s=200, marker='x',
            linewidths=3, zorder=10, label='Arm centre')
ax3.set_xlim(ac[0] - margin, ac[0] + margin)
ax3.set_ylim(ac[1] - margin, ac[1] + margin)
ax3.set_title(f"ZOOMED: Arm Cross-section\n"
              f"Radius = {best['r_cm']:.2f} cm  |  "
              f"MUAC = {best['muac']:.2f} cm\n"
              f"Std = {best['std_cm']:.2f} cm")
ax3.set_xlabel("X (m)"); ax3.set_ylabel("Y (m)")
ax3.axis('equal'); ax3.grid(True); ax3.legend(fontsize=8)

plt.suptitle(
    f"MUAC Measurement @ 70% body height  (Z = {slice_z:.3f} m)\n"
    f"Cluster {best['label']} isolated via DBSCAN(eps=0.02)  —  "
    f"FINAL MUAC = {best['muac']:.2f} cm",
    fontsize=11, fontweight='bold', y=1.01
)
plt.tight_layout()
plt.savefig('muac_70pct_arm_isolated.png', dpi=150, bbox_inches='tight')
print("\n✅ Visualization saved: muac_70pct_arm_isolated.png")
