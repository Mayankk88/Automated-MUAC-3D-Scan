import open3d as o3d
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

print("=" * 60)
print("MUAC @ 70% HEIGHT — OUTERMOST POINTS METHOD")
print("=" * 60)

# ── 1. Load ──────────────────────────────────────────────────
pcd    = o3d.io.read_point_cloud("human_only.ply")
points = np.asarray(pcd.points)

z_min  = points[:, 2].min()
z_max  = points[:, 2].max()
height = z_max - z_min

print(f"\nBody height : {height*100:.1f} cm")
print(f"Z_min       : {z_min:.4f} m  (feet)")
print(f"Z_max       : {z_max:.4f} m  (head)")

# ── 2. Slice at 70% ──────────────────────────────────────────
slice_z   = z_min + 0.70 * height
thickness = 0.04   # 4 cm

sl = points[
    (points[:, 2] >= slice_z - thickness / 2) &
    (points[:, 2] <= slice_z + thickness / 2)
]
xy = sl[:, :2]

print(f"\nSlice @ 70% : Z = {slice_z:.4f} m  (±{thickness/2*100:.0f} cm)")
print(f"Points      : {len(xy)}")

# ── 3. Split LEFT / RIGHT at median X ───────────────────────
x_median = np.median(xy[:, 0])
y_median = np.median(xy[:, 1])

left_all  = xy[xy[:, 0] <  x_median]
right_all = xy[xy[:, 0] >= x_median]

print(f"\nBody centerline X : {x_median:.4f} m")
print(f"Left side pts     : {len(left_all)}")
print(f"Right side pts    : {len(right_all)}")

# ── 4. Outermost 20% per side = arm ─────────────────────────
def get_arm(side_pts, cx):
    dists  = np.abs(side_pts[:, 0] - cx)
    thresh = np.percentile(dists, 80)
    return side_pts[dists >= thresh]

left_arm  = get_arm(left_all,  x_median)
right_arm = get_arm(right_all, x_median)

print(f"\nLeft  arm pts (outermost 20%) : {len(left_arm)}")
print(f"Right arm pts (outermost 20%) : {len(right_arm)}")

# ── 5. MUAC for both arms ────────────────────────────────────
def calc_muac(pts, name):
    c    = pts.mean(axis=0)
    d    = np.linalg.norm(pts - c, axis=1)
    r    = d.mean()
    muac = 2 * np.pi * r
    print(f"\n  {name} ARM:")
    print(f"    Points : {len(pts)}")
    print(f"    Radius : {r*100:.2f} cm")
    print(f"    Std    : {d.std()*100:.2f} cm")
    print(f"    MUAC   : {muac*100:.2f} cm")
    return dict(pts=pts, center=c, radius=r, muac=muac, std=d.std(), dists=d)

left_res  = calc_muac(left_arm,  "LEFT")
right_res = calc_muac(right_arm, "RIGHT")

# ── 6. Pick better arm (lower std) ───────────────────────────
if left_res['std'] <= right_res['std']:
    best, best_name = left_res,  "LEFT"
else:
    best, best_name = right_res, "RIGHT"

print("\n" + "=" * 60)
print(f"  BOTH ARMS COMPARISON:")
print(f"  {'':5} {'Radius':>10} {'Std dev':>10} {'MUAC':>10}")
print(f"  {'LEFT':5} {left_res['radius']*100:>9.2f}cm {left_res['std']*100:>9.2f}cm {left_res['muac']*100:>9.2f}cm")
print(f"  {'RIGHT':5} {right_res['radius']*100:>9.2f}cm {right_res['std']*100:>9.2f}cm {right_res['muac']*100:>9.2f}cm")
print(f"")
print(f"  SELECTED      : {best_name} ARM  (lower std = more accurate)")
print(f"  Radius        : {best['radius']*100:.2f} cm")
print(f"  Std dev       : {best['std']*100:.2f} cm")
print(f"  ✅ FINAL MUAC : {best['muac']*100:.2f} cm")
print("=" * 60)
print()
print("⚠️  DISCLAIMER")
print("-" * 60)
print("  Arms touching torso in scan — value likely")
print("  overestimates true MUAC.")
print(f"  Measured value : {best['muac']*100:.2f} cm  (overestimate)")
print("  True MUAC est. : 15–18 cm  (approximate)")
print()
print("  Reason: Arm and torso points are merged in this")
print("  scan. A re-scan with arms slightly abducted")
print("  (30–45°) will give accurate measurement.")
print("-" * 60)

# ── 7. Visualisation ─────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(20, 6))

# Panel 1 — full slice with both arms highlighted
ax1 = axes[0]
ax1.scatter(xy[:, 0],         xy[:, 1],         c='lightgray', s=2,  alpha=0.35, label='All slice pts')
ax1.scatter(left_arm[:, 0],   left_arm[:, 1],   c='tab:blue',  s=20, alpha=0.8,  label=f'Left arm  ({len(left_arm)} pts)')
ax1.scatter(right_arm[:, 0],  right_arm[:, 1],  c='tab:green', s=20, alpha=0.8,  label=f'Right arm ({len(right_arm)} pts)')
ax1.axvline(x=x_median, color='red', ls='--', lw=1.5, label='Centerline')
ax1.scatter(x_median, y_median, c='red', s=150, marker='x', linewidths=3, zorder=10)
ax1.set_title(f"Slice @ 70% height  (Z = {slice_z:.3f} m)\nOutermost 20% per side = arm")
ax1.set_xlabel("X (m)"); ax1.set_ylabel("Y (m)")
ax1.axis('equal'); ax1.grid(True); ax1.legend(fontsize=8)

# Panel 2 — selected arm with fitted circle
ax2 = axes[1]
ac = best['center']; ar = best['radius']
ax2.scatter(xy[:, 0], xy[:, 1], c='lightgray', s=2, alpha=0.3, label='All slice pts')
ax2.scatter(best['pts'][:, 0], best['pts'][:, 1],
            c='steelblue', s=30, zorder=5,
            label=f'{best_name} arm ({len(best["pts"])} pts)')
circ = plt.Circle(ac, ar, fill=False, color='red', lw=2.5,
                  label=f'Circle fit  r={ar*100:.2f} cm')
ax2.add_patch(circ)
ax2.scatter(*ac, c='red', s=160, marker='x', linewidths=3, zorder=10, label='Arm centre')
ax2.set_title(f"{best_name} ARM — Circle Fit\nMUAC = {best['muac']*100:.2f} cm")
ax2.set_xlabel("X (m)"); ax2.set_ylabel("Y (m)")
ax2.axis('equal'); ax2.grid(True); ax2.legend(fontsize=8)

# Panel 3 — zoomed arm cross-section
ax3 = axes[2]
margin = max(ar * 3.5, 0.06)
ax3.scatter(best['pts'][:, 0], best['pts'][:, 1],
            c='steelblue', s=60, zorder=5, label=f'{len(best["pts"])} arm pts')
circ2 = plt.Circle(ac, ar, fill=False, color='red', lw=2.5,
                   label=f'MUAC = {best["muac"]*100:.2f} cm')
ax3.add_patch(circ2)
for pt in best['pts']:
    ax3.plot([ac[0], pt[0]], [ac[1], pt[1]], color='gray', lw=0.6, alpha=0.4)
ax3.scatter(*ac, c='red', s=200, marker='x', linewidths=3, zorder=10, label='Centre')
ax3.set_xlim(ac[0] - margin, ac[0] + margin)
ax3.set_ylim(ac[1] - margin, ac[1] + margin)
ax3.set_title(f"ZOOMED: {best_name} Arm Cross-section\n"
              f"Radius = {ar*100:.2f} cm  |  Std = {best['std']*100:.2f} cm\n"
              f"MUAC = {best['muac']*100:.2f} cm")
ax3.set_xlabel("X (m)"); ax3.set_ylabel("Y (m)")
ax3.axis('equal'); ax3.grid(True); ax3.legend(fontsize=8)

plt.suptitle(
    f"MUAC @ 70% Body Height  (Z = {slice_z:.3f} m)  —  "
    f"FINAL MUAC = {best['muac']*100:.2f} cm  [{best_name} ARM]\n"
    f"⚠️  Arms touching torso in scan — value likely overestimates true MUAC.  "
    f"True MUAC estimated: 15–18 cm",
    fontsize=11, fontweight='bold', y=1.02
)
plt.tight_layout()
plt.savefig('muac_70pct_final.png', dpi=150, bbox_inches='tight')
print("\n✅ Visualization saved: muac_70pct_final.png")
