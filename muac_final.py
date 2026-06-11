import open3d as o3d
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN

print("=" * 60)
print("MUAC CALCULATION - DBSCAN ARM ISOLATION")
print("=" * 60)

# Load point cloud
pcd = o3d.io.read_point_cloud("human_only.ply")
points = np.asarray(pcd.points)

z_min = points[:, 2].min()
z_max = points[:, 2].max()
height = z_max - z_min

print(f"Body height: {height*100:.1f} cm\n")

# ── Slice at 40% height (confirmed correct by find_correct_muac.py) ──
slice_z   = z_min + 0.40 * height
thickness = 0.05   # 5 cm thick

slice_points = points[
    (points[:, 2] >= slice_z - thickness / 2) &
    (points[:, 2] <= slice_z + thickness / 2)
]

print(f"Height slice: 40% ({slice_z:.3f} m)")
print(f"Points in slice: {len(slice_points)}\n")

xy = slice_points[:, :2]

# Body center
body_center = xy.mean(axis=0)
print(f"Body center: X={body_center[0]:.3f}, Y={body_center[1]:.3f}")

# ── DBSCAN clustering ──
# eps=0.015 is tighter → separates arm from torso better at 40%
clustering = DBSCAN(eps=0.015, min_samples=3).fit(xy)
labels = clustering.labels_

unique_labels = set(labels)
unique_labels.discard(-1)
print(f"Clusters found: {len(unique_labels)}\n")

# Analyse clusters
clusters = []
for label in unique_labels:
    c_xy     = xy[labels == label]
    c_center = c_xy.mean(axis=0)
    dists    = np.linalg.norm(c_xy - c_center, axis=1)
    dist_body = np.linalg.norm(c_center - body_center)

    clusters.append({
        'label'        : label,
        'points'       : c_xy,
        'center'       : c_center,
        'size'         : len(c_xy),
        'radius'       : dists.mean(),
        'std'          : dists.std(),
        'dist_from_body': dist_body
    })

    print(f"Cluster {label}:")
    print(f"  Points : {len(c_xy)}")
    print(f"  Radius : {dists.mean()*100:.2f} cm")
    print(f"  Std    : {dists.std()*100:.2f} cm")
    print(f"  Dist from body center: {dist_body*100:.2f} cm\n")

# ── Select arm cluster ──
# Arm criteria: radius 2–6 cm, std < 2 cm, away from body center > 8 cm, size > 5
arm_candidates = [
    c for c in clusters
    if 2 <= c['radius']*100 <= 6
    and c['std']*100 < 2.0
    and c['dist_from_body']*100 > 8
    and c['size'] > 5
]

if arm_candidates:
    arm_cluster = min(arm_candidates, key=lambda c: c['std'])
    print(f"✅ Ideal arm cluster found: Cluster {arm_cluster['label']}")
else:
    print("⚠️ No ideal cluster. Using outermost-20% fallback...")
    # Fallback: outermost 20% of left/right side
    x_median  = np.median(xy[:, 0])
    left_all  = xy[xy[:, 0] <  x_median]
    right_all = xy[xy[:, 0] >= x_median]

    def get_arm(side_pts, cx):
        dists = np.abs(side_pts[:, 0] - cx)
        return side_pts[dists >= np.percentile(dists, 80)]

    left_arm  = get_arm(left_all,  x_median)
    right_arm = get_arm(right_all, x_median)

    def std_of(pts):
        c = pts.mean(axis=0)
        return np.linalg.norm(pts - c, axis=1).std()

    if std_of(left_arm) <= std_of(right_arm):
        arm_pts  = left_arm;  arm_name = "LEFT"
    else:
        arm_pts  = right_arm; arm_name = "RIGHT"

    # Wrap as fake cluster dict
    c = arm_pts.mean(axis=0)
    d = np.linalg.norm(arm_pts - c, axis=1)
    arm_cluster = {
        'label': 'fallback', 'points': arm_pts, 'center': c,
        'size': len(arm_pts), 'radius': d.mean(), 'std': d.std(),
        'dist_from_body': np.linalg.norm(c - body_center)
    }
    print(f"  Using {arm_name} outermost arm: {len(arm_pts)} points")

# ── Calculate MUAC ──
arm_xy     = arm_cluster['points']
arm_center = arm_cluster['center']
distances  = np.linalg.norm(arm_xy - arm_center, axis=1)
avg_radius = distances.mean()
circumference = 2 * np.pi * avg_radius

print("\n" + "=" * 60)
print(f"SELECTED ARM CLUSTER: {arm_cluster['label']}")
print("=" * 60)
print(f"Points  : {len(arm_xy)}")
print(f"Radius  : {avg_radius*100:.2f} cm")
print(f"Diameter: {2*avg_radius*100:.2f} cm")
print(f"MUAC    : {circumference*100:.2f} cm")
print(f"\nStats:")
print(f"  Min radius: {distances.min()*100:.2f} cm")
print(f"  Max radius: {distances.max()*100:.2f} cm")
print(f"  Std       : {distances.std()*100:.2f} cm")
print("=" * 60)
print(f"\n✅ FINAL MUAC: {circumference*100:.2f} cm")
print("=" * 60)

# ── Visualization ──
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

ax1 = axes[0]
for c in clusters:
    color = 'red' if c['label'] == arm_cluster['label'] else None
    ax1.scatter(c['points'][:, 0], c['points'][:, 1],
                s=20 if color else 5, alpha=0.8 if color else 0.4,
                color=color,
                label=f"ARM Cluster {c['label']}" if color else f"Cluster {c['label']}")
if -1 in labels:
    ax1.scatter(xy[labels == -1, 0], xy[labels == -1, 1],
                c='gray', s=1, alpha=0.2, label='Noise')
ax1.scatter(*body_center, c='black', s=200, marker='x', linewidths=3,
            label='Body center', zorder=10)
ax1.set_title('All Clusters @ 40% Height')
ax1.set_xlabel('X (m)'); ax1.set_ylabel('Y (m)')
ax1.axis('equal'); ax1.legend(fontsize=7); ax1.grid(True)

ax2 = axes[1]
ax2.scatter(arm_xy[:, 0], arm_xy[:, 1], c='blue', s=10, alpha=0.6, label='Arm points')
circle = plt.Circle(arm_center, avg_radius, fill=False, color='red', lw=2, label='Fitted circle')
ax2.add_patch(circle)
ax2.scatter(*arm_center, c='red', s=150, marker='x', linewidths=3, label='Arm center')
ax2.set_title(f'Selected Arm\nMUAC = {circumference*100:.2f} cm  |  Radius = {avg_radius*100:.2f} cm')
ax2.set_xlabel('X (m)'); ax2.set_ylabel('Y (m)')
ax2.axis('equal'); ax2.legend(fontsize=7); ax2.grid(True)

plt.tight_layout()
plt.savefig('muac_final_result.png', dpi=150)
print("\n✅ Saved: muac_final_result.png")
