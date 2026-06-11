import open3d as o3d
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

print("=" * 60)
print("MUAC - OUTERMOST POINTS METHOD")
print("=" * 60)

# Load
pcd = o3d.io.read_point_cloud("human_only.ply")
points = np.asarray(pcd.points)

z_min = points[:, 2].min()
z_max = points[:, 2].max()
height = z_max - z_min

# ── Slice at 40% height (confirmed correct) ──
slice_z   = z_min + 0.40 * height
thickness = 0.04   # 4 cm

slice_points = points[
    (points[:, 2] >= slice_z - thickness / 2) &
    (points[:, 2] <= slice_z + thickness / 2)
]

xy = slice_points[:, :2]
print(f"Slice at 40% height ({slice_z:.3f} m)")
print(f"Points in slice: {len(xy)}")

# Body centerline
x_median = np.median(xy[:, 0])
y_median = np.median(xy[:, 1])
print(f"Body center: X={x_median:.3f}, Y={y_median:.3f}\n")

# Separate left / right
left_points  = xy[xy[:, 0] <  x_median]
right_points = xy[xy[:, 0] >= x_median]

print(f"Left side : {len(left_points)} points")
print(f"Right side: {len(right_points)} points\n")

# Outermost 20% per side = arm
def get_outermost_arm(side_pts, center_x):
    dists  = np.abs(side_pts[:, 0] - center_x)
    thresh = np.percentile(dists, 80)
    return side_pts[dists >= thresh]

left_arm  = get_outermost_arm(left_points,  x_median)
right_arm = get_outermost_arm(right_points, x_median)

print(f"Left arm  (outermost 20%): {len(left_arm)} points")
print(f"Right arm (outermost 20%): {len(right_arm)} points\n")

# MUAC calculation
def calculate_muac(arm_pts, name):
    if len(arm_pts) < 3:
        print(f"❌ {name}: Not enough points")
        return None
    center    = arm_pts.mean(axis=0)
    distances = np.linalg.norm(arm_pts - center, axis=1)
    avg_r     = distances.mean()
    circ      = 2 * np.pi * avg_r
    print(f"{name} ARM:")
    print(f"  Points : {len(arm_pts)}")
    print(f"  Radius : {avg_r*100:.2f} cm")
    print(f"  MUAC   : {circ*100:.2f} cm")
    print(f"  Std    : {distances.std()*100:.2f} cm\n")
    return {'points': arm_pts, 'center': center,
            'radius': avg_r, 'muac': circ, 'distances': distances}

left_result  = calculate_muac(left_arm,  "LEFT")
right_result = calculate_muac(right_arm, "RIGHT")

# Choose arm with lower std
if left_result and right_result:
    selected      = left_result  if left_result['distances'].std()  <= right_result['distances'].std() else right_result
    selected_name = "LEFT"       if left_result['distances'].std()  <= right_result['distances'].std() else "RIGHT"
elif left_result:
    selected, selected_name = left_result,  "LEFT"
else:
    selected, selected_name = right_result, "RIGHT"

print("=" * 60)
print(f"✅ SELECTED : {selected_name} ARM")
print(f"✅ MUAC     : {selected['muac']*100:.2f} cm")
print("=" * 60)

# Visualization
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

ax1 = axes[0]
ax1.scatter(xy[:, 0],        xy[:, 1],        c='lightgray', s=1,  alpha=0.3, label='All points')
ax1.scatter(left_arm[:, 0],  left_arm[:, 1],  c='blue',      s=10, alpha=0.7, label='Left arm')
ax1.scatter(right_arm[:, 0], right_arm[:, 1], c='green',     s=10, alpha=0.7, label='Right arm')
ax1.axvline(x=x_median, color='red', ls='--', lw=2, label='Centerline')
ax1.scatter(x_median, y_median, c='red', s=200, marker='x', linewidths=3)
ax1.set_title('Arm Separation @ 40% Height\n(Outermost 20% per side)')
ax1.set_xlabel('X (m)'); ax1.set_ylabel('Y (m)')
ax1.axis('equal'); ax1.legend(); ax1.grid(True)

ax2 = axes[1]
arm_pts    = selected['points']
arm_center = selected['center']
radius     = selected['radius']
ax2.scatter(arm_pts[:, 0], arm_pts[:, 1], c='blue', s=15, alpha=0.6, label='Arm points')
circle = plt.Circle(arm_center, radius, fill=False, color='red', lw=2, label='Fitted circle')
ax2.add_patch(circle)
ax2.scatter(*arm_center, c='red', s=150, marker='x', linewidths=3, label='Center')
ax2.set_title(f'{selected_name} Arm\nMUAC = {selected["muac"]*100:.2f} cm  |  Radius = {radius*100:.2f} cm')
ax2.set_xlabel('X (m)'); ax2.set_ylabel('Y (m)')
ax2.axis('equal'); ax2.legend(); ax2.grid(True)

plt.tight_layout()
plt.savefig('muac_outermost_method.png', dpi=150)
print("\n✅ Saved: muac_outermost_method.png")
