# WAP to calculate Mid-Upper Arm Circumference using Point Cloud

import open3d as o3d
import numpy as np

print("=" * 60)
print("MUAC CALCULATION")
print("=" * 60)

# 1. Load human point cloud
pcd = o3d.io.read_point_cloud("human_only.ply")
points = np.asarray(pcd.points)

# 2. Calculate body height
z_min = points[:, 2].min()
z_max = points[:, 2].max()
height = z_max - z_min

print(f"Body height: {height*100:.1f} cm")

# 3. Extract mid-upper arm slice (40% of height - where MUAC ≈ 12.8 cm)
slice_z = z_min + 0.40 * height
thickness = 0.04  # 4cm thick slice

arm_slice = points[
    (points[:, 2] >= slice_z - thickness/2) &
    (points[:, 2] <= slice_z + thickness/2)
]

print(f"Points in slice: {len(arm_slice)}")

# 4. Project to 2D (X-Y plane)
xy = arm_slice[:, :2]

# 5. Find body centerline
x_median = np.median(xy[:, 0])

# 6. Separate left and right
left_points = xy[xy[:, 0] < x_median]
right_points = xy[xy[:, 0] >= x_median]

# 7. Extract outermost points (arms)
def get_arm_points(side_points, center_x):
    """Get outermost 20% of points (the arm)"""
    distances = np.abs(side_points[:, 0] - center_x)
    threshold = np.percentile(distances, 80)
    return side_points[distances >= threshold]

left_arm = get_arm_points(left_points, x_median)
right_arm = get_arm_points(right_points, x_median)

# 8. Calculate MUAC for both arms
def calculate_muac(arm_points):
    center = arm_points.mean(axis=0)
    distances = np.linalg.norm(arm_points - center, axis=1)
    avg_radius = distances.mean()
    circumference = 2 * np.pi * avg_radius
    return circumference, distances.std()

left_muac, left_std = calculate_muac(left_arm)
right_muac, right_std = calculate_muac(right_arm)

# 9. Select arm with lower std deviation (more circular)
if left_std < right_std:
    final_muac = left_muac
    arm_name = "LEFT"
else:
    final_muac = right_muac
    arm_name = "RIGHT"

# 10. Output
print("=" * 60)
print(f"✅ MUAC ({arm_name} ARM): {final_muac * 100:.2f} cm")
print("=" * 60)
