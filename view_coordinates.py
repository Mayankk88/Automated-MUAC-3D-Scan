import open3d as o3d
import numpy as np

# Load the human point cloud
pcd = o3d.io.read_point_cloud("human_only.ply")
points = np.asarray(pcd.points)

print(f"Total points: {len(points)}")
print(f"\nFirst 20 coordinates (x, y, z):")
print("=" * 50)
for i in range(min(20, len(points))):
    x, y, z = points[i]
    print(f"Point {i+1}: x={x:.6f}, y={y:.6f}, z={z:.6f}")

print(f"\n{'=' * 50}")
print(f"Statistics:")
print(f"X range: {points[:, 0].min():.6f} to {points[:, 0].max():.6f}")
print(f"Y range: {points[:, 1].min():.6f} to {points[:, 1].max():.6f}")
print(f"Z range: {points[:, 2].min():.6f} to {points[:, 2].max():.6f}")

# Save to text file
np.savetxt("human_coordinates.txt", points, fmt='%.6f', header='X Y Z', comments='')
print(f"\n✅ All coordinates saved to 'human_coordinates.txt'")
