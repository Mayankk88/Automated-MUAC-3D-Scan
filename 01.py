import open3d as o3d
import numpy as np

# ==============================
# 1. LOAD
# ==============================
pcd = o3d.io.read_point_cloud("Untitled_Scan_23_20_01 (1).ply")
print("Original:", len(pcd.points))

# ==============================
# 2. REMOVE NOISE
# ==============================
pcd, _ = pcd.remove_statistical_outlier(
    nb_neighbors=30,
    std_ratio=1.2
)

# ==============================
# 3. REMOVE FLOOR ONLY
# ==============================
plane_model, inliers = pcd.segment_plane(
    distance_threshold=0.015,
    ransac_n=3,
    num_iterations=2000
)

pcd = pcd.select_by_index(inliers, invert=True)
print("After floor removal:", len(pcd.points))

# ==============================
# 4. HEIGHT FILTER (CRUCIAL)
# ==============================
points = np.asarray(pcd.points)

z_min = np.percentile(points[:, 2], 5)
z_max = np.percentile(points[:, 2], 95)

# remove ground leftovers + ceiling noise
mask = (points[:, 2] > z_min + 0.08) & (points[:, 2] < z_max)
pcd = pcd.select_by_index(np.where(mask)[0])

print("After height filtering:", len(pcd.points))

# ==============================
# 5. CLUSTERING
# ==============================
labels = np.array(
    pcd.cluster_dbscan(
        eps=0.05,        # adjust if needed
        min_points=40
    )
)

valid = labels >= 0
unique, counts = np.unique(labels[valid], return_counts=True)

# ==============================
# 6. HUMAN = LARGEST CLUSTER
# ==============================
human_label = unique[np.argmax(counts)]

human = pcd.select_by_index(np.where(labels == human_label)[0])

# ==============================
# 7. VISUALIZE
# ==============================
human.paint_uniform_color([1, 0, 0])

# ==============================
# 8. SAVE
# ==============================
o3d.io.write_point_cloud("human_only.ply", human)

print("✅ Human separated successfully")