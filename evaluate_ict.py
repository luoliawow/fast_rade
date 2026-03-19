import open3d as o3d
from matplotlib import pyplot as plt
import numpy as np
import os
from argparse import ArgumentParser

def registrate(source, target):
    voxel = 0.1
    source = source.voxel_down_sample(voxel)
    target = target.voxel_down_sample(voxel)
    source.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(voxel*2, 30))
    target.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(voxel*2, 30))

    threshold = 3 * voxel          # 最大对应距离（类似 CC 的 RMS 收敛门限）
    trans_init = np.eye(4)         # 如果已粗配，放粗配结果矩阵

    # 选择 Point-to-Plane（最常用，收敛快）
    icp_p2plane = o3d.pipelines.registration.registration_icp(
            source, target, threshold, trans_init,
            o3d.pipelines.registration.TransformationEstimationPointToPlane(),
            o3d.pipelines.registration.ICPConvergenceCriteria(
                relative_fitness=1e-6,
                relative_rmse=1e-6,
                max_iteration=100))
    print("Fine registration done!")
    print("RMS:", icp_p2plane.inlier_rmse)
    print("Fitness:", icp_p2plane.fitness)
    print("final TF:\n", icp_p2plane.transformation)
    return icp_p2plane.transformation, icp_p2plane

if __name__ == "__main__":
    parser = ArgumentParser(description="Evaluate mesh with ICT")
    parser.add_argument("--gt_path", type=str, required=True, help="Path to ground truth point cloud (.ply)")
    parser.add_argument("--pred_path", type=str, required=True, help="Path to predicted mesh/point cloud (.ply)")
    parser.add_argument("--fscore_radius", type=float, default=0.08, help="Radius for F-score calculation")
    args = parser.parse_args()

    # Load point clouds
    gt = o3d.io.read_point_cloud(args.gt_path)
    mesh = o3d.io.read_point_cloud(args.pred_path)

    # Registration
    T_reg, icp_result = registrate(mesh, gt)
    mesh.transform(T_reg)

    # Compute metrics
    distance = mesh.compute_point_cloud_distance(gt)
    distance = np.asarray(distance)
    error1 = np.mean(distance)
    precision = np.sum(distance < args.fscore_radius) / len(distance)
    distance_2 = gt.compute_point_cloud_distance(mesh)
    distance_2 = np.asarray(distance_2)
    error2 = np.mean(distance_2)
    recall = np.sum(distance_2 < args.fscore_radius) / len(distance_2)
    fscore = 2 * (precision * recall) / (precision + recall)
    chamfer_distance = (error1 + error2)
    print(f"RMS: {icp_result.inlier_rmse:.4f}")
    print(f"Precision: {precision:.4f}, Recall: {recall:.4f}, F-score: {fscore:.4f}, Chamfer Distance: {chamfer_distance:.4f}")
    print(f"Mean Distance (P->GT): {error1:.4f}, Mean Distance (GT->P): {error2:.4f}")