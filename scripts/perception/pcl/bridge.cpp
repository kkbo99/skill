#include <algorithm>
#include <cmath>
#include <limits>
#include <pcl/features/boundary.h>
#include <pcl/features/normal_3d.h>
#include <pcl/segmentation/sac_segmentation.h>

using Point = pcl::PointXYZ;
using Cloud = pcl::PointCloud<Point>;
using Normals = pcl::PointCloud<pcl::Normal>;

static_assert(PCL_MAJOR_VERSION == 1 && PCL_MINOR_VERSION == 15 && PCL_REVISION_VERSION == 1);
extern "C" int dex_pose_pcl_abi() { return 1; }

// Buffers belong to the caller. Coefficients have capacity 7, indices capacity n.
extern "C" int dex_pose_pcl_fit(const float* xyz, int n, int kind, double tolerance,
                                float* coefficients, int* ncoeff, int* indices) {
    try {
        const auto cloud = pcl::make_shared<Cloud>();
        cloud->reserve(n);
        for (int i = 0; i < n; ++i)
            cloud->emplace_back(xyz[3LL*i], xyz[3LL*i+1], xyz[3LL*i+2]);

        auto normals = pcl::make_shared<Normals>();
        if (kind == 2 || kind == 3) {
            pcl::NormalEstimation<Point, pcl::Normal> estimator;
            estimator.setInputCloud(cloud);
            estimator.setKSearch(std::min(n, 16));
            estimator.compute(*normals);
        }
        *ncoeff = 0;
        if (kind == 3) {
            pcl::BoundaryEstimation<Point, pcl::Normal, pcl::Boundary> estimator;
            estimator.setInputCloud(cloud);
            estimator.setInputNormals(normals);
            estimator.setRadiusSearch(tolerance);
            pcl::PointCloud<pcl::Boundary> boundary;
            estimator.compute(boundary);
            int count = 0;
            for (int i = 0; i < n; ++i)
                if (pcl::isFinite((*normals)[i]) && boundary[i].boundary_point == 1)
                    indices[count++] = i;
            return count;
        }

        pcl::SACSegmentation<Point> plain;
        pcl::SACSegmentationFromNormals<Point, pcl::Normal> cylinder;
        pcl::SACSegmentation<Point>& segment = kind == 2 ? cylinder : plain;
        if (kind == 2) {
            cylinder.setInputNormals(normals);
            // Normals generate hypotheses. Score support in metres only.
            cylinder.setNormalDistanceWeight(0.0);
        }
        segment.setInputCloud(cloud);
        segment.setMethodType(pcl::SAC_RANSAC);
        segment.setModelType(kind == 0 ? pcl::SACMODEL_LINE :
                             kind == 1 ? pcl::SACMODEL_CIRCLE3D : pcl::SACMODEL_CYLINDER);
        segment.setMaxIterations(400);
        segment.setDistanceThreshold(tolerance);
        segment.setOptimizeCoefficients(true);
        pcl::PointIndices inliers;
        pcl::ModelCoefficients model;
        segment.segment(inliers, model);
        if (model.values.size() > 7 || inliers.indices.size() > cloud->size())
            return -1;
        if (!std::all_of(model.values.begin(), model.values.end(),
                         [](float value){ return std::isfinite(value); }))
            return 0;
        *ncoeff = static_cast<int>(model.values.size());
        std::copy(model.values.begin(), model.values.end(), coefficients);
        std::copy(inliers.indices.begin(), inliers.indices.end(), indices);
        return static_cast<int>(inliers.indices.size());
    } catch (...) {
        return -1;
    }
}
