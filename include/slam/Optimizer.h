#pragma once
#include "Map.h"
#include "Triangulation.h"

#include <unordered_map>
#include <tuple>
#include <vector>
#include <algorithm>

#define SLAM_WITH_CERES

#if defined(GAUSSIAN_SPLAT_WITH_CERES) || defined(SLAM_WITH_CERES)
#define GS_WITH_CERES 1
#include <ceres/ceres.h>
#include <ceres/rotation.h>
#include <ceres/solver.h> 
#else
#define GS_WITH_CERES 0
#endif

namespace slam {

    class Optimizer {
    public:
#if GS_WITH_CERES
        struct ReprojError {
            ReprojError(const Eigen::Vector2d& z, const Intrinsics& K)
                : z_(z), fx(K.fx), fy(K.fy), cx(K.cx), cy(K.cy) {}

            template<typename T>
            bool operator()(const T* const angle_axis,
                const T* const t,
                const T* const X,
                T* residuals) const {
                T p[3];
                ceres::AngleAxisRotatePoint(angle_axis, X, p);
                p[0] += t[0]; p[1] += t[1]; p[2] += t[2];

                // Project
                const T u = T(fx) * p[0] / p[2] + T(cx);
                const T v = T(fy) * p[1] / p[2] + T(cy);

                residuals[0] = u - T(z_(0));
                residuals[1] = v - T(z_(1));
                return true;
            }

            static ceres::CostFunction* Create(const Eigen::Vector2d& z, const Intrinsics& K) {
                // Fixed: Template parameters order matches operator() signature
                return (new ceres::AutoDiffCostFunction<ReprojError, 2, 3, 3, 3>(
                    new ReprojError(z, K)));
            }

            Eigen::Vector2d z_;
            double fx, fy, cx, cy;
        };

        // === NEW: fast per-frame motion-only BA (pose-only refinement) ===
        // Refines pose (R,t) against given 3D-2D correspondences using a robust loss.
        static void MotionOnlyBA(Pose& pose,
            const Intrinsics& K,
            const std::vector<Eigen::Vector3d>& Xw,
            const std::vector<cv::Point2f>& uv)
        {
            if (Xw.size() < 8 || Xw.size() != uv.size()) return;

            // Pose as angle-axis + translation in T_cw
            Eigen::AngleAxisd aa_init(pose.R);
            double rvec[3] = {
                aa_init.axis()(0) * aa_init.angle(),
                aa_init.axis()(1) * aa_init.angle(),
                aa_init.axis()(2) * aa_init.angle()
            };
            double tvec[3] = { pose.t(0), pose.t(1), pose.t(2) };

            ceres::Problem problem;

            // Keep points constant (structure fixed) – true motion-only BA
            std::vector<std::array<double, 3>> Xparams;
            Xparams.reserve(Xw.size());
            for (size_t i = 0; i < Xw.size(); ++i) {
                Xparams.push_back({ Xw[i].x(), Xw[i].y(), Xw[i].z() });
                ceres::CostFunction* cost =
                    ReprojError::Create(Eigen::Vector2d(uv[i].x, uv[i].y), K);
                // Robust loss (pixels)
                ceres::LossFunction* loss = new ceres::HuberLoss(1.0);
                problem.AddResidualBlock(cost, loss, rvec, tvec, Xparams.back().data());
                problem.SetParameterBlockConstant(Xparams.back().data());
            }

            // Optionally, add a small prior on translation to avoid huge jumps if very few points
            // (disabled by default)

            ceres::Solver::Options opts;
            opts.linear_solver_type = ceres::LinearSolverType::DENSE_QR;
            opts.trust_region_strategy_type = ceres::LEVENBERG_MARQUARDT;
            opts.max_num_iterations = 20;
            opts.function_tolerance = 1e-6;
            opts.gradient_tolerance = 1e-8;
            opts.parameter_tolerance = 1e-8;
            // opts.num_threads = 8; // set if you want

            ceres::Solver::Summary summary;
            ceres::Solve(opts, &problem, &summary);
            // std::cout << "[MotionOnlyBA] " << summary.BriefReport() << std::endl;

            // Write back to pose
            const double angle = std::sqrt(rvec[0] * rvec[0] + rvec[1] * rvec[1] + rvec[2] * rvec[2]);
            Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
            if (angle > 1e-12) {
                Eigen::Vector3d axis(rvec[0] / angle, rvec[1] / angle, rvec[2] / angle);
                R = Eigen::AngleAxisd(angle, axis).toRotationMatrix();
            }
            pose.R = R;
            pose.t = Eigen::Vector3d(tvec[0], tvec[1], tvec[2]);
        }
#endif // GS_WITH_CERES

        static void LocalBundleAdjustment(Map& map,
            const Intrinsics& K,
            int lastKFid,
            int windowSize = 5)
        {
#if GS_WITH_CERES
            // 1) Collect a sliding window of keyframes: lastKFid, lastKFid-1, ...
            std::vector<int> kfIds;
            kfIds.reserve(windowSize);
            for (int k = lastKFid; k >= 0 && static_cast<int>(kfIds.size()) < windowSize; --k) {
                if (map.keyframes.count(k)) kfIds.push_back(k);
            }
            if (kfIds.size() < 2) return;

            // 2) Pose parameterization (angle-axis + translation) per KF in window
            struct PoseParam { double aa[3]; double t[3]; };
            std::unordered_map<int, PoseParam> poseParams;
            poseParams.reserve(kfIds.size());

            for (int id : kfIds) {
                const auto& pose = map.keyframes[id].pose;
                Eigen::AngleAxisd aa(pose.R);
                PoseParam pp{};
                const Eigen::Vector3d axis = aa.axis();
                const double angle = aa.angle();
                pp.aa[0] = axis(0) * angle;
                pp.aa[1] = axis(1) * angle;
                pp.aa[2] = axis(2) * angle;
                pp.t[0] = pose.t(0);
                pp.t[1] = pose.t(1);
                pp.t[2] = pose.t(2);
                poseParams.emplace(id, pp);
            }

            // 3) Gather points seen by those keyframes + their observations
            std::unordered_map<int, Eigen::Vector3d> pointParams;        // mpId -> X
            std::vector<std::tuple<int, int, Eigen::Vector2d>> observations; // (kfId, mpId, uv)

            for (auto& kv : map.mappoints) {
                const int mpId = kv.first;
                const MapPoint& mp = kv.second;
                if (mp.isBad) continue;

                bool used = false;
                for (const auto& o : mp.obs) {
                    if (std::find(kfIds.begin(), kfIds.end(), o.keyframeId) != kfIds.end()) {
                        observations.emplace_back(o.keyframeId, mpId, Eigen::Vector2d(o.uv.x, o.uv.y));
                        used = true;
                    }
                }
                if (used) pointParams.emplace(mpId, mp.pos);
            }

            if (pointParams.empty() || observations.size() < 20) return;

            // 4) Build the Ceres problem
            ceres::Problem problem;

            // Add pose parameter blocks
            for (auto& pp : poseParams) {
                problem.AddParameterBlock(pp.second.aa, 3);
                problem.AddParameterBlock(pp.second.t, 3);
            }

            // Fix the oldest pose in the window to fix gauge freedom
            const int fixedId = kfIds.back(); // last element is the oldest (since we pushed descending)
            problem.SetParameterBlockConstant(poseParams[fixedId].aa);
            problem.SetParameterBlockConstant(poseParams[fixedId].t);

            // Add 3D point parameter blocks
            for (auto& p : pointParams) {
                problem.AddParameterBlock(p.second.data(), 3);
            }

            // Residuals with robust loss
            for (const auto& obs : observations) {
                int kfId, mpId; Eigen::Vector2d uv;
                std::tie(kfId, mpId, uv) = obs;

                ceres::CostFunction* cost = ReprojError::Create(uv, K);
                ceres::LossFunction* loss = new ceres::HuberLoss(1.0);

                problem.AddResidualBlock(
                    cost, loss,
                    poseParams[kfId].aa,
                    poseParams[kfId].t,
                    pointParams[mpId].data()
                );
            }

            // 5) Solve
            ceres::Solver::Options opts;
            opts.linear_solver_type = ceres::SPARSE_SCHUR;
            opts.trust_region_strategy_type = ceres::LEVENBERG_MARQUARDT;
            opts.max_num_iterations = 15;
            opts.num_threads = 8;

            ceres::Solver::Summary summary;
            ceres::Solve(opts, &problem, &summary);
            // std::cout << summary.BriefReport() << std::endl;

            // 6) Write back to map
            for (const auto& kv : poseParams) {
                const int id = kv.first;
                const auto& pp = kv.second;

                Eigen::Vector3d aa(pp.aa[0], pp.aa[1], pp.aa[2]);
                const double angle = aa.norm();
                Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
                if (angle > 1e-12) {
                    Eigen::Vector3d axis = aa / angle;
                    R = Eigen::AngleAxisd(angle, axis).toRotationMatrix();
                }
                map.keyframes[id].pose.R = R;
                map.keyframes[id].pose.t = Eigen::Vector3d(pp.t[0], pp.t[1], pp.t[2]);
            }
            for (const auto& kv : pointParams) {
                map.mappoints[kv.first].pos = kv.second;
            }
#else
            // No-op if Ceres isn't enabled
            (void)map; (void)K; (void)lastKFid; (void)windowSize;
#endif
        }
    };

} // namespace slam