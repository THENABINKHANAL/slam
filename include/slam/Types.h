#pragma once
#include <opencv2/core.hpp>
#include <Eigen/Core>
#include <Eigen/Geometry>
#include <vector>
#include <memory>
#include <string>


namespace slam {

	struct Intrinsics {
		double fx{ 718.856 }, fy{ 718.856 }, cx{ 607.193 }, cy{ 185.216 };
		cv::Mat Kcv() const {
			return (cv::Mat_<double>(3, 3) << fx, 0, cx, 0, fy, cy, 0, 0, 1);
		}
		Eigen::Matrix3d Keig() const {
			Eigen::Matrix3d K; K << fx, 0, cx, 0, fy, cy, 0, 0, 1; return K;
		}
        // --- Distortion as a sane CV_64F row vector ---
        // Guarantees shape 1xN (N in {4,5,8}) and CV_64F.
        // If empty, returns 1x5 zeros (k1,k2,p1,p2,k3).
        cv::Mat Dcv(int wantN = 5) const {
            // Clamp wanted size to allowed set
            int N = (wantN == 4 || wantN == 5 || wantN == 8) ? wantN : 5;

            if (distCoeffs.empty()) {
                return cv::Mat::zeros(1, N, CV_64F);
            }

            cv::Mat D64;
            distCoeffs.convertTo(D64, CV_64F);
            D64 = D64.reshape(1, 1); // force a single row

            // Current number of supplied coeffs
            int M = static_cast<int>(D64.total());

            // Accept common sizes; pad or truncate to requested N
            if (M == N) {
                return D64; // already correct
            }

            cv::Mat Dout(1, N, CV_64F, cv::Scalar(0));
            // Copy as much as available (truncate if larger)
            std::memcpy(Dout.ptr<double>(0),
                D64.ptr<double>(0),
                sizeof(double) * std::min(M, N));
            return Dout;
        }

        // Convenience: set Brown–Conrady coefficients
        // (k1,k2,p1,p2[,k3[,k4,k5,k6]])
        void setBrown(const std::vector<double>& d) {
            if (d.empty()) { distCoeffs.release(); return; }
            cv::Mat tmp(1, static_cast<int>(d.size()), CV_64F);
            std::memcpy(tmp.ptr<double>(0), d.data(), sizeof(double) * d.size());
            distCoeffs = tmp;
        }

        // Scale intrinsics when you resize frames from (W0,H0) -> (W,H)
        // Call ONCE per stream if size is constant.
        void scaleForImageSize(int W0, int H0, int W, int H) {
            const double sx = static_cast<double>(W) / static_cast<double>(W0);
            const double sy = static_cast<double>(H) / static_cast<double>(H0);
            fx *= sx;  fy *= sy;
            cx *= sx;  cy *= sy;
            // Distortion stays the same; it's defined in normalized camera coords.
        }

        // Quick factory helpers if you want (example values for TUM RGB color cams):
        static Intrinsics TUM_Fr1() {
            Intrinsics K;
            K.fx = 517.3;  K.fy = 516.5;  K.cx = 318.6;  K.cy = 255.3;
            // If you have the exact D, set it here; otherwise leave zero:
            // K.setBrown({k1,k2,p1,p2,k3});
            return K;
        }
        static Intrinsics TUM_Fr2() {
            Intrinsics K;
            K.fx = 520.9;  K.fy = 521.0;  K.cx = 325.1;  K.cy = 249.7;
            return K;
        }
		cv::Mat distCoeffs;
	};


	struct Pose {
		// Rotation R (world->cam) and translation t (world->cam)
		// We keep SE3 as rotation matrix + translation vector.
		Eigen::Matrix3d R = Eigen::Matrix3d::Identity();
		Eigen::Vector3d t = Eigen::Vector3d::Zero();


		Eigen::Matrix4d Tcw() const {
			Eigen::Matrix4d T = Eigen::Matrix4d::Identity();
			T.block<3, 3>(0, 0) = R; T.block<3, 1>(0, 3) = t; return T;
		}
		Eigen::Matrix4d Twc() const {
			Eigen::Matrix4d T = Eigen::Matrix4d::Identity();
			T.block<3, 3>(0, 0) = R.transpose();
			T.block<3, 1>(0, 3) = -R.transpose() * t; return T;
		}
	};


	// Utility conversions
	inline Eigen::Quaterniond ToQuat(const Eigen::Matrix3d& R) { return Eigen::Quaterniond(R); }
	inline cv::Mat EigToCv(const Eigen::Matrix3d& M) { cv::Mat C(3, 3, CV_64F); for (int r = 0; r < 3; ++r) for (int c = 0; c < 3; ++c) C.at<double>(r, c) = M(r, c); return C; }
	inline cv::Mat EigToCv(const Eigen::Vector3d& v) { cv::Mat C(3, 1, CV_64F); for (int i = 0; i < 3; ++i) C.at<double>(i) = v(i); return C; }
	inline Eigen::Matrix3d CvToEig33(const cv::Mat& M) { Eigen::Matrix3d E; for (int r = 0; r < 3; ++r) for (int c = 0; c < 3; ++c) E(r, c) = M.at<double>(r, c); return E; }
	inline Eigen::Vector3d CvToEig3(const cv::Mat& v) { Eigen::Vector3d E; for (int i = 0; i < 3; ++i) E(i) = v.at<double>(i); return E; }


} // namespace slam