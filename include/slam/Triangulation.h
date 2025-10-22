#pragma once
#include "Types.h"
#include <opencv2/calib3d.hpp>


namespace slam {


	inline bool Triangulate(const cv::Mat& P1, const cv::Mat& P2,
		const std::vector<cv::Point2f>& x1,
		const std::vector<cv::Point2f>& x2,
		std::vector<Eigen::Vector3d>& Xw)
	{
		if (x1.size() < 2 || x1.size() != x2.size()) return false;
		cv::Mat X4; cv::triangulatePoints(P1, P2, x1, x2, X4);
		Xw.clear(); Xw.reserve(X4.cols);
		for (int i = 0; i < X4.cols; ++i) {
			cv::Mat c = X4.col(i);
			double w = c.at<float>(3);
			if (std::abs(w) < 1e-8) continue;
			c /= w;
			Xw.emplace_back(c.at<float>(0), c.at<float>(1), c.at<float>(2));
		}
		return !Xw.empty();
	}


	inline double ReprojError(const Eigen::Vector3d& Xw, const Pose& pose, const Intrinsics& K, const cv::Point2f& uv) {
		Eigen::Vector3d Xc = pose.R * Xw + pose.t;
		if (Xc.z() <= 1e-6) return 1e9;
		double u = K.fx * Xc.x() / Xc.z() + K.cx;
		double v = K.fy * Xc.y() / Xc.z() + K.cy;
		double du = u - uv.x; double dv = v - uv.y;
		return std::sqrt(du * du + dv * dv);
	}


} // namespace slam