#pragma once
#include "Types.h"
#include <opencv2/core.hpp>


namespace slam {


	struct Observation { int keyframeId; cv::Point2f uv; };


	struct MapPoint {
		int id{ -1 };
		Eigen::Vector3d pos = Eigen::Vector3d::Zero();
		cv::Mat desc; // representative descriptor (e.g., first or median)
		std::vector<Observation> obs; // observations in keyframes
		bool isBad{ false };

		int  trackedFrames = 0;   // how many frames this MP was successfully tracked
		int  lastSeenFrameId = -1;
	};


} // namespace slam