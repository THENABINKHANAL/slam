#pragma once
#include "Types.h"
#include <opencv2/features2d.hpp>
#include <opencv2/imgproc.hpp>


namespace slam {


	struct Frame {
		int id{ -1 };
		double timestamp{ 0.0 };
		cv::Mat imgGray; // grayscale
		std::vector<cv::KeyPoint> kps; // detected keypoints
		cv::Mat desc; // descriptors (ORB)


		Pose pose; // T_cw (world -> camera)


		Frame() = default;
		Frame(int _id, double ts, const cv::Mat& gray) : id(_id), timestamp(ts) { gray.copyTo(imgGray); }
	};


} // namespace slam