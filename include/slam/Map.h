#pragma once
#include "Keyframe.h"
#include "MapPoint.h"
#include <unordered_map>


namespace slam {

	struct RelPoseEdge {
		int fromId;              // frame or keyframe id of "previous" view
		int toId;                // frame or keyframe id of "current"  view
		bool isKeyframeEdge;     // true if both ends are KFs (e.g., init and KF insert)
		Eigen::Matrix3d R;       // rotation from 'from' -> 'to'
		Eigen::Vector3d t_dir;   // unit translation direction (scale-free)
		int inliers = 0;         // number of E-RANSAC inliers supporting this edge
		double reprojThresh = 0; // px threshold used for E-RANSAC (for reference)
	};


	class Map {
	public:
		int nextKFid{ 0 };
		int nextMPid{ 0 };


		std::unordered_map<int, Keyframe> keyframes; // id -> KF
		std::unordered_map<int, MapPoint> mappoints; // id -> MP
		std::vector<RelPoseEdge> rel_edges;


		int AddKeyframe(const Keyframe& kf) {
			Keyframe copy = kf; copy.id = nextKFid; keyframes[nextKFid] = copy; return nextKFid++;
		}
		int AddMapPoint(const MapPoint& mp) {
			MapPoint copy = mp; copy.id = nextMPid; mappoints[nextMPid] = copy; return nextMPid++;
		}
		Keyframe* GetKeyframe(int id) { auto it = keyframes.find(id); return (it == keyframes.end()) ? nullptr : &it->second; }
		MapPoint* GetMapPoint(int id) { auto it = mappoints.find(id); return (it == mappoints.end()) ? nullptr : &it->second; }
	};


} // namespace slam