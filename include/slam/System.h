#pragma once
#include "Tracker.h"
#include "Frame.h"

#include <opencv2/core.hpp>
#include <opencv2/videoio.hpp>
#include <opencv2/imgproc.hpp>
#include <cstdint>
#include <fstream>
#include <string>
#include <iostream>
#include <stdexcept>
#include <vector>
#include <algorithm>
#include <limits>
#include <cmath>
#include <utility>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>

namespace slam {

	struct SystemConfig {
		Intrinsics   K;
		TrackerConfig tracker;
		bool showWindow;
		bool saveVideo;

		std::string outVideoPath = "C:/Users/Public/digital_forestry/gaussian_splat/computed_video.mp4";
		int outFourcc = cv::VideoWriter::fourcc('m', 'p', '4', 'v');
	};

	class MonoSLAM {
	public:
		explicit MonoSLAM(const SystemConfig& cfg)
			: cfg_(cfg), tracker_(cfg.K, cfg.tracker, map_) {}

		// Process a single grayscale frame with timestamp (sec)
		bool Process(const cv::Mat& gray, cv::Mat bgr, double timestamp) {
			Frame f(nextFrameId_++, timestamp, gray);
			bool ok = tracker_.Process(f);
			if (ok) lastPose_ = f.pose;
			// record every frame (reuse last good pose if failed)
			trajectory_.push_back({ timestamp, lastPose_, ok, bgr.clone()});
			return ok;
		}

		// Process a video/camera; print "Processed n/total frames" in terminal
		void RunVideo(const std::string& source, bool isCamera = false) {
			// Validate presentation flags (either-or)
			if (cfg_.showWindow && cfg_.saveVideo) {
				throw std::invalid_argument(
					"SystemConfig: Both showWindow and saveVideo are true. Set exactly one.");
			}
			if (!cfg_.showWindow && !cfg_.saveVideo) {
				std::cerr << "[MonoSLAM] Neither showWindow nor saveVideo is true. "
					"Defaulting to showWindow.\n";
			}

			cv::VideoCapture cap;
			if (isCamera) cap.open(std::stoi(source));
			else          cap.open(source);
			if (!cap.isOpened()) throw std::runtime_error("Cannot open input: " + source);

			// fresh run
			trajectory_.clear();
			nextFrameId_ = 0;

			const int64_t totalFrames = static_cast<int64_t>(cap.get(cv::CAP_PROP_FRAME_COUNT));
			const bool hasTotal = (totalFrames > 0);

			int id = 0;
			cv::Mat frame, gray;
			const double srcFps = cap.get(cv::CAP_PROP_FPS);
			const double outFps = (srcFps > 0.0) ? srcFps : 30.0;

			// Window only if requested
			const std::string kWin = "SLAM Debug (ESC=quit, I=IDs toggle, F=fit)";
			bool drawIds = false;
			bool fitToWindow = true;
			if (cfg_.showWindow) {
				cv::namedWindow(kWin, cv::WINDOW_NORMAL);
				cv::resizeWindow(kWin, 1280, 720);
			}

			// Lazy-initialized writer if saveVideo==true
			cv::VideoWriter writer;
			auto open_writer_if_needed = [&](const cv::Size& sz) {
				if (!cfg_.saveVideo || writer.isOpened()) return;
				if (sz.width <= 0 || sz.height <= 0) {
					throw std::runtime_error("Invalid frame size for VideoWriter.");
				}
				if (!writer.open(cfg_.outVideoPath, cfg_.outFourcc, outFps, sz, /*isColor=*/true)) {
					throw std::runtime_error("Cannot open VideoWriter: " + cfg_.outVideoPath);
				}
				std::cout << "[MonoSLAM] Saving to " << cfg_.outVideoPath
					<< " at " << outFps << " FPS, " << sz.width << "x" << sz.height << "\n";
			};

			while (cap.read(frame)) {
				if (frame.channels() == 3) cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
				else                        gray = frame;

				const double ts = (outFps > 0.0) ? (static_cast<double>(id) / outFps)
					: (static_cast<double>(id) / 30.0);

				(void)Process(gray, frame, ts);
				++id;

				if (id % 3 == 0) {
					SavePLY("C:/Users/Public/digital_forestry/gaussian_splat/map.ply", id);
				}

				if (hasTotal) {
					std::cout << "Processed " << id << "/" << totalFrames
						<< " frames, current points: " << map_.mappoints.size()
						<< " \r" << std::flush;
				}
				else {
					std::cout << "Processed " << id << " frames\r" << std::flush;
				}

				// Build debug visualization from tracker (BGR)
				cv::Mat vis;
				tracker_.DebugOverlay(gray, vis, /*drawIds=*/drawIds);

				// If saving: write overlay if present, else colorized grayscale
				if (cfg_.saveVideo) {
					cv::Mat out;
					if (vis.empty()) {
						cv::cvtColor(gray, out, cv::COLOR_GRAY2BGR);
					}
					else {
						out = vis;
					}
					open_writer_if_needed(out.size());
					writer.write(out);
				}

				// If showing: present the (possibly resized) visualization
				if (cfg_.showWindow) {
					if (!vis.empty()) {
						cv::Mat disp = vis;
						if (fitToWindow) {
							int W, H; CurrentImageArea(kWin, W, H);
							disp = ResizeKeepAspect(vis, W, H);
						}
						cv::imshow(kWin, disp);
					}
					else {
						// show grayscale if no overlay is available
						cv::Mat dispGray = gray;
						if (fitToWindow) {
							int W, H; CurrentImageArea(kWin, W, H);
							dispGray = ResizeKeepAspect(gray, W, H);
						}
						cv::imshow(kWin, dispGray);
					}

					int key = cv::waitKey(1) & 0xFF;
					if (key == 27) { // ESC
						break;
					}
					else if (key == 'i' || key == 'I') {
						drawIds = !drawIds;
					}
					else if (key == 'f' || key == 'F') {
						fitToWindow = !fitToWindow;
					}
				}
			}
			std::cout << std::endl;

			if (writer.isOpened()) writer.release();
			if (cfg_.showWindow) {
				cv::destroyWindow(kWin);
			}
		}


		Pose CurrentPose() const { return lastPose_; }

		// TUM trajectory (keyframes)
		void SaveTUM(const std::string& path) {
			std::ofstream ofs(path);
			ofs.setf(std::ios::fixed);
			for (auto& kv : map_.keyframes) {
				const auto& kf = kv.second;
				Eigen::Quaterniond q(ToQuat(kf.pose.R));
				const Eigen::Vector3d& t = kf.pose.t;
				ofs << kf.timestamp << " "
					<< t.x() << " " << t.y() << " " << t.z() << " "
					<< q.x() << " " << q.y() << " " << q.z() << " " << q.w() << "\n";
			}
		}

		// Map points only (finite + colored by observation count)
		// Map points + camera centers (cameras in red)
		// Map points (grayscale) + every frame's camera center (red). Optional edges between frames.
		void SavePLY(const std::string& path, bool connectEdges = true, int currentFrame = 0) const {
			struct V { float x, y, z; unsigned char r, g, b; };
			std::vector<V> verts;
			std::vector<std::pair<int, int>> edges;

			// ---- Map points (grayscale by #obs) ----
			int maxObs = 1;
			for (const auto& kv : map_.mappoints) {
				const auto& mp = kv.second;
				//if (mp.isBad) continue;
				if (mp.isBad || (currentFrame != 0 && mp.trackedFrames < std::min((int)(currentFrame * 0.6), 10))) continue;

				if (!std::isfinite(mp.pos.x()) || !std::isfinite(mp.pos.y()) || !std::isfinite(mp.pos.z())) continue;
				maxObs = std::max<int>(maxObs, (int)mp.obs.size());
			}
			for (const auto& kv : map_.mappoints) {
				const auto& mp = kv.second;
				//if (mp.isBad && mp.trackedFrames>) continue;
				if (mp.isBad || (currentFrame != 0 && mp.trackedFrames < std::min((int)(currentFrame * 0.6),10))) continue;

				const double x = mp.pos.x(), y = mp.pos.y(), z = mp.pos.z();
				if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) continue;

				unsigned char R = 255, G = 255, B = 255; // fallback white
				if (!ColorFromFrames(mp.pos, R, G, B)) {
					// Optional: fall back to obs-count grayscale if no RGB available
					// int obs = std::max<int>(1, (int)mp.obs.size());
					// unsigned char c = (unsigned char)std::round(50 + 205.0 * (obs > 1));
					// R = G = B = c;
				}

				verts.push_back({ (float)x, (float)y, (float)z, R, G, B });
			}

			// ---- Camera centers for every frame (red) ----
			const int base = (int)verts.size();
			int lastIdx = -1;
			for (size_t i = 0; i < trajectory_.size(); ++i) {
				const auto& s = trajectory_[i];
				const Eigen::Matrix3d Rt = s.pose.R.transpose();
				const Eigen::Vector3d Cw = -Rt * s.pose.t;
				if (!std::isfinite(Cw.x()) || !std::isfinite(Cw.y()) || !std::isfinite(Cw.z())) continue;

				verts.push_back({ (float)Cw.x(), (float)Cw.y(), (float)Cw.z(), 255, 0, 0 });
				int idx = (int)verts.size() - 1;

				if (connectEdges && lastIdx >= base) edges.emplace_back(lastIdx, idx);
				lastIdx = idx;
			}

			// ---- Write PLY ----
			std::ofstream ofs(path);
			ofs << "ply\nformat ascii 1.0\n";
			ofs << "element vertex " << verts.size() << "\n";
			ofs << "property float x\nproperty float y\nproperty float z\n";
			ofs << "property uchar red\nproperty uchar green\nproperty uchar blue\n";
			if (connectEdges) {
				ofs << "element edge " << edges.size() << "\n";
				ofs << "property int vertex1\nproperty int vertex2\n";
			}
			ofs << "end_header\n";
			for (const auto& v : verts) {
				ofs << v.x << " " << v.y << " " << v.z << " "
					<< (int)v.r << " " << (int)v.g << " " << (int)v.b << "\n";
			}
			if (connectEdges) {
				for (auto [a, b] : edges) ofs << a << " " << b << "\n";
			}
		}



		// Save cameras: center (red) + direction (blue).
		// mode = "motion"  -> blue = trajectory heading (C_{i+1} - C_i)
		// mode = "optical" -> blue = optical axis (camera +Z in world)
		void SaveCamerasPLYAll(const std::string& path,
			const std::string& mode = "motion") const
		{
			const size_t n = trajectory_.size();
			if (n == 0) return;

			auto bbox_diag = [](double minx, double miny, double minz,
				double maxx, double maxy, double maxz) {
					const double dx = maxx - minx, dy = maxy - miny, dz = maxz - minz;
					return std::sqrt(dx * dx + dy * dy + dz * dz);
			};

			// Compute all centers C_i in world once
			std::vector<Eigen::Vector3d> C(n);
			for (size_t i = 0; i < n; ++i) {
				const Pose& P = trajectory_[i].pose;     // Pose is world->cam: x_c = R X_w + t
				const Eigen::Matrix3d Rt = P.R.transpose();
				C[i] = -Rt * P.t;                        // camera center in world
			}

			// Choose arrow length from map bbox or camera centers bbox
			double arrow_len = 0.1;
			if (!map_.mappoints.empty()) {
				double minx = 1e300, miny = 1e300, minz = 1e300, maxx = -1e300, maxy = -1e300, maxz = -1e300;
				for (const auto& kv : map_.mappoints) {
					const auto& p = kv.second.pos;
					minx = std::min(minx, p.x()); maxx = std::max(maxx, p.x());
					miny = std::min(miny, p.y()); maxy = std::max(maxy, p.y());
					minz = std::min(minz, p.z()); maxz = std::max(maxz, p.z());
				}
				const double d = bbox_diag(minx, miny, minz, maxx, maxy, maxz);
				if (std::isfinite(d) && d > 1e-6) arrow_len = 0.02 * d;
			}
			else if (n > 1) {
				double minx = 1e300, miny = 1e300, minz = 1e300, maxx = -1e300, maxy = -1e300, maxz = -1e300;
				for (size_t i = 0; i < n; ++i) {
					minx = std::min(minx, C[i].x()); maxx = std::max(maxx, C[i].x());
					miny = std::min(miny, C[i].y()); maxy = std::max(maxy, C[i].y());
					minz = std::min(minz, C[i].z()); maxz = std::max(maxz, C[i].z());
				}
				const double d = bbox_diag(minx, miny, minz, maxx, maxy, maxz);
				if (std::isfinite(d) && d > 1e-6) arrow_len = 0.05 * d;
			}

			// 2 vertices + 1 edge per frame
			std::ofstream ofs(path);
			ofs << "ply\nformat ascii 1.0\n";
			ofs << "element vertex " << (2 * n) << "\n";
			ofs << "property float x\nproperty float y\nproperty float z\n";
			ofs << "property uchar red\nproperty uchar green\nproperty uchar blue\n";
			ofs << "element edge " << n << "\n";
			ofs << "property int vertex1\nproperty int vertex2\n";
			ofs << "end_header\n";

			// Write vertices: center (red) and direction tip (blue)
			for (size_t i = 0; i < n; ++i) {
				// center
				ofs << (float)C[i].x() << " " << (float)C[i].y() << " " << (float)C[i].z()
					<< " 255 0 0\n";

				// choose direction
				Eigen::Vector3d dir(0, 0, 1); // default
				if (mode == "optical") {
					const Pose& P = trajectory_[i].pose;
					const Eigen::Matrix3d Rt = P.R.transpose();     // cam->world
					dir = Rt * Eigen::Vector3d(0, 0, 1);              // camera +Z in world
				}
				else { // "motion"
					if (i + 1 < n)       dir = (C[i + 1] - C[i]);
					else if (i > 0)      dir = (C[i] - C[i - 1]);
					else                  dir = Eigen::Vector3d(0, 0, 1);
				}
				if (dir.norm() < 1e-12) dir = Eigen::Vector3d(0, 0, 1);
				dir.normalize();

				const Eigen::Vector3d tip = C[i] + arrow_len * dir;

				// tip (blue)
				ofs << (float)tip.x() << " " << (float)tip.y() << " " << (float)tip.z()
					<< " 0 0 255\n";
			}

			// edges: center -> tip per frame
			for (size_t i = 0; i < n; ++i) {
				const int base = (int)(2 * i);
				ofs << base << " " << base + 1 << "\n";
			}
		}



		// Combined scene: points (white) + all cameras (arrows)
		void SaveScenePLY(const std::string& path) const {
			const size_t camN = trajectory_.size();
			const size_t ptN = map_.mappoints.size();

			auto bbox_diag = [](double minx, double miny, double minz, double maxx, double maxy, double maxz) {
				const double dx = maxx - minx, dy = maxy - miny, dz = maxz - minz;
				return std::sqrt(dx * dx + dy * dy + dz * dz);
			};
			double arrow_len = 0.1;

			if (ptN > 0) {
				double minx = 1e300, miny = 1e300, minz = 1e300, maxx = -1e300, maxy = -1e300, maxz = -1e300;
				for (const auto& kv : map_.mappoints) {
					const auto& p = kv.second.pos;
					minx = std::min(minx, p.x()); maxx = std::max(maxx, p.x());
					miny = std::min(miny, p.y()); maxy = std::max(maxy, p.y());
					minz = std::min(minz, p.z()); maxz = std::max(maxz, p.z());
				}
				const double d = bbox_diag(minx, miny, minz, maxx, maxy, maxz);
				if (std::isfinite(d) && d > 1e-6) arrow_len = 0.02 * d;
			}
			else if (camN > 1) {
				double minx = 1e300, miny = 1e300, minz = 1e300, maxx = -1e300, maxy = -1e300, maxz = -1e300;
				for (const auto& s : trajectory_) {
					const Eigen::Matrix3d Rt = s.pose.R.transpose();
					const Eigen::Vector3d C = -Rt * s.pose.t;
					minx = std::min(minx, C.x()); maxx = std::max(maxx, C.x());
					miny = std::min(miny, C.y()); maxy = std::max(maxy, C.y());
					minz = std::min(minz, C.z()); maxz = std::max(maxz, C.z());
				}
				const double d = bbox_diag(minx, miny, minz, maxx, maxy, maxz);
				if (std::isfinite(d) && d > 1e-6) arrow_len = 0.05 * d;
			}

			std::ofstream ofs(path);
			ofs << "ply\nformat ascii 1.0\n";
			ofs << "element vertex " << (ptN + 2 * camN) << "\n";
			ofs << "property float x\nproperty float y\nproperty float z\n";
			ofs << "property uchar red\nproperty uchar green\nproperty uchar blue\n";
			ofs << "element edge " << camN << "\n";
			ofs << "property int vertex1\nproperty int vertex2\n";
			ofs << "end_header\n";

			// map points (white)
			for (const auto& kv : map_.mappoints) {
				const auto& p = kv.second.pos;
				ofs << (float)p.x() << " " << (float)p.y() << " " << (float)p.z() << " 255 255 255\n";
			}

			// cameras
			const size_t base = ptN;
			for (size_t i = 0; i < camN; ++i) {
				const Pose& P = trajectory_[i].pose;
				const Eigen::Matrix3d Rt = P.R.transpose();
				const Eigen::Vector3d C = -Rt * P.t;
				Eigen::Vector3d f = Rt * Eigen::Vector3d(0, 0, 1);
				if (f.norm() < 1e-12) f = Eigen::Vector3d(0, 0, 1);
				const Eigen::Vector3d tip = C + arrow_len * f.normalized();

				ofs << (float)C.x() << " " << (float)C.y() << " " << (float)C.z() << " 255 0 0\n";
				ofs << (float)tip.x() << " " << (float)tip.y() << " " << (float)tip.z() << " 0 255 0\n";
			}
			for (size_t i = 0; i < camN; ++i) ofs << (base + 2 * i) << " " << (base + 2 * i + 1) << "\n";
		}

		Map& GetMap() { return map_; }


		inline cv::Mat ResizeKeepAspect(const cv::Mat& src, int maxW, int maxH) {
			if (src.empty()) return src;
			const double sx = (double)maxW / std::max(1, src.cols);
			const double sy = (double)maxH / std::max(1, src.rows);
			const double s = std::min(sx, sy);
			if (s >= 1.0) return src; // already fits

			cv::Mat dst;
			cv::resize(src, dst, cv::Size((int)std::round(src.cols * s),
				(int)std::round(src.rows * s)),
				0, 0, cv::INTER_AREA);
			return dst;
		}

		inline void CurrentImageArea(const std::string& win, int& w, int& h) {
			// Defaults if we can’t query window image rect:
			w = 1280; h = 720;
#if (CV_VERSION_MAJOR >= 4)
			try {
				cv::Rect r = cv::getWindowImageRect(win);
				if (r.width > 0 && r.height > 0) { w = r.width; h = r.height; }
			}
			catch (...) {
				// keep defaults
			}
#endif
		}


	private:
		struct TrajSample { double t; Pose pose; bool valid; cv::Mat bgr; };

		SystemConfig cfg_;
		Map          map_;
		Tracker      tracker_;
		Pose         lastPose_;
		int          nextFrameId_{ 0 };

		std::vector<TrajSample> trajectory_; // one per processed frame



		// Project a world point with Pose (world->cam) and intrinsics K into pixel coords.
		// Returns false if behind camera or not finite.
		inline bool ProjectToPixel(const Pose& P, const Intrinsics& K,
			const Eigen::Vector3d& Xw, float& u, float& v) const {
			// x_c = R * X_w + t
			Eigen::Vector3d Xc = P.R * Xw + P.t;
			const double Z = Xc.z();
			if (!std::isfinite(Z) || Z <= 0) return false;
			const double x = Xc.x() / Z;
			const double y = Xc.y() / Z;
			u = static_cast<float>(K.fx * x + K.cx);
			v = static_cast<float>(K.fy * y + K.cy);
			return std::isfinite(u) && std::isfinite(v);
		}

		// Bilinear sample from a BGR image at float (u,v). Returns false if out of bounds.
		inline bool BilinearBGR(const cv::Mat& img, float u, float v, cv::Vec3b& bgr) const {
			if (img.empty() || img.type() != CV_8UC3) return false;

			const int w = img.cols, h = img.rows;
			if (u < 0.f || v < 0.f || u >= w - 1.f || v >= h - 1.f) return false;

			int x = static_cast<int>(std::floor(u));
			int y = static_cast<int>(std::floor(v));
			float a = u - x;
			float b = v - y;

			const cv::Vec3b& p00 = img.at<cv::Vec3b>(y, x);
			const cv::Vec3b& p10 = img.at<cv::Vec3b>(y, x + 1);
			const cv::Vec3b& p01 = img.at<cv::Vec3b>(y + 1, x);
			const cv::Vec3b& p11 = img.at<cv::Vec3b>(y + 1, x + 1);

			cv::Vec3f c =
				(1.f - a) * (1.f - b) * cv::Vec3f(p00) +
				a * (1.f - b) * cv::Vec3f(p10) +
				(1.f - a) * b * cv::Vec3f(p01) +
				a * b * cv::Vec3f(p11);

			// Clamp + convert back
			bgr = cv::Vec3b(
				(uchar)std::max(0.f, std::min(255.f, c[0])),
				(uchar)std::max(0.f, std::min(255.f, c[1])),
				(uchar)std::max(0.f, std::min(255.f, c[2]))
			);
			return true;
		}

		// Try to fetch an RGB for a 3D point by projecting into any stored RGB frame.
		// Strategy: scan recent frames first; return the first valid in-bounds color.
		// If none found, return false.
		inline bool ColorFromFrames(const Eigen::Vector3d& Xw, unsigned char& R,
			unsigned char& G, unsigned char& B) const {
			if (trajectory_.empty()) return false;

			// Iterate from last to first (recent frames more likely to see the point)
			for (int i = (int)trajectory_.size() - 1; i >= 0; --i) {
				const auto& s = trajectory_[i];
				if (s.bgr.empty()) continue;

				float u, v;
				if (!ProjectToPixel(s.pose, cfg_.K, Xw, u, v)) continue;

				cv::Vec3b bgr;
				if (!BilinearBGR(s.bgr, u, v, bgr)) continue;

				// OpenCV is BGR, PLY expects RGB
				B = bgr[0];
				G = bgr[1];
				R = bgr[2];
				return true;
			}
			return false;
		}

		



	};

} // namespace slam
