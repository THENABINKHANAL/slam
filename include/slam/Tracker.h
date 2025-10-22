#pragma once

#include "Feature.h"
#include "Optimizer.h"
#include "Map.h"
#include "Triangulation.h"

#include <opencv2/video/tracking.hpp>
#include <opencv2/calib3d.hpp>

#include <deque>
#include <vector>
#include <algorithm>
#include <unordered_set>
#include <numeric>          // iota
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <cmath>
#include <filesystem>



#define NOMINMAX
//#define SLAM_USE_ONNX


#ifdef SLAM_USE_ONNX
#define ORT_API_MANUAL_INIT
#include <onnxruntime_cxx_api.h>
#endif

#ifndef __cpp_lib_clamp
namespace std {
    template <class T>
    constexpr const T& clamp(const T& v, const T& lo, const T& hi) {
        return (v < lo) ? lo : (hi < v) ? hi : v;
    }
}
#endif

const float M_PI = 3.14159265f;

namespace slam {

    // ========================= Depth mask helper (ONNX or stub) =========================
#ifdef SLAM_USE_ONNX
    class DepthMaskONNX {
    public:

        bool ensure_ort_initialized() {
            const OrtApiBase* base = OrtGetApiBase();
            if (!base) { std::cerr << "OrtGetApiBase() returned null (DLL not found?)\n"; return false; }

            // Try the headers' default first:
            const OrtApi* api = nullptr;
            try {
                api = base->GetApi(ORT_API_VERSION);  // ORT_API_VERSION comes from headers
            }
            catch (...) { api = nullptr; }

            if (!api) {
                // Fallback for older DLLs: probe downwards a bit (only if you accept reduced API)
                // *** If this succeeds, you must only use calls available in that older API. ***
                for (int v = 17; v >= 10 && !api; --v) {  // example scan range
                    try { api = base->GetApi(v); }
                    catch (...) { api = nullptr; }
                }
                if (!api) {
                    std::cerr << "Failed to get ONNX Runtime API. DLL version is "
                        << base->GetVersionString() << "\n";
                    return false;
                }
                else {
                    std::cerr << "Warning: using older ONNX Runtime API.\n"
                        << "DLL version: " << base->GetVersionString() << "\n";
                }
            }

            Ort::InitApi(api);  // <<< CRITICAL: do this once before any Ort::Env/Session
            std::cout << "ONNX Runtime initialized. DLL: " << base->GetVersionString() << "\n";
            return true;
        }

        bool init(const std::string& onnxPath, int netSize) {

            if (!ensure_ort_initialized()) return false;
            env_ = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "depth");

            netSize_ = netSize;
            try {
                Ort::SessionOptions opts;
                opts.SetIntraOpNumThreads(1);
                // (Optional) CUDA EP here…

                env_ = std::make_unique<Ort::Env>(ORT_LOGGING_LEVEL_WARNING, "depth");

                // --- key change: use filesystem::path to get wchar_t* on Windows ---
                std::filesystem::path p(onnxPath);
                session_ = std::make_unique<Ort::Session>(*env_, p.c_str(), opts);
                // -------------------------------------------------------------------

                // cache IO names
                Ort::AllocatorWithDefaultOptions alloc;
                {
                    Ort::AllocatedStringPtr p = session_->GetInputNameAllocated(0, alloc);
                    inputName_ = std::string(p.get());
                }
                {
                    Ort::AllocatedStringPtr p = session_->GetOutputNameAllocated(0, alloc);
                    outputName_ = std::string(p.get());
                }
                return true;
            }
            catch (...) {
                return false;
            }
        }


        // Input: BGR8. Output: nearMask (255 = "near" => ignore)
        bool inferNearMask(const cv::Mat& bgr, double nearQuantile, int dilatePx, cv::Mat1b& nearMaskOut) {
            if (!session_) return false;
            if (bgr.empty()) return false;

            // Preprocess: BGR->RGB, resize, to float, normalize, CHW
            cv::Mat rgb; cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
            cv::Mat resized; cv::resize(rgb, resized, cv::Size(netSize_, netSize_), 0, 0, cv::INTER_AREA);
            resized.convertTo(resized, CV_32F, 1.0 / 255.0);

            const cv::Scalar mean(0.485, 0.456, 0.406);
            const cv::Scalar stdv(0.229, 0.224, 0.225);
            resized = (resized - mean) / stdv;

            std::vector<float> chw(3 * netSize_ * netSize_);
            for (int c = 0; c < 3; ++c) {
                for (int y = 0; y < netSize_; ++y) {
                    const float* row = resized.ptr<float>(y);
                    for (int x = 0; x < netSize_; ++x) {
                        chw[c * netSize_ * netSize_ + y * netSize_ + x] = row[3 * x + c];
                    }
                }
            }

            // Tensor
            std::array<int64_t, 4> dims{ 1,3,netSize_,netSize_ };
            Ort::MemoryInfo memInfo = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
            Ort::Value input = Ort::Value::CreateTensor<float>(memInfo, chw.data(), chw.size(), dims.data(), dims.size());

            const char* inNames[] = { inputName_.c_str() };
            const char* outNames[] = { outputName_.c_str() };
            auto outputs = session_->Run(Ort::RunOptions{ nullptr }, inNames, &input, 1, outNames, 1);

            // Output can be [1,1,H,W] or [1,H,W]
            auto info = outputs.front().GetTensorTypeAndShapeInfo();
            auto shape = info.GetShape();
            float* outPtr = outputs.front().GetTensorMutableData<float>();

            int oh = 0, ow = 0;
            if (shape.size() == 4) { oh = (int)shape[2]; ow = (int)shape[3]; }
            else if (shape.size() == 3) { oh = (int)shape[1]; ow = (int)shape[2]; }
            else return false;

            cv::Mat invDepth(oh, ow, CV_32F, outPtr);
            cv::Mat invDepthFull;
            cv::resize(invDepth, invDepthFull, bgr.size(), 0, 0, cv::INTER_CUBIC);

            // Threshold by inverse depth quantile (bigger => closer)
            std::vector<float> vals; vals.reserve(invDepthFull.total());
            invDepthFull.forEach<float>([&](float v, const int*) { vals.push_back(v); });
            if (vals.empty()) return false;

            nearQuantile = std::clamp(nearQuantile, 0.0, 0.99);
            size_t qi = (size_t)std::floor((1.0 - nearQuantile) * (vals.size() - 1));
            std::nth_element(vals.begin(), vals.begin() + qi, vals.end());
            float thr = vals[qi];

            nearMaskOut.create(bgr.rows, bgr.cols);
            for (int y = 0; y < nearMaskOut.rows; ++y) {
                const float* drow = invDepthFull.ptr<float>(y);
                uchar* mrow = nearMaskOut.ptr<uchar>(y);
                for (int x = 0; x < nearMaskOut.cols; ++x) {
                    mrow[x] = (drow[x] >= thr) ? (uchar)255 : (uchar)0;
                }
            }

            if (dilatePx > 0) {
                int k = std::max(1, dilatePx | 1);
                cv::medianBlur(nearMaskOut, nearMaskOut, 5);
                cv::dilate(nearMaskOut, nearMaskOut, cv::getStructuringElement(cv::MORPH_ELLIPSE, { k,k }));
            }
            return true;
        }

    private:
        int netSize_ = 256;
        std::unique_ptr<Ort::Env> env_;
        std::unique_ptr<Ort::Session> session_;
        std::string inputName_, outputName_;
    };
#else
// Stub so you can compile without ONNX Runtime
    class DepthMaskONNX {
    public:
        bool init(const std::string&, int) { return false; }
        bool inferNearMask(const cv::Mat&, double, int, cv::Mat1b&) { return false; }
    };
#endif
    // ================================================================================

    struct Track2D {
        int         id = -1;           // internal track id
        cv::Point2f pt;                // current pixel
        cv::Point2f prevPt;            // previous pixel
        int         age = 0;           // how many frames tracked (successful)
        bool        alive = true;      // LK status for THIS frame
        bool        has3D = false;     // triangulated -> has MapPoint
        int         mpId = -1;         // MapPoint id if has3D
        int         refKFid = -1;      // keyframe used as baseline reference
        cv::Point2f refUv;             // ref pixel in refKF
        Pose        refPose;           // pose of refKF (for triangulation baselines)
    };

    enum class Stage { Uninitialized, Tracking };

    struct TrackerConfig {
        int    nFeatures = 50000;

        // Init
        int    minInitMatches = 80;

        // PnP
        int    minPnPInliers = 30;
        double pnpReprojThresh = 2.0;   // px (tighter helps stability)

        // KF policy
        int    kfInlierDrop = 25;       // if current inliers < this, add KF

        // Local BA
        int    baWindow = 7;

        // Triangulation filters
        double triMaxReprojPx = .2;
        double triMinParallaxDeg = 1.0;

        int targetTrackCount_ = 800000;
        int minTrackForPnP_ = 50;

        // Depth gating (camera Z in meters)
        double minDepthCam = 0.1;
        double maxDepthCam = 1000.0;
        bool   dropTooFarInLK = false;   // if true, set alive=false so CullTracks() removes them
        bool   skipTooFarInPnP = true;   // if true, exclude far 3D points from PnP sets

        // Adaptive depth filtering for PnP (two-sided band)
        bool   useDepthQuantileForPnP = true;
        double pnpDepthKeepLowQuantile = 0.30; // keep >= 30% quantile
        double pnpDepthKeepHighQuantile = 0.90; // and <= 90% quantile

        // Pixel motion gate for PnP (reject very fast pixels -> usually near clutter)
        bool   usePnPPixelMotionGate = true;
        double pnpMaxPixelMotion = 25.0;  // px/frame

        // --- Foreground/near-object defenses ---
        bool   useBackgroundMask = true;  // 2D-2D Essential RANSAC mask to keep only background inliers
        double ransacEThresh = 1.0;       // px threshold for Essential RANSAC (try 0.5..2.0)
        int    minBgInliers = 40;         // require at least this many bg inliers to enable the mask

        // Keep only the deepest X% of correspondences for PnP (crush near clutter)
        bool   useTopDepthFracForPnP = true;
        double topDepthFrac = 0.35;       // keep deepest 35% (tune 0.25..0.5)

        // Enforce spatial dispersion so one region can't dominate
        bool   enforceSpatialBuckets = true;
        int    bucketRows = 4, bucketCols = 6, maxPerBucket = 20;

        // Drone-ish motion limits
        double maxLinVel = 8.0;         // m/s cap translation rate
        double maxAngVelDeg = 90.0;     // deg/s cap rotation rate

        // Alpha–Beta (g–h) smoothing around a prediction
        bool   useABFilter = true;
        double abAlpha = 0.30;          // position/rotation blend
        double abBeta = 0.05;           // velocity update

        // Depth mask (monocular)
        bool   useDepthMask = true;         // turn on/off
        std::string depthOnnxPath = "C:\\Users\\Public\\digital_forestry\\gaussian_splat\\models\\midas_v21_small_256.onnx";
        double nearQuantile = 0.15;         // flag closest 15% as "near" (ignored)
        int    depthMaskDilatePx = 5;       // grow the near regions a bit
        int    depthNetInput = 256;         // e.g., 256 for DPT-small
    };

    class Tracker {
    public:
        Tracker(const Intrinsics& K, const TrackerConfig& cfg, Map& map)
            : K_(K), cfg_(cfg), map_(map), feature_(cfg.nFeatures) {}

        bool Process(Frame& frame) {
            // Initialize depth model once (if requested)
            if (cfg_.useDepthMask && !depthInitTried_) {
                depthReady_ = depth_.init(cfg_.depthOnnxPath, cfg_.depthNetInput);
                depthInitTried_ = true;
            }

            if (stage_ == Stage::Uninitialized) return Initialize(frame);
            return Track(frame);
        }

        int LastKeyframeId() const { return lastKFid_; }

        // world->cam transform; test Z range in current camera
        inline bool TooFarCamZ(const Pose& Tcw, const Eigen::Vector3d& Xw,
            double minZ, double maxZ) const {
            const Eigen::Vector3d Xc = Tcw.R * Xw + Tcw.t;
            return (Xc.z() < minZ || Xc.z() > maxZ);
        }

        void DebugOverlay(const cv::Mat& gray, cv::Mat& out, bool drawIds = false) const {
            if (gray.empty()) { out.release(); return; }
            cv::cvtColor(gray, out, cv::COLOR_GRAY2BGR);

            const int radius = 3, thickness = 2;
            int aliveCnt = 0, totalCnt = (int)tracks_.size();

            for (const auto& tr : tracks_) {
                const cv::Point2f p = tr.pt;
                const bool inImg = (p.x >= 0 && p.y >= 0 && p.x < gray.cols&& p.y < gray.rows);
                if (!inImg) continue;

                if (tr.alive) {
                    ++aliveCnt;
                    const cv::Scalar col = IdColor(tr.id);
                    cv::circle(out, p, radius, col, thickness, cv::LINE_AA);
                    const cv::Point2f q = tr.prevPt;
                    if (0 <= q.x && 0 <= q.y && q.x < gray.cols && q.y < gray.rows) {
                        cv::line(out, q, p, col, 1, cv::LINE_AA);
                    }
                    if (drawIds) {
                        cv::putText(out, std::to_string(tr.id), p + cv::Point2f(4, -4),
                            cv::FONT_HERSHEY_SIMPLEX, 0.35, col, 1, cv::LINE_AA);
                    }
                }
                else {
                    cv::circle(out, p, radius, cv::Scalar(0, 0, 255), 1, cv::LINE_AA);
                }
            }

            const std::string hud = "tracks: " + std::to_string(aliveCnt) + " / " + std::to_string(totalCnt) +
                "   map pts: " + std::to_string((int)map_.mappoints.size()) +
                "   last KF: " + std::to_string(lastKFid_);
            cv::putText(out, hud, { 12,22 }, cv::FONT_HERSHEY_SIMPLEX, 0.6, { 0,0,0 }, 3, cv::LINE_AA);
            cv::putText(out, hud, { 12,22 }, cv::FONT_HERSHEY_SIMPLEX, 0.6, { 0,255,255 }, 1, cv::LINE_AA);
        }

        int AliveTrackCount() const {
            int c = 0;
            for (const auto& tr : tracks_) if (tr.alive) ++c;
            return c;
        }

    private:
        cv::Mat lastImg_;
        std::vector<Track2D> tracks_;
        int nextTrackId_ = 0;

        double lastTimestamp_ = -1.0;
        Eigen::Vector3d vel_t_{ 0,0,0 };   // m/s (world->cam translation velocity expressed in world coords)
        Eigen::Vector3d vel_w_{ 0,0,0 };   // rad/s rotation vector rate

        // Depth mask model + state
        DepthMaskONNX depth_;
        cv::Mat1b nearMask_;    // 255 => ignore features here
        bool depthReady_ = false;
        bool depthInitTried_ = false;

        // --- SO(3) helpers ---
        static inline Eigen::Vector3d LogR(const Eigen::Matrix3d& R) {
            double c = (R.trace() - 1.0) * 0.5;
            c = std::max(-1.0, std::min(1.0, c));
            double th = std::acos(c);
            if (th < 1e-9) return Eigen::Vector3d::Zero();
            Eigen::Vector3d w;
            w << R(2, 1) - R(1, 2), R(0, 2) - R(2, 0), R(1, 0) - R(0, 1);
            w *= 0.5 / std::sin(th);
            return w * th;
        }
        static inline Eigen::Matrix3d ExpR(const Eigen::Vector3d& w) {
            double th = w.norm();
            if (th < 1e-12) return Eigen::Matrix3d::Identity();
            Eigen::Vector3d a = w / th;
            Eigen::Matrix3d K;
            K << 0, -a.z(), a.y(),
                a.z(), 0, -a.x(),
                -a.y(), a.x(), 0;
            return Eigen::Matrix3d::Identity()
                + std::sin(th) * K
                + (1.0 - std::cos(th)) * (K * K);
        }

        cv::Mat Kcv64() const {
            cv::Mat Kcv = K_.Kcv();
            if (Kcv.type() != CV_64F) Kcv.convertTo(Kcv, CV_64F);
            return Kcv;
        }

        void CullTracks() {
            std::vector<Track2D> keep;
            keep.reserve(tracks_.size());
            for (auto& tr : tracks_) {
                if (!tr.alive) continue;
                if (!(tr.pt.x == tr.pt.x) || !(tr.pt.y == tr.pt.y)) continue;
                if (tr.pt.x < 0 || tr.pt.y < 0 || tr.pt.x >= lastImg_.cols || tr.pt.y >= lastImg_.rows) continue;
                keep.push_back(std::move(tr));
            }
            tracks_.swap(keep);
        }

        void AddObservationIfAny(int kfid, const cv::Point2f& uv, int mpId) {
            if (mpId < 0) return;
            if (auto* mp = map_.GetMapPoint(mpId)) {
                mp->obs.push_back({ kfid, uv });
            }
        }

        void SpawnNewFeatures(const cv::Mat& gray, int maxToAdd) {
            if (maxToAdd <= 0) return;

            std::vector<cv::KeyPoint> kpsAll;
            cv::Mat descAll;
            feature_.DetectAndCompute(gray, kpsAll, descAll);
            if (kpsAll.empty()) return;

            auto tooCloseToTracks = [&](const cv::Point2f& p) {
                constexpr float minDist = 12.0f; // px
                const float d2min = minDist * minDist;
                for (const auto& tr : tracks_) {
                    if (!tr.alive) continue;
                    const float dx = p.x - tr.pt.x, dy = p.y - tr.pt.y;
                    if (dx * dx + dy * dy < d2min) return true;
                }
                return false;
            };
            auto isNearMasked = [&](const cv::Point2f& p) {
                if (nearMask_.empty()) return false;
                int x = (int)std::round(p.x), y = (int)std::round(p.y);
                if (x < 0 || y < 0 || x >= nearMask_.cols || y >= nearMask_.rows) return true;
                return nearMask_(y, x) != 0;
            };

            std::vector<int> candIdx; candIdx.reserve(kpsAll.size());
            for (int i = 0; i < (int)kpsAll.size(); ++i) {
                const auto& p = kpsAll[i].pt;
                if (isNearMasked(p)) continue;           // NEW: skip near-mask
                if (!tooCloseToTracks(p)) candIdx.push_back(i);
            }
            if (candIdx.empty()) return;

            std::sort(candIdx.begin(), candIdx.end(),
                [&](int a, int b) { return kpsAll[a].response > kpsAll[b].response; });

            std::vector<int> picked; picked.reserve(std::min<int>(maxToAdd, (int)candIdx.size()));
            auto tooCloseToPicked = [&](const cv::Point2f& p) {
                constexpr float minMutual = 10.0f; // px
                const float r2 = minMutual * minMutual;
                for (int idx : picked) {
                    const cv::Point2f& q = kpsAll[idx].pt;
                    const float dx = p.x - q.x, dy = p.y - q.y;
                    if (dx * dx + dy * dy < r2) return true;
                }
                return false;
            };

            for (int idx : candIdx) {
                const cv::Point2f p = kpsAll[idx].pt;
                if (tooCloseToPicked(p)) continue;
                picked.push_back(idx);
                if ((int)picked.size() >= maxToAdd) break;
            }
            if (picked.empty()) return;

            for (int idx : picked) {
                Track2D tr;
                tr.id = nextTrackId_++;
                tr.pt = tr.prevPt = kpsAll[idx].pt;
                tr.age = 1;
                tr.alive = true;
                tr.has3D = false;
                tr.mpId = -1;
                tr.refKFid = (prevKF_ ? prevKF_->id : -1);
                tr.refUv = tr.pt;
                tr.refPose = (prevKF_ ? prevKF_->pose
                    : Pose{ Eigen::Matrix3d::Identity(), Eigen::Vector3d::Zero() });
                tracks_.push_back(std::move(tr));
            }
        }

        int TriangulateKFPair(const Keyframe& ref, const Keyframe& cur) {
            auto matches = feature_.Match(ref.desc, cur.desc,
                ref.kps, cur.kps, cur.imgGray.size(),
                /*crossCheck=*/false, /*ratio=*/0.8f,
                /*grid=*/16, /*perCell=*/32);

            std::vector<cv::Point2f> x1, x2;
            x1.reserve(matches.size());
            x2.reserve(matches.size());
            for (auto& m : matches) {
                x1.push_back(ref.kps[m.queryIdx].pt);
                x2.push_back(cur.kps[m.trainIdx].pt);
            }
            if (x1.size() < 12) return 0;

            cv::Mat Kcv = Kcv64();

            auto makeP = [&](const Pose& P) -> cv::Mat {
                cv::Mat R = EigToCv(P.R), t = EigToCv(P.t);
                if (R.type() != CV_64F) R.convertTo(R, CV_64F);
                if (t.type() != CV_64F) t.convertTo(t, CV_64F);
                cv::Mat Rt(3, 4, CV_64F);
                R.copyTo(Rt(cv::Rect(0, 0, 3, 3)));
                t.copyTo(Rt.col(3));
                return Kcv * Rt;
            };

            cv::Mat P1 = makeP(ref.pose);
            cv::Mat P2 = makeP(cur.pose);

            std::vector<Eigen::Vector3d> Xw;
            Triangulate(P1, P2, x1, x2, Xw);
            if (Xw.empty()) return 0;

            int added = 0;
            for (size_t i = 0; i < Xw.size(); ++i) {
                const double e1 = ReprojError(Xw[i], ref.pose, K_, x1[i]);
                const double e2 = ReprojError(Xw[i], cur.pose, K_, x2[i]);
                if (e1 > cfg_.triMaxReprojPx || e2 > cfg_.triMaxReprojPx) continue;

                const Eigen::Vector3d C1 = -ref.pose.R.transpose() * ref.pose.t;
                const Eigen::Vector3d C2 = -cur.pose.R.transpose() * cur.pose.t;
                const Eigen::Vector3d a = (Xw[i] - C1), b = (Xw[i] - C2);
                const double na = a.norm(), nb = b.norm();
                if (na < 1e-9 || nb < 1e-9) continue;

                double c = a.dot(b) / (na * nb);
                c = std::max(-1.0, std::min(1.0, c));
                const double parallaxDeg = std::acos(c) * 180.0 / M_PI;
                if (parallaxDeg < cfg_.triMinParallaxDeg) continue;

                MapPoint mp;
                mp.pos = Xw[i];
                mp.desc = cur.desc.row(matches[i].trainIdx).clone();
                mp.obs.push_back({ ref.id, x1[i] });
                mp.obs.push_back({ cur.id, x2[i] });
                map_.AddMapPoint(mp);
                ++added;
            }
            return added;
        }

        // Background inlier mask from Essential matrix RANSAC (prev->cur LK tracks)
        std::vector<char> BackgroundInlierMaskByEssential(const cv::Mat& Kcv) {
            std::vector<cv::Point2f> a, b;
            std::vector<int> idx;
            a.reserve(tracks_.size()); b.reserve(tracks_.size()); idx.reserve(tracks_.size());
            for (int i = 0; i < (int)tracks_.size(); ++i) {
                const auto& tr = tracks_[i];
                if (!tr.alive) continue;
                a.push_back(tr.prevPt);
                b.push_back(tr.pt);
                idx.push_back(i);
            }
            std::vector<char> bg(tracks_.size(), 1);
            if ((int)a.size() < 12) return bg;

            cv::Mat maskE;
            cv::Mat E = cv::findEssentialMat(a, b, Kcv, cv::RANSAC, 0.999, cfg_.ransacEThresh, maskE);
            if (E.empty()) return bg;

            int inl = 0;
            std::fill(bg.begin(), bg.end(), 0);
            for (int k = 0; k < maskE.rows; ++k) {
                if (maskE.at<uchar>(k)) { bg[idx[k]] = 1; ++inl; }
            }
            if (inl < cfg_.minBgInliers) std::fill(bg.begin(), bg.end(), 1);
            return bg;
        }

        // Spatial dispersion: keep deepest first but enforce per-bucket caps.
        void SpatiallyBalancedKeepTopDepth(const cv::Size& imsz,
            int rows, int cols, int maxPer,
            std::vector<cv::Point2f>& in2d,
            std::vector<cv::Point3f>& in3d,
            std::vector<int>& mpIds,
            std::vector<float>& depths)
        {
            const int N = (int)in2d.size();
            if (N == 0) return;

            std::vector<int> order(N);
            std::iota(order.begin(), order.end(), 0);
            std::sort(order.begin(), order.end(),
                [&](int i, int j) { return depths[i] > depths[j]; }); // deepest first

            std::vector<int> counts(rows * cols, 0);
            std::vector<cv::Point2f> f2d;   f2d.reserve(N);
            std::vector<cv::Point3f> f3d;   f3d.reserve(N);
            std::vector<int>         fids;  fids.reserve(N);
            std::vector<float>       fz;    fz.reserve(N);

            auto bucket = [&](const cv::Point2f& p) {
                int c = std::clamp((int)(p.x * cols / imsz.width), 0, cols - 1);
                int r = std::clamp((int)(p.y * rows / imsz.height), 0, rows - 1);
                return r * cols + c;
            };

            for (int k : order) {
                int b = bucket(in2d[k]);
                if (counts[b] >= maxPer) continue;
                counts[b]++;
                f2d.push_back(in2d[k]);
                f3d.push_back(in3d[k]);
                fids.push_back(mpIds[k]);
                fz.push_back(depths[k]);
            }

            in2d.swap(f2d); in3d.swap(f3d); mpIds.swap(fids); depths.swap(fz);
        }

        bool Initialize(Frame& cur) {
            if (!hasPrev_) {
                feature_.DetectAndCompute(cur.imgGray, cur.kps, cur.desc);
                prev_ = cur;
                hasPrev_ = true;
                framesSinceInit_ = 0;
                lastTimestamp_ = cur.timestamp;
                return true;
            }

            framesSinceInit_++;
            if (framesSinceInit_ < 15) {  // baseline skip
                return false;
            }

            feature_.DetectAndCompute(cur.imgGray, cur.kps, cur.desc);
            auto matches = feature_.Match(prev_.desc, cur.desc,
                prev_.kps, cur.kps, cur.imgGray.size(),
                /*crossCheck=*/false, /*ratio=*/0.8f,
                /*grid=*/16, /*perCell=*/24);

            if ((int)matches.size() < cfg_.minInitMatches) {
                prev_ = cur;
                return false;
            }

            std::vector<cv::Point2f> x1, x2;
            x1.reserve(matches.size());
            x2.reserve(matches.size());
            for (auto& m : matches) {
                x1.push_back(prev_.kps[m.queryIdx].pt);
                x2.push_back(cur.kps[m.trainIdx].pt);
            }

            cv::Mat Kcv = Kcv64();

            cv::Mat mask;
            cv::Mat E = cv::findEssentialMat(x1, x2, Kcv, cv::RANSAC, 0.999, 3., mask);
            if (E.empty()) { prev_ = cur; return false; }

            cv::Mat R1, R2, t_norm;
            cv::decomposeEssentialMat(E, R1, R2, t_norm);

            std::vector<cv::Mat> R_candidates = { R1, R1, R2, R2 };
            std::vector<cv::Mat> t_candidates = { t_norm, -t_norm, t_norm, -t_norm };

            int best_solution = -1, max_good_points = 0;
            cv::Mat best_R, best_t;
            std::vector<int> best_valid_indices;

            for (int sol = 0; sol < 4; ++sol) {
                cv::Mat R_test = R_candidates[sol];
                cv::Mat t_test = t_candidates[sol];

                cv::Mat P1 = Kcv * cv::Mat::eye(3, 4, CV_64F);
                cv::Mat Rt(3, 4, CV_64F);
                R_test.copyTo(Rt(cv::Rect(0, 0, 3, 3)));
                t_test.copyTo(Rt.col(3));
                cv::Mat P2 = Kcv * Rt;

                std::vector<cv::Point2f> inlier_x1, inlier_x2;
                std::vector<int> inlier_indices;
                for (int i = 0; i < (int)x1.size(); ++i) {
                    if (mask.at<uchar>(i)) {
                        inlier_x1.push_back(x1[i]);
                        inlier_x2.push_back(x2[i]);
                        inlier_indices.push_back(i);
                    }
                }
                if (inlier_x1.empty()) continue;

                cv::Mat points4D;
                cv::triangulatePoints(P1, P2, inlier_x1, inlier_x2, points4D);

                if (points4D.depth() != CV_64F) points4D.convertTo(points4D, CV_64F);
                if (R_test.depth() != CV_64F) R_test.convertTo(R_test, CV_64F);
                if (t_test.depth() != CV_64F) t_test.convertTo(t_test, CV_64F);

                int good_points = 0;
                std::vector<int> valid_indices;
                for (int i = 0; i < points4D.cols; ++i) {
                    cv::Mat X = points4D.col(i);
                    X /= X.at<double>(3);
                    const double Z1 = X.at<double>(2);

                    cv::Mat X3 = X.rowRange(0, 3);
                    cv::Mat X2c = R_test * X3 + t_test;
                    const double Z2 = X2c.at<double>(2);

                    const bool in_front_cam1 = Z1 > 0.0;
                    const bool in_front_cam2 = Z2 > 0.0;
                    const bool reasonable_depth = (Z1 > 0.1 && Z1 < 100.0 && Z2 > 0.1 && Z2 < 100.0);
                    if (in_front_cam1 && in_front_cam2 && reasonable_depth) {
                        ++good_points;
                        valid_indices.push_back(i);
                    }
                }

                if (good_points > max_good_points) {
                    max_good_points = good_points;
                    best_solution = sol;
                    best_R = R_test.clone();
                    best_t = t_test.clone();
                    best_valid_indices = valid_indices;
                }
            }

            if (best_solution < 0 || max_good_points < cfg_.minInitMatches / 3) {
                prev_ = cur; return false;
            }

            cv::Mat R = best_R, t = best_t;
            int inliers = max_good_points;
            std::cout << "Manual recovery: solution " << best_solution
                << " with " << inliers << " valid points\n";

            cv::Mat P1 = Kcv * cv::Mat::eye(3, 4, CV_64F);
            cv::Mat Rt(3, 4, CV_64F);
            R.copyTo(Rt(cv::Rect(0, 0, 3, 3)));
            t.copyTo(Rt.col(3));
            cv::Mat P2 = Kcv * Rt;

            std::vector<cv::Point2f> final_x1, final_x2;
            std::vector<int> final_match_indices;
            for (int idx : best_valid_indices) {
                final_x1.push_back(x1[idx]);
                final_x2.push_back(x2[idx]);
                final_match_indices.push_back(idx);
            }
            if (final_x1.size() < 20) { prev_ = cur; return false; }

            std::vector<Eigen::Vector3d> Xw;
            Triangulate(P1, P2, final_x1, final_x2, Xw);
            if (Xw.size() < 20) { prev_ = cur; return false; }

            Keyframe kf0(prev_.id, prev_.timestamp, prev_.imgGray);
            kf0.kps = prev_.kps; kf0.desc = prev_.desc;
            kf0.pose.R.setIdentity(); kf0.pose.t.setZero();

            Keyframe kf1(cur.id, cur.timestamp, cur.imgGray);
            kf1.kps = cur.kps; kf1.desc = cur.desc;
            kf1.pose.R = CvToEig33(R);
            kf1.pose.t = CvToEig3(t);

            int kf0id = map_.AddKeyframe(kf0);
            int kf1id = map_.AddKeyframe(kf1);
            lastKFid_ = kf1id;

            RelPoseEdge e;
            e.fromId = kf0id; e.toId = kf1id; e.isKeyframeEdge = true;
            e.R = kf1.pose.R; e.t_dir = kf1.pose.t.normalized();
            e.inliers = (int)final_x1.size(); e.reprojThresh = 3.0;
            map_.rel_edges.push_back(std::move(e));

            int added_points = 0, failed_reproj = 0, failed_parallax = 0, failed_depth = 0;
            std::cout << "Validating " << Xw.size() << " triangulated points...\n";
            std::cout << "Reprojection threshold: " << cfg_.triMaxReprojPx << " px\n";
            std::cout << "Parallax threshold: " << cfg_.triMinParallaxDeg << " deg\n";

            for (size_t i = 0; i < Xw.size(); ++i) {
                double depth = Xw[i].z();
                if (depth < 0.1 || depth > 100.0) { failed_depth++; continue; }

                const double e1 = ReprojError(Xw[i], kf0.pose, K_, final_x1[i]);
                const double e2 = ReprojError(Xw[i], kf1.pose, K_, final_x2[i]);
                if (e1 > cfg_.triMaxReprojPx || e2 > cfg_.triMaxReprojPx) {
                    failed_reproj++; if (i < 10) {
                        std::cout << "Point " << i << " reproj errors: " << e1 << ", " << e2
                            << " (thr: " << cfg_.triMaxReprojPx << ")\n";
                    }
                    continue;
                }

                const Eigen::Vector3d C1 = -kf0.pose.R.transpose() * kf0.pose.t;
                const Eigen::Vector3d C2 = -kf1.pose.R.transpose() * kf1.pose.t;
                const Eigen::Vector3d a = (Xw[i] - C1), b = (Xw[i] - C2);
                const double na = a.norm(), nb = b.norm();
                if (na < 1e-9 || nb < 1e-9) { failed_parallax++; continue; }

                double c = a.dot(b) / (na * nb);
                c = std::max(-1.0, std::min(1.0, c));
                const double parallaxDeg = std::acos(c) * 180.0 / M_PI;
                if (parallaxDeg < 0.1) {
                    failed_parallax++; if (i < 10) {
                        std::cout << "Point " << i << " parallax: " << parallaxDeg
                            << " deg (thr: " << cfg_.triMinParallaxDeg << ")\n";
                    }
                    continue;
                }

                MapPoint mp;
                mp.pos = Xw[i];
                int match_idx = final_match_indices[i];
                int desc_idx = matches[match_idx].trainIdx;
                mp.desc = kf1.desc.row(desc_idx).clone();
                mp.obs.push_back({ kf0id, final_x1[i] });
                mp.obs.push_back({ kf1id, final_x2[i] });
                map_.AddMapPoint(mp);
                added_points++;
            }

            std::cout << "Validation results:\n";
            std::cout << "  Failed depth: " << failed_depth << "\n";
            std::cout << "  Failed reproj: " << failed_reproj << "\n";
            std::cout << "  Failed parallax: " << failed_parallax << "\n";
            std::cout << "  Added: " << added_points << "\n";

            if (added_points < 15) {
                std::cout << "Too few map points with strict validation. Trying relaxed thresholds...\n";
                added_points = 0;
                for (size_t i = 0; i < Xw.size(); ++i) {
                    double depth = Xw[i].z();
                    if (depth < 0.01 || depth > 1000.0) continue;

                    const double e1 = ReprojError(Xw[i], kf0.pose, K_, final_x1[i]);
                    const double e2 = ReprojError(Xw[i], kf1.pose, K_, final_x2[i]);
                    if (e1 > 10.0 || e2 > 10.0) continue;

                    const Eigen::Vector3d C1 = Eigen::Vector3d::Zero();
                    const Eigen::Vector3d C2 = -kf1.pose.R.transpose() * kf1.pose.t;
                    const Eigen::Vector3d a = (Xw[i] - C1), b = (Xw[i] - C2);
                    const double na = a.norm(), nb = b.norm();
                    if (na < 1e-6 || nb < 1e-6) continue;

                    double c = a.dot(b) / (na * nb);
                    c = std::max(-1.0, std::min(1.0, c));
                    const double parallaxDeg = std::acos(c) * 180.0 / M_PI;
                    if (parallaxDeg < 0.01) continue;

                    MapPoint mp;
                    mp.pos = Xw[i];
                    int match_idx = final_match_indices[i];
                    int desc_idx = matches[match_idx].trainIdx;
                    mp.desc = kf1.desc.row(desc_idx).clone();
                    mp.obs.push_back({ kf0id, final_x1[i] });
                    mp.obs.push_back({ kf1id, final_x2[i] });
                    map_.AddMapPoint(mp);
                    added_points++;
                }

                std::cout << "Added " << added_points << " map points with relaxed validation\n";
                if (added_points < 15) {
                    std::cout << "Too few map points created, initialization failed\n";
                    prev_ = cur; return false;
                }
            }

            prevKF_ = map_.GetKeyframe(kf1id);
            lastPose_ = prevKF_->pose;
            stage_ = Stage::Tracking;
            hasPrev_ = false;

            tracks_.clear();
            if (prevKF_->kps.empty()) {
                feature_.DetectAndCompute(prevKF_->imgGray, prevKF_->kps, prevKF_->desc);
            }
            tracks_.reserve(prevKF_->kps.size());
            for (const auto& kp : prevKF_->kps) {
                Track2D tr;
                tr.id = nextTrackId_++;
                tr.pt = tr.prevPt = kp.pt;
                tr.age = 1;
                tr.alive = true;
                tr.has3D = false;
                tr.mpId = -1;
                tr.refKFid = prevKF_->id;
                tr.refUv = kp.pt;
                tr.refPose = prevKF_->pose;
                tracks_.push_back(std::move(tr));
            }

            lastImg_ = prevKF_->imgGray.clone();
            lastTimestamp_ = cur.timestamp;

            if ((int)tracks_.size() < cfg_.targetTrackCount_) {
                SpawnNewFeatures(prevKF_->imgGray, cfg_.targetTrackCount_ - (int)tracks_.size());
            }

            // attach seed tracks to MPs by proximity
            for (auto& kv : map_.mappoints) {
                auto& mp = kv.second;
                if (mp.isBad) continue;

                cv::Point2f ob_uv;
                bool have_ob = false;
                for (const auto& ob : mp.obs) {
                    if (ob.keyframeId == prevKF_->id) { ob_uv = ob.uv; have_ob = true; break; }
                }
                if (!have_ob) continue;

                int bestIdx = -1; float bestD2 = 2.0f * 2.0f;
                for (int i = 0; i < (int)tracks_.size(); ++i) {
                    auto& tr = tracks_[i];
                    if (!tr.alive || tr.has3D) continue;
                    float dx = tr.pt.x - ob_uv.x, dy = tr.pt.y - ob_uv.y;
                    float d2 = dx * dx + dy * dy;
                    if (d2 < bestD2) { bestD2 = d2; bestIdx = i; }
                }
                if (bestIdx >= 0) {
                    tracks_[bestIdx].has3D = true;
                    tracks_[bestIdx].mpId = mp.id;
                }
            }

            std::cout << "Initialization successful! Seeded " << tracks_.size() << " tracks.\n";
            return true;
        }

        bool Track(Frame& cur) {
            if (!prevKF_) return false;
            if (lastImg_.empty()) lastImg_ = prevKF_->imgGray.clone();

            // Run monocular depth mask (near object suppression) for this frame
            if (cfg_.useDepthMask && depthReady_) {
                cv::Mat bgr;
                if (cur.imgGray.channels() == 1) cv::cvtColor(cur.imgGray, bgr, cv::COLOR_GRAY2BGR);
                else bgr = cur.imgGray;
                depth_.inferNearMask(bgr, cfg_.nearQuantile, cfg_.depthMaskDilatePx, nearMask_);
            }
            else {
                nearMask_.release();
            }

            // Time delta for motion model
            double dt = (lastTimestamp_ > 0.0) ? std::max(1e-3, cur.timestamp - lastTimestamp_) : 1.0 / 30.0;

            // -------- Depth-gated + near-mask-gated LK --------
            const Pose& Tgate = lastPose_; // gating pose (previous best estimate)

            std::vector<cv::Point2f> prevPts; prevPts.reserve(tracks_.size());
            std::vector<cv::Point2f> curPts;  curPts.resize(0);
            std::vector<int> idx;             idx.reserve(tracks_.size());

            for (int i = 0; i < (int)tracks_.size(); ++i) {
                auto& tr = tracks_[i];
                if (!tr.alive) continue;

                // NEW: near mask skip
                if (!nearMask_.empty()) {
                    int x = (int)std::round(tr.pt.x), y = (int)std::round(tr.pt.y);
                    if (0 <= x && x < nearMask_.cols && 0 <= y && y < nearMask_.rows) {
                        if (nearMask_(y, x) != 0) { tr.alive = false; continue; }
                    }
                }

                // If this track has a 3D point, gate on camera-Z range
                if (tr.has3D && tr.mpId >= 0) {
                    if (auto* mp = map_.GetMapPoint(tr.mpId)) {
                        if (!mp->isBad &&
                            TooFarCamZ(Tgate, mp->pos, cfg_.minDepthCam, cfg_.maxDepthCam))
                        {
                            if (cfg_.dropTooFarInLK) tr.alive = false; // will be culled
                            continue;            // skip LK for this track
                        }
                    }
                }

                prevPts.push_back(tr.pt);
                idx.push_back(i);
            }

            std::vector<uchar> status; std::vector<float> err;
            if (!prevPts.empty()) {
                curPts.resize(prevPts.size());
                cv::calcOpticalFlowPyrLK(
                    lastImg_, cur.imgGray,
                    prevPts, curPts, status, err,
                    cv::Size(21, 21), 3,
                    cv::TermCriteria(cv::TermCriteria::COUNT | cv::TermCriteria::EPS, 30, 0.01),
                    0, 1e-4
                );
            }

            for (size_t k = 0; k < prevPts.size(); ++k) {
                int ti = idx[k];
                auto& tr = tracks_[ti];
                if (!status.empty() && status[k]) {
                    tr.prevPt = tr.pt;
                    tr.pt = curPts[k];
                    tr.age++;
                    tr.alive = true;
                }
                else {
                    tr.alive = false;
                }
            }

            // Cull broken/out-of-bounds tracks
            CullTracks();

            // -------- Build PnP inputs with BG mask + depth selection + near mask + bucketing --------
            std::vector<cv::Point2f> in2d;  in2d.reserve(tracks_.size());
            std::vector<cv::Point3f> in3d;  in3d.reserve(tracks_.size());
            std::vector<int>         mpIds; mpIds.reserve(tracks_.size());
            std::vector<float>       depths; depths.reserve(tracks_.size());

            cv::Mat Kcv = Kcv64();
            std::vector<char> bgMask(tracks_.size(), 1);
            if (cfg_.useBackgroundMask) {
                bgMask = BackgroundInlierMaskByEssential(Kcv);
            }

            auto pixMotion = [&](const Track2D& tr) {
                const float dx = tr.pt.x - tr.prevPt.x, dy = tr.pt.y - tr.prevPt.y;
                return std::sqrt(dx * dx + dy * dy);
            };

            const Pose& Ttest = lastPose_; // gating pose

            for (int i = 0; i < (int)tracks_.size(); ++i) {
                auto& tr = tracks_[i];
                if (!tr.alive || !tr.has3D) continue;
                if (!bgMask[i]) continue; // reject foreground / moving clutter

                // NEW: near mask skip for PnP
                if (!nearMask_.empty()) {
                    int x = (int)std::round(tr.pt.x), y = (int)std::round(tr.pt.y);
                    if (0 <= x && x < nearMask_.cols && 0 <= y && y < nearMask_.rows) {
                        if (nearMask_(y, x) != 0) continue;
                    }
                }

                auto* mp = map_.GetMapPoint(tr.mpId);
                if (!mp || mp->isBad) { tr.has3D = false; tr.mpId = -1; continue; }

                if (cfg_.usePnPPixelMotionGate && pixMotion(tr) > cfg_.pnpMaxPixelMotion)
                    continue;

                const Eigen::Vector3d Xc = Ttest.R * mp->pos + Ttest.t;
                const double Z = Xc.z();
                if (cfg_.skipTooFarInPnP && (Z < cfg_.minDepthCam || Z > cfg_.maxDepthCam))
                    continue;

                in2d.push_back(tr.pt);
                in3d.emplace_back((float)mp->pos.x(), (float)mp->pos.y(), (float)mp->pos.z());
                mpIds.push_back(mp->id);
                depths.push_back(static_cast<float>(Z));
            }

            // Keep only the deepest X% (strong anti-near clutter)
            if (cfg_.useTopDepthFracForPnP && depths.size() >= 12) {
                std::vector<float> tmp = depths;
                const double keepFrac = std::clamp(cfg_.topDepthFrac, 0.05, 0.95);
                const size_t ith = (size_t)std::floor((1.0 - keepFrac) * (tmp.size() - 1));
                std::nth_element(tmp.begin(), tmp.begin() + ith, tmp.end());
                float z_th = std::max(tmp[ith], (float)cfg_.minDepthCam);

                size_t w = 0;
                for (size_t i = 0; i < depths.size(); ++i) {
                    if (depths[i] >= z_th) {
                        if (w != i) {
                            in2d[w] = in2d[i];
                            in3d[w] = in3d[i];
                            mpIds[w] = mpIds[i];
                            depths[w] = depths[i];
                        }
                        ++w;
                    }
                }
                if (w >= 12) {
                    in2d.resize(w); in3d.resize(w); mpIds.resize(w); depths.resize(w);
                }
            }

            // Optional: two-sided quantile band within the deep set
            if (cfg_.useDepthQuantileForPnP && depths.size() >= 12) {
                const double qlo = std::clamp(cfg_.pnpDepthKeepLowQuantile, 0.0, 0.49);
                const double qhi = std::clamp(cfg_.pnpDepthKeepHighQuantile, 0.51, 0.99);
                if (qhi > qlo) {
                    std::vector<float> tmp = depths;
                    const size_t ilo = (size_t)std::floor(qlo * (tmp.size() - 1));
                    const size_t ihi = (size_t)std::floor(qhi * (tmp.size() - 1));
                    std::nth_element(tmp.begin(), tmp.begin() + ilo, tmp.end());
                    const float z_lo = tmp[ilo];
                    std::nth_element(tmp.begin(), tmp.begin() + ihi, tmp.end());
                    const float z_hi = tmp[ihi];

                    const float zMin = (float)cfg_.minDepthCam;
                    const float zMax = (float)cfg_.maxDepthCam;
                    const float keepLo = std::max(z_lo, zMin);
                    const float keepHi = std::min(z_hi, zMax);

                    size_t w = 0;
                    for (size_t i = 0; i < depths.size(); ++i) {
                        const float z = depths[i];
                        if (z >= keepLo && z <= keepHi) {
                            if (w != i) {
                                in2d[w] = in2d[i];
                                in3d[w] = in3d[i];
                                mpIds[w] = mpIds[i];
                                depths[w] = z;
                            }
                            ++w;
                        }
                    }
                    if (w >= 12) {
                        in2d.resize(w); in3d.resize(w); mpIds.resize(w); depths.resize(w);
                    }
                }
            }

            // Enforce spatial dispersion (prevents one region from dominating)
            if (cfg_.enforceSpatialBuckets && !in2d.empty()) {
                SpatiallyBalancedKeepTopDepth(cur.imgGray.size(),
                    cfg_.bucketRows, cfg_.bucketCols, cfg_.maxPerBucket,
                    in2d, in3d, mpIds, depths);
            }

            bool poseOk = false;
            cv::Mat rvec, tvec, inliers;

            Pose measPose = lastPose_; // will fill if PnP succeeds

            if (in2d.size() >= (size_t)cfg_.minTrackForPnP_) {
                cv::Mat dist = cv::Mat::zeros(4, 1, CV_64F);

                cv::Mat R_prior = EigToCv(lastPose_.R), rvec_prior;
                cv::Rodrigues(R_prior, rvec_prior);
                cv::Mat tvec_prior = EigToCv(lastPose_.t);

                poseOk = cv::solvePnPRansac(
                    in3d, in2d, Kcv, dist,
                    rvec_prior, tvec_prior,
                    /*useExtrinsicGuess=*/true,
                    100, cfg_.pnpReprojThresh, 0.99, inliers
                );

                if (poseOk && inliers.rows >= cfg_.minPnPInliers) {
                    cv::Mat Rcv; cv::Rodrigues(rvec_prior, Rcv);
                    measPose.R = CvToEig33(Rcv);
                    measPose.t = CvToEig3(tvec_prior);

                    // Build inlier-only sets (dedup by mpId) for BA and increment trackedFrames
                    std::vector<cv::Point2f> z_in; z_in.reserve(inliers.rows);
                    std::vector<Eigen::Vector3d> X_in; X_in.reserve(inliers.rows);
                    std::unordered_set<int> counted; counted.reserve(inliers.rows);

                    for (int i = 0; i < inliers.rows; ++i) {
                        int k = inliers.at<int>(i, 0);
                        int mpId = mpIds[k];
                        if (!counted.insert(mpId).second) continue; // dedup

                        z_in.push_back(in2d[k]);
                        const cv::Point3f& Xcvf = in3d[k];
                        X_in.emplace_back((double)Xcvf.x, (double)Xcvf.y, (double)Xcvf.z);

                        if (auto* mp = map_.GetMapPoint(mpId)) {
                            mp->trackedFrames += 1;
                            mp->lastSeenFrameId = cur.id;
                        }
                    }

                    // BA refine on the measurement pose
                    //Optimizer::MotionOnlyBA(measPose, K_, X_in, z_in);
                }
                else {
                    poseOk = false;
                }
            }

            // -------- Motion clamping + αβ smoothing --------
            Pose fused = lastPose_;

            // Prediction from prior velocities
            if (cfg_.useABFilter) {
                Eigen::Matrix3d R_pred = lastPose_.R * ExpR(vel_w_ * dt);
                Eigen::Vector3d t_pred = lastPose_.t + vel_t_ * dt;

                if (poseOk) {
                    // Clamp measured motion relative to last pose
                    Eigen::Vector3d d_t = measPose.t - lastPose_.t;
                    Eigen::Matrix3d d_R = lastPose_.R.transpose() * measPose.R;
                    Eigen::Vector3d w_meas = LogR(d_R);
                    Eigen::Vector3d v_t_meas = d_t / dt;
                    Eigen::Vector3d v_w_meas = w_meas / dt;

                    const double maxW = (cfg_.maxAngVelDeg * M_PI / 180.0);
                    auto clampNorm = [](const Eigen::Vector3d& v, double maxn) -> Eigen::Vector3d {
                        double n = v.norm();
                        if (n <= maxn || n < 1e-12) return v;
                        return (v * (maxn / n)).eval();
                    };

                    v_t_meas = clampNorm(v_t_meas, cfg_.maxLinVel);
                    v_w_meas = clampNorm(v_w_meas, maxW);

                    // Reconstruct clamped measurement pose
                    Eigen::Matrix3d R_meas_clamped = lastPose_.R * ExpR(v_w_meas * dt);
                    Eigen::Vector3d t_meas_clamped = lastPose_.t + v_t_meas * dt;

                    // αβ update on translation
                    Eigen::Vector3d t_err = t_meas_clamped - t_pred;
                    Eigen::Vector3d t_new = t_pred + cfg_.abAlpha * t_err;
                    vel_t_ = vel_t_ + cfg_.abBeta * (t_err / dt);

                    // αβ-like update on rotation (SO(3) via error in tangent space)
                    Eigen::Matrix3d R_err = R_pred.transpose() * R_meas_clamped;
                    Eigen::Vector3d w_err = LogR(R_err);
                    Eigen::Matrix3d R_new = R_pred * ExpR(cfg_.abAlpha * w_err);
                    vel_w_ = vel_w_ + cfg_.abBeta * (w_err / dt);

                    fused.R = R_new;
                    fused.t = t_new;
                }
                else {
                    // No measurement: propagate prediction (constant-velocity)
                    fused.R = R_pred;
                    fused.t = t_pred;
                }
            }
            else {
                // Simple: use measured pose if OK, else stay near lastPose_
                if (poseOk) {
                    // Clamp abrupt motion even without filter
                    Eigen::Vector3d d_t = measPose.t - lastPose_.t;
                    Eigen::Matrix3d d_R = lastPose_.R.transpose() * measPose.R;
                    Eigen::Vector3d w_meas = LogR(d_R);
                    double n_t = d_t.norm();
                    double n_w = w_meas.norm();
                    double maxW = (cfg_.maxAngVelDeg * M_PI / 180.0) * dt;
                    if (n_t > cfg_.maxLinVel * dt) d_t *= (cfg_.maxLinVel * dt / n_t);
                    if (n_w > maxW) w_meas *= (maxW / n_w);
                    fused.R = lastPose_.R * ExpR(w_meas);
                    fused.t = lastPose_.t + d_t;
                } // else fused stays = lastPose_
            }

            cur.pose = fused;

            // -------- Triangulate new points (as before) --------
            if (prevKF_) {
                cv::Mat Kcv2 = Kcv64();
                std::vector<cv::Point2f> refPts, curPts2;
                std::vector<int> trIdx;
                refPts.reserve(tracks_.size()); curPts2.reserve(tracks_.size()); trIdx.reserve(tracks_.size());

                for (int i = 0; i < (int)tracks_.size(); ++i) {
                    auto& tr = tracks_[i];
                    if (!tr.alive || tr.has3D) continue;

                    if (tr.refKFid != prevKF_->id) {
                        tr.refKFid = prevKF_->id;
                        tr.refUv = tr.pt;
                        tr.refPose = prevKF_->pose;
                        continue;
                    }
                    const float dx = tr.pt.x - tr.refUv.x, dy = tr.pt.y - tr.refUv.y;
                    if (dx * dx + dy * dy < 9.0f) continue;

                    // Optional: skip triangulation if current pixel is near-masked
                    if (!nearMask_.empty()) {
                        int x = (int)std::round(tr.pt.x), y = (int)std::round(tr.pt.y);
                        if (0 <= x && x < nearMask_.cols && 0 <= y && y < nearMask_.rows) {
                            if (nearMask_(y, x) != 0) continue;
                        }
                    }

                    refPts.push_back(tr.refUv);
                    curPts2.push_back(tr.pt);
                    trIdx.push_back(i);
                }

                if (refPts.size() >= 12) {
                    auto makeP = [&](const Pose& P)->cv::Mat {
                        cv::Mat R = EigToCv(P.R), t = EigToCv(P.t);
                        if (R.type() != CV_64F) R.convertTo(R, CV_64F);
                        if (t.type() != CV_64F) t.convertTo(t, CV_64F);
                        cv::Mat Rt(3, 4, CV_64F);
                        R.copyTo(Rt(cv::Rect(0, 0, 3, 3)));
                        t.copyTo(Rt.col(3));
                        return Kcv2 * Rt;
                    };
                    const Pose& P1 = prevKF_->pose;
                    const Pose& P2 = cur.pose;

                    std::vector<Eigen::Vector3d> Xw;
                    Triangulate(makeP(P1), makeP(P2), refPts, curPts2, Xw);

                    for (size_t k = 0; k < Xw.size(); ++k) {
                        const auto& X = Xw[k];
                        const double e1 = ReprojError(X, P1, K_, refPts[k]);
                        const double e2 = ReprojError(X, P2, K_, curPts2[k]);
                        if (e1 > cfg_.triMaxReprojPx || e2 > cfg_.triMaxReprojPx) continue;

                        const Eigen::Vector3d C1 = -P1.R.transpose() * P1.t;
                        const Eigen::Vector3d C2 = -P2.R.transpose() * P2.t;
                        const Eigen::Vector3d a = (X - C1), b = (X - C2);
                        const double na = a.norm(), nb = b.norm();
                        if (na < 1e-9 || nb < 1e-9) continue;
                        const double cosang = std::clamp(a.dot(b) / (na * nb), -1.0, 1.0);
                        const double parDeg = std::acos(cosang) * 180.0 / M_PI;
                        if (parDeg < cfg_.triMinParallaxDeg) continue;

                        MapPoint mp; mp.pos = X;
                        mp.obs.push_back({ prevKF_->id, refPts[k] });
                        mp.obs.push_back({ cur.id, curPts2[k] });
                        int mpid = map_.AddMapPoint(mp);

                        int ti = trIdx[k];
                        tracks_[ti].has3D = true;
                        tracks_[ti].mpId = mpid;
                    }
                }
            }

            if ((int)tracks_.size() < cfg_.targetTrackCount_) {
                const int need = cfg_.targetTrackCount_ - (int)tracks_.size();
                SpawnNewFeatures(cur.imgGray, need);
            }

            bool makeKF = false;
            if (!poseOk || (inliers.data && inliers.rows < cfg_.kfInlierDrop)) makeKF = true;

            if (makeKF) {
                feature_.DetectAndCompute(cur.imgGray, cur.kps, cur.desc);

                Keyframe kf(cur.id, cur.timestamp, cur.imgGray);
                kf.kps = cur.kps; kf.desc = cur.desc;
                kf.pose = cur.pose;

                const int kfid = map_.AddKeyframe(kf);
                lastKFid_ = kfid;
                prevKF_ = map_.GetKeyframe(kfid);

                for (auto& tr : tracks_) {
                    if (tr.alive && tr.has3D) AddObservationIfAny(kfid, tr.pt, tr.mpId);
                    tr.refKFid = kfid; tr.refUv = tr.pt; tr.refPose = prevKF_->pose;
                }

                for (int back = 1; back <= 2; ++back) {
                    Keyframe* ref = map_.GetKeyframe(kfid - back);
                    if (!ref) break;
                    TriangulateKFPair(*ref, *prevKF_);
                }

                Optimizer::LocalBundleAdjustment(map_, K_, kfid, cfg_.baWindow);
            }

            lastImg_ = cur.imgGray.clone();
            lastPose_ = cur.pose;
            lastTimestamp_ = cur.timestamp;
            return true;
        }

        static cv::Scalar IdColor(int id) {
            uint32_t x = static_cast<uint32_t>(id);
            x ^= x >> 17; x *= 0xed5ad4bbU;
            x ^= x >> 11; x *= 0xac4c1b51U;
            x ^= x >> 15; x *= 0x31848babU;
            x ^= x >> 14;
            uchar h = static_cast<uchar>(x % 180);
            uchar s = 200, v = 255;
            cv::Mat3b hsv(1, 1, cv::Vec3b(h, s, v)), bgr;
            cv::cvtColor(hsv, bgr, cv::COLOR_HSV2BGR);
            cv::Vec3b c = bgr(0, 0);
            return cv::Scalar(c[0], c[1], c[2]);
        }

    private:
        Intrinsics   K_;
        TrackerConfig cfg_;
        Map& map_;
        Feature      feature_;

        Stage        stage_{ Stage::Uninitialized };
        bool         hasPrev_{ false };
        Frame        prev_;
        Pose         lastPose_;
        Keyframe* prevKF_{ nullptr };
        int          lastKFid_{ -1 };
        int          framesSinceInit_{ 0 };
    };

} // namespace slam
