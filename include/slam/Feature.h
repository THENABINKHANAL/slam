#pragma once
#include "Types.h"

#include <opencv2/core.hpp>
#include <opencv2/features2d.hpp>
#include <algorithm>
#include <vector>
#include <cmath>
#include <numeric>

namespace slam {

    // Helper: RootSIFT normalization for SIFT descriptors (CV_32F).
    // 1) L1-normalize each row, 2) element-wise sqrt, 3) L2-normalize.
    inline void RootSIFT(cv::Mat& desc) {
        if (desc.empty()) return;
        CV_Assert(desc.type() == CV_32F);
        for (int r = 0; r < desc.rows; ++r) {
            float* row = desc.ptr<float>(r);
            // L1 norm
            double l1 = 0.0;
            for (int c = 0; c < desc.cols; ++c) l1 += std::abs(row[c]);
            if (l1 > 1e-12) {
                const float inv = static_cast<float>(1.0 / l1);
                for (int c = 0; c < desc.cols; ++c) row[c] = std::sqrt(std::max(0.0f, row[c] * inv));
            }
            else {
                // If zero vector, leave as zeros
                for (int c = 0; c < desc.cols; ++c) row[c] = 0.0f;
            }
            // L2 norm
            double l2 = 0.0;
            for (int c = 0; c < desc.cols; ++c) l2 += row[c] * row[c];
            l2 = std::sqrt(std::max(1e-20, l2));
            const float invL2 = static_cast<float>(1.0 / l2);
            for (int c = 0; c < desc.cols; ++c) row[c] *= invL2;
        }
    }

    class Feature {
    public:
        explicit Feature(int nFeatures = 2000)
            : nFeatures_(nFeatures)
        {
#if CV_VERSION_MAJOR >= 4
            sift_ = cv::SIFT::create(nFeatures_);
#else
            sift_ = cv::xfeatures2d::SIFT::create(nFeatures_); // for older builds with contrib
#endif
            // Fallback in case SIFT is not available in the build
            if (!sift_) orb_ = cv::ORB::create(nFeatures_);
        }

        // Detect + compute SIFT (RootSIFT). Falls back to ORB if needed.
        void DetectAndCompute(const cv::Mat& gray, std::vector<cv::KeyPoint>& kps, cv::Mat& desc) {
            CV_Assert(gray.type() == CV_8U || (gray.type() == CV_8UC3 && "Provide grayscale or BGR and convert before"));
            if (sift_) {
                sift_->detectAndCompute(gray, cv::noArray(), kps, desc);
                // Convert to RootSIFT for better matching (keeps CV_32F)
                if (!desc.empty() && desc.type() == CV_32F) RootSIFT(desc);
            }
            else {
                // Fallback to ORB (CV_8U descriptors)
                orb_->detectAndCompute(gray, cv::noArray(), kps, desc);
            }
        }

        // ------------------------------
        // Original matcher (no bucketing)
        // ------------------------------
        std::vector<cv::DMatch> Match(const cv::Mat& d1, const cv::Mat& d2,
            bool crossCheck = true, float ratio = 0.8f) {
            if (d1.empty() || d2.empty()) return {};

            const bool isFloat = (d1.type() == CV_32F && d2.type() == CV_32F);
            // Choose norm by descriptor type
            const int normType = isFloat ? cv::NORM_L2 : cv::NORM_HAMMING;

            if (crossCheck) {
                // Mutual best matching
                cv::BFMatcher bf(normType, true);
                std::vector<cv::DMatch> matches;
                bf.match(d1, d2, matches);

                if (matches.empty()) return matches;

                // Distance thresholding using 1.5 * median (robust to outliers)
                std::vector<float> dists; dists.reserve(matches.size());
                for (auto& m : matches) dists.push_back(m.distance);
                const size_t mid = dists.size() / 2;
                std::nth_element(dists.begin(), dists.begin() + mid, dists.end());
                const float median = dists[mid];
                const float th = std::max(1.0f, 1.5f * median);

                std::vector<cv::DMatch> good; good.reserve(matches.size());
                for (auto& m : matches) if (m.distance <= th) good.push_back(m);
                return good;
            }
            else {
                // Lowe ratio with cross-check via knn in both directions
                std::vector<std::vector<cv::DMatch>> knn12, knn21;

                if (isFloat) {
                    // FLANN is usually faster for float descriptors
                    cv::FlannBasedMatcher flann(
                        cv::makePtr<cv::flann::KDTreeIndexParams>(4),
                        cv::makePtr<cv::flann::SearchParams>(64));
                    flann.knnMatch(d1, d2, knn12, 2);
                    flann.knnMatch(d2, d1, knn21, 2);
                }
                else {
                    cv::BFMatcher bf(normType);
                    bf.knnMatch(d1, d2, knn12, 2);
                    bf.knnMatch(d2, d1, knn21, 2);
                }

                std::vector<cv::DMatch> good;
                good.reserve(knn12.size());
                for (size_t i = 0; i < knn12.size(); ++i) {
                    if (knn12[i].size() < 2) continue;
                    const auto& m1 = knn12[i][0];
                    const auto& m2 = knn12[i][1];
                    if (m1.distance < ratio * m2.distance) {
                        const auto& inv = knn21[m1.trainIdx];
                        if (!inv.empty() && inv[0].trainIdx == (int)i) good.push_back(m1);
                    }
                }
                return good;
            }
        }

        // ----------------------------------------------------------
        // New matcher + bucketing (recommended for pose estimation)
        // ----------------------------------------------------------
        std::vector<cv::DMatch> Match(const cv::Mat& d1, const cv::Mat& d2,
            const std::vector<cv::KeyPoint>& kpsPrev,
            const std::vector<cv::KeyPoint>& kpsCur,
            const cv::Size& imageSize,
            bool crossCheck = true, float ratio = 0.8f,
            int grid = 8, int perCell = 12) {
            // 1) Robust matching as above (SIFT uses L2; ORB uses Hamming)
            std::vector<cv::DMatch> raw = Match(d1, d2, crossCheck, ratio);
            if (raw.empty()) return raw;

            // 2) Enforce spatial distribution over the (previous) image
            BucketMatches(kpsPrev, kpsCur, imageSize, raw, grid, perCell);
            return raw;
        }

    private:
        int nFeatures_{ 2000 };
        cv::Ptr<cv::Feature2D> sift_;    // SIFT if available
        cv::Ptr<cv::ORB>       orb_;     // fallback

        // Keep at most `perCell` best matches in each cell of a grid over the image.
        // Bucketing by the *previous* keypoint location (kpsPrev[queryIdx]).
        static void BucketMatches(const std::vector<cv::KeyPoint>& kpsPrev,
            const std::vector<cv::KeyPoint>& /*kpsCur*/,
            const cv::Size& imageSize,
            std::vector<cv::DMatch>& matches,
            int grid, int perCell) {
            if (matches.empty() || kpsPrev.empty() || imageSize.area() <= 0) return;

            const int W = std::max(1, imageSize.width);
            const int H = std::max(1, imageSize.height);
            const int cells = grid * grid;

            std::vector<std::vector<cv::DMatch>> buckets(cells);
            buckets.reserve(cells);

            for (const auto& m : matches) {
                if (m.queryIdx < 0 || m.queryIdx >= (int)kpsPrev.size()) continue;
                const cv::Point2f& p = kpsPrev[m.queryIdx].pt;
                int gx = std::min(grid - 1, std::max(0, (int)std::floor(p.x * grid / W)));
                int gy = std::min(grid - 1, std::max(0, (int)std::floor(p.y * grid / H)));
                buckets[gy * grid + gx].push_back(m);
            }

            std::vector<cv::DMatch> spread;
            spread.reserve(matches.size());

            for (auto& cell : buckets) {
                if (cell.empty()) continue;
                std::sort(cell.begin(), cell.end(),
                    [](const cv::DMatch& a, const cv::DMatch& b) { return a.distance < b.distance; });
                if ((int)cell.size() > perCell) cell.resize(perCell);
                spread.insert(spread.end(), cell.begin(), cell.end());
            }

            matches.swap(spread);
        }
    };

} // namespace slam

