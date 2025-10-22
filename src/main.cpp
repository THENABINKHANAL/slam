#include "slam/System.h"
#include <iostream>
#include <string>
#include <cstdlib>
#include <opencv2/core.hpp>

int main(int argc, char** argv) {
    using namespace slam;

    // ============================
    // ==== EDIT DEFAULTS HERE ====
    // ============================
    const std::string kDefaultVideoPath =
        //"C:/Users/Public/digital_forestry/gaussian_splat/video/Red_Pine_shorter_flight_path1.mp4";
        "C:/Users/Public/digital_forestry/gaussian_splat/video/Red_Pine_shorter_flight_path1_720p.mp4";
        //"C:/Users/Public/digital_forestry/gaussian_splat/video/rgbd_dataset_freiburg2_xyz_validation-rgb.avi";
        //"C:/Users/Public/digital_forestry/gaussian_splat/video/rgbd_dataset_freiburg2_xyz_validation-rgb_5.mp4";
        //"C:/Users/Public/digital_forestry/gaussian_splat/video/rgbd_dataset_freiburg2_xyz_validation-rgb_10.mp4";
        //"C:/Users/Public/digital_forestry/gaussian_splat/video/rgbd_dataset_freiburg2_xyz_validation-rgb_30.mp4";

    // Default intrinsics (pixels)
    constexpr double kDefaultFx = 517.3;
    constexpr double kDefaultFy = 516.5;
    constexpr double kDefaultCx = 318.6;
    constexpr double kDefaultCy = 255.3;

    // Default distortion (assume zero) -> [k1 k2 p1 p2 k3]
    const cv::Mat kDefaultDist = (cv::Mat_<double>(1, 5) << 0, 0, 0, 0, 0);

    // Default tracker tuning
    constexpr int    kDefaultNFeatures = 20000;
    constexpr int    kDefaultMinInitMatches = 20;
    constexpr int    kDefaultMinPnPInliers = 30;
    constexpr double kDefaultPnPReprojTh = 3.0;
    constexpr int    kDefaultKfInlierDrop = 25;
    constexpr int    kDefaultBAWindow = 7;
    // ============================
    // ===== END DEFAULTS =========
    // ============================

    auto parse_double = [](const char* s, double fallback) -> double {
        try { return std::stod(std::string(s)); }
        catch (...) { return fallback; }
    };

    // Build config from defaults first
    SystemConfig cfg;
    cfg.K.fx = kDefaultFx; cfg.K.fy = kDefaultFy;
    cfg.K.cx = kDefaultCx; cfg.K.cy = kDefaultCy;
    cfg.K.distCoeffs = kDefaultDist.clone();
    cfg.saveVideo = true;
    cfg.showWindow = false;

    cfg.tracker.nFeatures = kDefaultNFeatures;
    cfg.tracker.minInitMatches = kDefaultMinInitMatches;
    cfg.tracker.minPnPInliers = kDefaultMinPnPInliers;
    cfg.tracker.pnpReprojThresh = kDefaultPnPReprojTh;
    cfg.tracker.kfInlierDrop = kDefaultKfInlierDrop;
    cfg.tracker.baWindow = kDefaultBAWindow;

    // Determine source: default video, overridden by CLI if provided
    std::string source = kDefaultVideoPath;

    // Help
    if (argc >= 2 && (std::string(argv[1]) == "-h" || std::string(argv[1]) == "--help")) {
        std::cout <<
            "Usage:\n"
            "  slam_app <video_path> [fx fy cx cy [k1 k2 p1 p2 k3]]\n"
            "  slam_app <video_path> --calib calib.yaml\n\n"
            "Examples:\n"
            "  slam_app data/vid.mp4\n"
            "  slam_app data/vid.mp4 1000 1000 960 540\n"
            "  slam_app data/vid.mp4 1000 1000 960 540 0.01 -0.02 0 0 0.001\n"
            "  slam_app data/vid.mp4 --calib calib.yaml\n\n"
            "Defaults (edit in main.cpp):\n"
            "  Video:       " << kDefaultVideoPath << "\n"
            "  Intrinsics:  fx=" << kDefaultFx << " fy=" << kDefaultFy
            << " cx=" << kDefaultCx << " cy=" << kDefaultCy << "\n"
            "  Distortion:  k1=0 k2=0 p1=0 p2=0 k3=0 (override via CLI or --calib)\n"
            "  Tracker:     nFeatures=" << kDefaultNFeatures
            << " minInitMatches=" << kDefaultMinInitMatches
            << " minPnPInliers=" << kDefaultMinPnPInliers
            << " pnpReprojThresh=" << kDefaultPnPReprojTh
            << " kfInlierDrop=" << kDefaultKfInlierDrop
            << " baWindow=" << kDefaultBAWindow << "\n";
        return 0;
    }

    // Parse args
    if (argc >= 2) {
        source = argv[1];
    }

    // Two parsing modes:
    // A) Numeric intrinsics/distortion after video path
    // B) --calib calib.yaml
    bool used_yaml = false;
    if (argc >= 3 && std::string(argv[2]) == std::string("--calib")) {
        if (argc < 4) {
            std::cerr << "[ERROR] --calib requires a path: slam_app <video> --calib calib.yaml\n";
            return 1;
        }
        const std::string calib = argv[3];
        cv::FileStorage fs(calib, cv::FileStorage::READ);
        if (!fs.isOpened()) {
            std::cerr << "[ERROR] Could not open calibration file: " << calib << "\n";
            return 1;
        }
        cv::Mat K, dist;
        fs["camera_matrix"] >> K;
        fs["distortion_coefficients"] >> dist;
        fs.release();

        if (K.empty() || K.rows != 3 || K.cols != 3) {
            std::cerr << "[ERROR] Invalid camera_matrix in " << calib << "\n";
            return 1;
        }
        cfg.K.fx = K.at<double>(0, 0);
        cfg.K.fy = K.at<double>(1, 1);
        cfg.K.cx = K.at<double>(0, 2);
        cfg.K.cy = K.at<double>(1, 2);

        if (dist.empty()) {
            std::cerr << "[WARN] No distortion_coefficients found; using zeros.\n";
            cfg.K.distCoeffs = kDefaultDist.clone();
        }
        else {
            // Accept 1x5, 1x8, or Nx1
            if (dist.total() < 5) {
                std::cerr << "[WARN] distortion_coefficients has <5 terms; padding with zeros.\n";
                cv::Mat d5 = cv::Mat::zeros(1, 5, CV_64F);
                for (int i = 0; i < dist.total(); ++i) d5.at<double>(i) = dist.at<double>(i);
                cfg.K.distCoeffs = d5;
            }
            else if (dist.cols == 1) {
                cfg.K.distCoeffs = dist.t(); // make row vector
            }
            else {
                cfg.K.distCoeffs = dist;
            }
        }
        used_yaml = true;
    }
    else {
        // Numeric path: fx fy cx cy [k1 k2 p1 p2 k3]
        if (argc >= 6) {
            cfg.K.fx = parse_double(argv[2], cfg.K.fx);
            cfg.K.fy = parse_double(argv[3], cfg.K.fy);
            cfg.K.cx = parse_double(argv[4], cfg.K.cx);
            cfg.K.cy = parse_double(argv[5], cfg.K.cy);
        }
        if (argc >= 11) {
            cv::Mat d = (cv::Mat_<double>(1, 5) <<
                parse_double(argv[6], 0.0),  // k1
                parse_double(argv[7], 0.0),  // k2
                parse_double(argv[8], 0.0),  // p1
                parse_double(argv[9], 0.0),  // p2
                parse_double(argv[10], 0.0)  // k3
                );
            cfg.K.distCoeffs = d.clone();
        }
    }

    // Echo effective configuration
    std::cout << "Source (video): " << source << "\n";
    std::cout << "Intrinsics: fx=" << cfg.K.fx << " fy=" << cfg.K.fy
        << " cx=" << cfg.K.cx << " cy=" << cfg.K.cy << "\n";
    if (used_yaml) {
        std::cout << "Distortion (from YAML): " << cfg.K.distCoeffs << "\n";
    }
    else {
        std::cout << "Distortion (CLI/default): " << cfg.K.distCoeffs << "\n";
    }
    std::cout << "Tracker: nFeatures=" << cfg.tracker.nFeatures
        << " minInitMatches=" << cfg.tracker.minInitMatches
        << " minPnPInliers=" << cfg.tracker.minPnPInliers
        << " pnpReprojThresh=" << cfg.tracker.pnpReprojThresh
        << " kfInlierDrop=" << cfg.tracker.kfInlierDrop
        << " baWindow=" << cfg.tracker.baWindow << "\n";

    MonoSLAM sys(cfg);

    try {
        sys.RunVideo(source);
        sys.SaveTUM("trajectory.txt");
        sys.SavePLY("map.ply");
        sys.SaveCamerasPLYAll("camera.ply");
        std::cout << "Saved trajectory.txt and map.ply\n";
    }
    catch (const std::exception& e) {
        std::cerr << "[ERROR] " << e.what() << std::endl;
    }

    return 0;
}
