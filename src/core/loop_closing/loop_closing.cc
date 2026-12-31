//
// Created by xiang on 25-4-21.
//

#include "core/loop_closing/loop_closing.h"
#include <array>
#include <chrono>
#include <Eigen/Eigenvalues>
#include "core/robust_kernel/huber.h"
#include "common/keyframe.h"
#include "common/loop_candidate.h"
#include "utils/pointcloud_utils.h"

#include <pcl/common/transforms.h>
#include <pcl/kdtree/kdtree_flann.h>
#include <pcl/registration/ndt.h>

#include "core/opti_algo/algo_select.h"
#include "core/robust_kernel/cauchy.h"
#include "core/types/edge_se3.h"
#include "core/types/edge_se3_height_prior.h"
#include "core/types/vertex_se3.h"
#include "io/yaml_io.h"

namespace lightning {

LoopClosing::~LoopClosing() {
    if (options_.online_mode_) {
        kf_thread_.Quit();
    }
}

void LoopClosing::Init(const std::string yaml_path) {
    /// setup miao
    miao::OptimizerConfig config(miao::AlgorithmType::LEVENBERG_MARQUARDT,
                                 miao::LinearSolverType::LINEAR_SOLVER_SPARSE_EIGEN, false);
    config.incremental_mode_ = true;
    optimizer_ = miao::SetupOptimizer<6, 3>(config);

    info_motion_.setIdentity();
    info_motion_.block<3, 3>(0, 0) =
        Mat3d::Identity() * 1.0 / (options_.motion_trans_noise_ * options_.motion_trans_noise_);
    info_motion_.block<3, 3>(3, 3) =
        Mat3d::Identity() * 1.0 / (options_.motion_rot_noise_ * options_.motion_rot_noise_);

    info_loops_.setIdentity();
    info_loops_.block<3, 3>(0, 0) = Mat3d::Identity() * 1.0 / (options_.loop_trans_noise_ * options_.loop_trans_noise_);
    info_loops_.block<3, 3>(3, 3) = Mat3d::Identity() * 1.0 / (options_.loop_rot_noise_ * options_.loop_rot_noise_);

    if (!yaml_path.empty()) {
        YAML_IO yaml(yaml_path);

        options_.loop_kf_gap_ = yaml.GetValue<int>("loop_closing", "loop_kf_gap");
        options_.loop_retry_kf_gap_ =
            YAML::LoadFile(yaml_path)["loop_closing"]["loop_retry_kf_gap"].as<int>(5);
        if (options_.loop_retry_kf_gap_ < 1) throw std::invalid_argument("loop_retry_kf_gap must be positive");
        options_.min_id_interval_ = yaml.GetValue<int>("loop_closing", "min_id_interval");
        options_.closest_id_th_ = yaml.GetValue<int>("loop_closing", "closest_id_th");
        options_.max_range_ = yaml.GetValue<double>("loop_closing", "max_range");
        options_.ndt_score_th_ = yaml.GetValue<double>("loop_closing", "ndt_score_th");
        options_.with_height_ = yaml.GetValue<bool>("loop_closing", "with_height");
        options_.optimize_on_every_keyframe_ =
            YAML::LoadFile(yaml_path)["loop_closing"]["optimize_on_every_keyframe"].as<bool>(true);
    }

    if (options_.online_mode_) {
        LOG(INFO) << "loop closing module is running in online mode";
        kf_thread_.SetProcFunc([this](Keyframe::Ptr kf) { HandleKF(kf); });
        kf_thread_.SetName("handle loop closure");
        kf_thread_.SetMaxSize(std::numeric_limits<size_t>::max());
        kf_thread_.Start();
    }
}

void LoopClosing::AddKF(Keyframe::Ptr kf) {
    if (options_.online_mode_) {
        kf_thread_.AddMessage(kf);
    } else {
        HandleKF(kf);
    }
}

void LoopClosing::HandleKF(Keyframe::Ptr kf) {
    if (kf == last_kf_) {
        return;
    }

    cur_kf_ = kf;
    all_keyframes_.emplace_back(kf);

    // 检测回环候选
    DetectLoopCandidates();

    if (options_.verbose_) {
        LOG(INFO) << "lc: get kf " << cur_kf_->GetID() << " candi: " << candidates_.size();
    }

    // 计算回环位姿
    ComputeLoopCandidates();

    // 位姿图优化
    PoseOptimization();

    last_kf_ = kf;
}

void LoopClosing::DetectLoopCandidates() {
    candidates_.clear();

    auto& kfs_mapping = all_keyframes_;
    Keyframe::Ptr check_first = nullptr;

    if (last_loop_kf_ && (cur_kf_->GetID() - last_loop_kf_->GetID()) <= options_.loop_kf_gap_) {
        LOG(INFO) << "skip because last loop kf: " << last_loop_kf_->GetID();
        return;
    }
    if (last_attempt_kf_ && cur_kf_->GetID() - last_attempt_kf_->GetID() < options_.loop_retry_kf_gap_) {
        return;
    }

    // Search about the latest optimized pose. Do not let an old end of
    // a long trajectory hide a closer historical view of the same scene.
    const auto pose = cur_kf_->GetOptPose();
    double closest = std::min(options_.max_range_, 16.0);
    for (const auto &kf : kfs_mapping) {
        if (cur_kf_->GetID() - kf->GetID() < static_cast<size_t>(std::max(1, options_.closest_id_th_))) break;
        const double gap = (pose.translation() - kf->GetOptPose().translation()).norm();
        if (gap < closest) {
            closest = gap;
            check_first = kf;
        }
    }

    // A single, non-overlapping reference per attempt bounds registration work.
    if (check_first) {
        candidates_.emplace_back(check_first->GetID(), cur_kf_->GetID());
        candidates_.back().Tij_ = check_first->GetOptPose().inverse() * pose;
        last_attempt_kf_ = cur_kf_;
    }

    if (options_.verbose_ && !candidates_.empty()) {
        LOG(INFO) << "lc candi: " << candidates_.size();
    }
}

void LoopClosing::ComputeLoopCandidates() {
    if (candidates_.empty()) {
        return;
    }

    // 执行计算
    std::for_each(candidates_.begin(), candidates_.end(), [this](LoopCandidate& c) { ComputeForCandidate(c); });
    // 保存成功的候选
    std::vector<LoopCandidate> succ_candidates;
    for (const auto& lc : candidates_) {
        LOG(INFO) << "candi " << lc.idx1_ << ", " << lc.idx2_ << " s: " << lc.ndt_score_;
        if (lc.ndt_score_ > options_.ndt_score_th_) {
            succ_candidates.emplace_back(lc);
        }
    }

    if (options_.verbose_) {
        LOG(INFO) << "success: " << succ_candidates.size() << "/" << candidates_.size();
    }

    candidates_.swap(succ_candidates);
}

namespace {
// The optimizer updates world translations additively and local rotations
// on the right. Keep Miao's residual (quaternion vector part, not angle).
class RelativeEdge : public miao::EdgeSE3 {
   public:
    void LinearizeOplus() override {
        const auto &from = static_cast<miao::VertexSE3 *>(vertices_[0])->Estimate();
        const auto &to = static_cast<miao::VertexSE3 *>(vertices_[1])->Estimate();
        const SE3 motion = from.inverse() * to;
        const auto q = (measurement_.so3().inverse() * motion.so3()).unit_quaternion();
        const Mat3d A = measurement_.so3().inverse().matrix();
        const Mat3d R = A * from.so3().inverse().matrix();
        const Mat3d W = q.w() * Mat3d::Identity();
        const Mat3d B = SO3::hat(q.vec());
        jacobian_oplus_xi_.setZero();
        jacobian_oplus_xj_.setZero();
        jacobian_oplus_xi_.topLeftCorner<3, 3>() = -R;
        jacobian_oplus_xj_.topLeftCorner<3, 3>() = R;
        jacobian_oplus_xi_.topRightCorner<3, 3>() = A * SO3::hat(motion.translation());
        jacobian_oplus_xi_.bottomRightCorner<3, 3>() = -0.5 * (W - B) * A;
        jacobian_oplus_xj_.bottomRightCorner<3, 3>() = 0.5 * (W + B);
    }
};

// A direction measurement constrains two attitude axes. Translation,
// yaw and the height of each individual keyframe remain unconstrained.
class UpEdge : public miao::BaseUnaryEdge<3, Vec3d, miao::VertexSE3> {
   public:
    explicit UpEdge(const Vec3d &world_up) : world_up_(world_up) {}

    void ComputeError() override {
        const auto &pose = static_cast<miao::VertexSE3 *>(vertices_[0])->Estimate();
        error_ = pose.so3() * measurement_ - world_up_;
    }

    void LinearizeOplus() override {
        const auto &pose = static_cast<miao::VertexSE3 *>(vertices_[0])->Estimate();
        jacobian_oplus_xi_.setZero();
        jacobian_oplus_xi_.rightCols<3>() = -pose.so3().matrix() * SO3::hat(measurement_);
    }

   private:
    Vec3d world_up_;
};
// Locate a dominant extended vertical plane by voting only for hypotheses.
// Estimate its final (unquantized, 3-D) normal by total least squares.
Vec3d ObserveWall(const PointCloudType &cloud, const Vec3d &up) {
    const Mat3d level = Quatd::FromTwoVectors(up, Vec3d::UnitZ()).toRotationMatrix();
    std::vector<Vec3d> points;
    points.reserve(cloud.size());
    for (const auto &p : cloud) {
        const Vec3d q = level * p.getVector3fMap().cast<double>();
        if (q.z() > 0.25 && q.squaredNorm() > 4 && q.squaredNorm() < 55 * 55) points.emplace_back(q);
    }
    if (points.size() < 55) return Vec3d::Zero();

    constexpr int angles = 60, bins = 192, hypotheses = 12;
    constexpr double spacing = 0.6;
    std::array<Vec3d, angles> axes;
    std::vector<int> histogram(angles * bins, 0);
    for (int k = 0; k < angles; ++k) {
        axes[k] = Vec3d(std::cos(k * M_PI / angles), std::sin(k * M_PI / angles), 0.0);
        for (const auto &q : points) {
            const auto i = static_cast<int>(q.dot(axes[k]) / spacing + bins / 2);
            if (i >= 0 && i < bins) ++histogram[k * bins + i];
        }
    }

    double best = 5.0;
    Vec3d result = Vec3d::Zero();
    for (int k = 0; k < hypotheses; ++k) {
        auto peak = std::max_element(histogram.begin(), histogram.end());
        if (*peak < 42) break;
        const int id = static_cast<int>(peak - histogram.begin());
        *peak = 0;
        Vec3d normal = axes[id / bins];
        double d = (id % bins + 0.5 - bins / 2) * spacing;
        bool valid = true;
        for (double radius : {0.49, 0.32, 0.20, 0.13, 0.09}) {
            Vec3d sum = Vec3d::Zero();
            Mat3d scatter = Mat3d::Zero();
            int count = 0;
            for (const auto &p : points) {
                if (std::abs(normal.dot(p) - d) >= radius) continue;
                ++count;
                sum += p;
                scatter.noalias() += p * p.transpose();
            }
            if (count < 38) {
                valid = false;
                break;
            }
            const Vec3d center = sum / count;
            Eigen::SelfAdjointEigenSolver<Mat3d> fit;
            fit.computeDirect(scatter / count - center * center.transpose());
            const Vec3d n = fit.eigenvectors().col(0);
            if (fit.info() != Eigen::Success || !n.allFinite() || fit.eigenvalues()[1] < 0.12 ||
                std::abs(n.z()) > 0.24 || std::abs(n.dot(normal)) < 0.96) {
                valid = false;
                break;
            }
            normal = n;
            d = center.dot(normal);
        }
        if (!valid || std::abs(d) < 1.2 || std::abs(normal.z()) > 0.13) continue;

        // Require distributed support in both horizontal and vertical directions.
        std::vector<double> along, height, distance;
        std::array<bool, 112> coverage{};
        for (const auto &p : points) {
            const auto e = std::abs(normal.dot(p) - d);
            if (e >= 0.085) continue;
            const auto x = normal.y()*p.x() - normal.x()*p.y();
            coverage[static_cast<int>(x + 56.0)] = true;
            along.push_back(x);
            height.push_back(p.z());
            distance.push_back(e);
        }
        if (along.size() < 45) continue;
        const auto quantile = [](std::vector<double> &data, double f) {
            auto kth = data.begin() + static_cast<size_t>(f * (data.size() - 1));
            std::nth_element(data.begin(), kth, data.end());
            return *kth;
        };
        const double length = quantile(along, 0.95) - quantile(along, 0.05);
        const double rise = quantile(height, 0.95) - quantile(height, 0.05);
        const double support = std::count(coverage.begin(), coverage.end(), true);
        if (length < 8 || rise < 1.5 || support < std::max(8., 0.5 * length)) continue;
        const double score = support * std::min(1., rise / 4) * std::min(1., along.size() / 150.) *
                             (0.04 / std::max(0.04, quantile(distance, 0.8)));
        if (score > best) {
            result = level.transpose() * normal;
            best = score;
        }
    }
    return result;
}

// Compare observed azimuths modulo sign. No distance, absolute orientation,
// orthogonal corners or building dimensions are imposed.
class DirectionEdge : public miao::BaseBinaryEdge<1, double, miao::VertexSE3, miao::VertexSE3> {
   public:
    DirectionEdge(Vec3d first, Vec3d second, Vec3d up) : a_(first), b_(second), up_(up) {}

    void ComputeError() override {
        const SO3 x = static_cast<miao::VertexSE3 *>(vertices_[0])->Estimate().so3();
        const SO3 y = static_cast<miao::VertexSE3 *>(vertices_[1])->Estimate().so3();
        error_(0) = up_.dot((x * a_).cross(y * b_));
    }

    void LinearizeOplus() override {
        const SO3 x = static_cast<miao::VertexSE3 *>(vertices_[0])->Estimate().so3();
        const SO3 y = static_cast<miao::VertexSE3 *>(vertices_[1])->Estimate().so3();
        jacobian_oplus_xi_.setZero();
        jacobian_oplus_xj_.setZero();
        jacobian_oplus_xi_.rightCols<3>() = -(y * b_).cross(up_).transpose() * x.matrix() * SO3::hat(a_);
        jacobian_oplus_xj_.rightCols<3>() = -up_.cross(x * a_).transpose() * y.matrix() * SO3::hat(b_);
    }

   private:
    Vec3d a_, b_, up_;
};


// Bounded 3-D correlation gives NDT a capture range larger than one cell.
// Work in the reference frame. No preferred world direction or ground model.
bool SeedTranslation(const PointCloudType &target, const PointCloudType &source, Mat4f &guess) {
    constexpr int width = 56;
    constexpr int margin = 6;
    constexpr float cell = 2.0f;
    std::vector<uint8_t> occupied(width * width * width, 0);
    const auto index = [=](const Vec3f &p, int padding) {
        const Vec3f q = p * (1.f / cell) + Vec3f::Constant(width / 2);
        if (!q.allFinite() || q.minCoeff() < padding || q.maxCoeff() >= width - padding) return -1;
        return static_cast<int>(q.x()) + width * (static_cast<int>(q.y()) + width * static_cast<int>(q.z()));
    };
    for (const auto &point : target) {
        const int id = index(point.getVector3fMap(), 0);
        if (id >= 0) occupied[id] = 1;
    }
    std::vector<int> keys;
    for (const auto &point : source) {
        const Vec3f predicted = guess.block<3, 3>(0, 0) * point.getVector3fMap() + guess.block<3, 1>(0, 3);
        const int id = index(predicted, margin);
        if (id >= 0) keys.push_back(id);
    }
    std::sort(keys.begin(), keys.end());
    keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
    if (keys.size() < 24) return false;

    float best = 0;
    Vec3f offset = Vec3f::Zero();
    for (int z = -margin; z <= margin; ++z) {
        for (int y = -margin; y <= margin; ++y) {
            for (int x = -margin; x <= margin; ++x) {
                const int d2 = x*x + y*y + z*z;
                if (d2 > margin * margin) continue;
                const int delta = x + width * (y + width * z);
                int hits = 0;
                for (int key : keys) hits += occupied[key + delta];
                const float score = static_cast<float>(hits) / keys.size() - 0.002f * d2;
                if (score > best) {
                    best = score;
                    offset = cell * Vec3f(x, y, z);
                }
            }
        }
    }
    if (best < 0.20f) return false;
    guess.block<3, 1>(0, 3) += offset;
    LOG(INFO) << "seed cells " << keys.size() << ", best " << best << " shift " << offset.transpose();
    return true;
}
}  // namespace

void LoopClosing::ComputeForCandidate(lightning::LoopCandidate& c) {
    LOG(INFO) << "aligning " << c.idx1_ << " with " << c.idx2_;
    const auto &ref = all_keyframes_.at(c.idx1_);
    const auto &query = all_keyframes_.at(c.idx2_);
    const SE3 frame = ref->GetOptPose().inverse();
    const auto source = query->GetCloud();
    c.ndt_score_ = 0;
    if (!source || source->empty()) return;

    // The target must not include the query or its immediate neighbors.
    CloudPtr target(new PointCloudType);
    const int center = static_cast<int>(ref->GetID());
    const int limit = static_cast<int>(query->GetID()) - std::max(2, options_.closest_id_th_ / 2);
    for (int i = center - 8; i <= center + 8; ++i) {
        if (i < 0 || i > limit) continue;
        const auto &kf = all_keyframes_.at(i);
        const auto cloud = kf->GetCloud();
        if (!cloud || cloud->empty()) continue;
        PointCloudType local;
        const SE3 relative = frame * kf->GetOptPose();
        pcl::transformPointCloud(*cloud, local, relative.matrix());
        *target += local;
    }
    Mat4f guess = c.Tij_.matrix().cast<float>();
    if (target->empty() || !guess.allFinite() || !SeedTranslation(*target, *source, guess)) return;

    PointCloudType output;
    double score = 0;
    for (float size : {3.0f, 1.5f, 1.0f}) {
        auto fixed = VoxelGrid(target, size * 0.10f);
        auto moving = VoxelGrid(source, size * 0.25f);
        if (fixed->size() < 60 || moving->size() < 30) return;
        pcl::NormalDistributionsTransform<PointType, PointType> ndt;
        ndt.setTransformationEpsilon(0.002);
        ndt.setStepSize(0.4);
        ndt.setMaximumIterations(24);
        ndt.setResolution(size);
        ndt.setInputTarget(fixed);
        ndt.setInputSource(moving);
        ndt.align(output, guess);
        guess = ndt.getFinalTransformation();
        score = ndt.getTransformationProbability();
        if (!guess.allFinite() || !std::isfinite(score) || !ndt.hasConverged()) return;
    }
    const Quatd q(guess.block<3, 3>(0, 0).cast<double>());
    const Vec3d t = guess.block<3, 1>(0, 3).cast<double>();
    if (!q.coeffs().allFinite() || std::abs(q.norm()-1) > 1e-3) return;
    const SE3 fit(q.normalized(), t);
    const auto correction = c.Tij_.inverse() * fit;
    LOG(INFO) << "relative correction " << correction.translation().transpose()
              << ", rotation " << correction.so3().log().norm();
    const double budget = std::min(15.0, 1.0 + 0.065 * (query->GetID() - ref->GetID()));
    if (correction.so3().log().norm() > 0.45 || correction.translation().norm() > budget) return;
    // NDT can align a small patch on the wrong part of a long facade.
    // Test the fit against a different sweep, outside both registration
    // inputs, using its short relative odometry from the query frame.
    if (score <= options_.ndt_score_th_ || query->GetID() == 0) return;
    const auto &previous = all_keyframes_.at(query->GetID() - 1);
    if (!previous->GetCloud() || previous->GetCloud()->empty()) return;
    const SE3 check = fit * (query->GetLIOPose().inverse() * previous->GetLIOPose());
    auto fixed = VoxelGrid(target, 0.15f);
    auto other = VoxelGrid(previous->GetCloud(), 0.5f);
    if (fixed->empty() || other->size() < 30) return;
    pcl::KdTreeFLANN<PointType> index;
    index.setInputCloud(fixed);
    std::vector<int> ids(1);
    std::vector<float> distances(1);
    size_t near = 0;
    PointType test{};
    const Mat3f rotation = check.so3().matrix().cast<float>();
    const Vec3f translation = check.translation().cast<float>();
    for (const auto &p : *other) {
        test.getVector3fMap() = rotation * p.getVector3fMap() + translation;
        if (test.getVector3fMap().allFinite() && index.nearestKSearch(test, 1, ids, distances) == 1 &&
            distances[0] < 0.25f) ++near;
    }
    LOG(INFO) << "neighbor support " << near << "/" << other->size();
    // At least two thirds of distinct half-metre voxels must agree
    // within half of the finest NDT cell. Sparse overlap can retry later.
    if (3 * near < 2 * other->size()) return;
    c.Tij_ = fit;
    c.ndt_score_ = score;
}

void LoopClosing::ObserveDirections() {
    const size_t id = cur_kf_->GetID();
    const auto cloud = cur_kf_->GetCloud();
    if (!cloud || cur_kf_->GetBodyUp().squaredNorm() < 0.99) return;
    const Vec3d up = -all_keyframes_.front()->GetState().grav_.vec_.normalized();
    const SO3 attitude = cur_kf_->GetLIOPose().so3();
    const Vec3d n = ObserveWall(*cloud, attitude.inverse() * up);
    if (n.isZero()) return;
    Vec3d direction = attitude * n;
    direction -= up * up.dot(direction);
    direction.normalize();

    // Isolated or unstable detections do not establish directions.
    int neighbors = 0;
    for (auto it = walls_.rbegin(); it != walls_.rend() && id - it->frame <= 8; ++it) {
        if (std::abs(it->direction.dot(direction)) > std::cos(1.2 * M_PI / 180.)) ++neighbors;
    }
    walls_.push_back({id, n, direction, neighbors >= 2});
    if (neighbors < 2) return;
    for (const auto &prev : walls_) {
        if (!prev.stable || prev.frame >= id || std::abs(prev.direction.dot(direction)) < std::cos(6.0 * M_PI / 180.)) continue;
        auto e = std::make_shared<DirectionEdge>(prev.normal, n, up);
        e->SetVertex(0, optimizer_->GetVertex(prev.frame));
        e->SetVertex(1, optimizer_->GetVertex(id));
        e->SetMeasurement(0.0);
        constexpr double uncertainty = 0.45 * M_PI / 180.;
        e->SetInformation(Mat1d::Identity() / (uncertainty * uncertainty));
        auto kernel = std::make_shared<miao::RobustKernelHuber>();
        kernel->SetDelta(2.);
        e->SetRobustKernel(kernel);
        optimizer_->AddEdge(e);
        LOG(INFO) << "matched wall direction " << prev.frame << " -> " << id;
        break;
    }
}

void LoopClosing::PoseOptimization() {
    auto v = std::make_shared<miao::VertexSE3>();
    v->SetId(cur_kf_->GetID());
    v->SetEstimate(cur_kf_->GetOptPose());
    v->SetFixed(cur_kf_->GetID() == 0);

    optimizer_->AddVertex(v);
    kf_vert_.emplace_back(v);

    /// 上一个关键帧的运动约束
    /// TODO 3D激光最好是跟前面多个帧都有关联

    for (int i = 1; i < 3; i++) {
        int id = cur_kf_->GetID() - i;
        if (id >= 0) {
            auto last_kf = all_keyframes_[id];
            auto e = std::make_shared<RelativeEdge>();
            e->SetVertex(0, optimizer_->GetVertex(last_kf->GetID()));
            e->SetVertex(1, v);

            SE3 motion = last_kf->GetLIOPose().inverse() * cur_kf_->GetLIOPose();
            e->SetMeasurement(motion);
            e->SetInformation(info_motion_);
            optimizer_->AddEdge(e);
        }
    }

    const Vec3d body_up = cur_kf_->GetBodyUp();
    if (body_up.squaredNorm() > 0.99) {
        const Vec3d reference = -all_keyframes_.front()->GetState().grav_.vec_.normalized();
        // Attribute the integrated direction to the nearest observed pose
        // at the actual time midpoint, even for irregular keyframe spacing.
        const double middle = cur_kf_->GetUpTime();
        size_t i = cur_kf_->GetID();
        while (i > 0 && all_keyframes_[i - 1]->GetState().timestamp_ + all_keyframes_[i]->GetState().timestamp_ > 2.0 * middle) --i;
        const auto &center = all_keyframes_[i];
        const Vec3d centered = center->GetLIOPose().so3().inverse() * (cur_kf_->GetLIOPose().so3() * body_up);
        auto g = std::make_shared<UpEdge>(reference);
        g->SetVertex(0, optimizer_->GetVertex(i));
        g->SetMeasurement(centered);
        constexpr double sigma = 4.5 * M_PI / 180.0;
        g->SetInformation(Mat3d::Identity() / (sigma * sigma));
        auto kernel = std::make_shared<miao::RobustKernelCauchy>();
        kernel->SetDelta(3.0);
        g->SetRobustKernel(kernel);
        optimizer_->AddEdge(g);
    }

    ObserveDirections();

    if (options_.with_height_) {
        /// 高度约束
        auto e = std::make_shared<miao::EdgeHeightPrior>();
        e->SetVertex(0, v);
        e->SetMeasurement(0);
        e->SetInformation(Mat1d::Identity() * 1.0 / (options_.height_noise_ * options_.height_noise_));
        optimizer_->AddEdge(e);
    }

    /// 回环的约束
    for (auto& c : candidates_) {
        auto e = std::make_shared<RelativeEdge>();
        e->SetVertex(0, optimizer_->GetVertex(c.idx1_));
        e->SetVertex(1, optimizer_->GetVertex(c.idx2_));
        e->SetMeasurement(c.Tij_);
        e->SetInformation(info_loops_);

        auto rk = std::make_shared<miao::RobustKernelCauchy>();
        rk->SetDelta(options_.rk_loop_th_);
        e->SetRobustKernel(rk);

        optimizer_->AddEdge(e);
        edge_loops_.emplace_back(e);
    }

    if (optimizer_->GetEdges().empty()) {
        return;
    }

    // Odometry-only vertices already start at the relative-pose solution.
    if (!options_.optimize_on_every_keyframe_ && candidates_.empty()) {
        return;
    }

    optimizer_->InitializeOptimization();
    optimizer_->SetVerbose(false);

    std::vector<SE3> before_solve;
    before_solve.reserve(kf_vert_.size());
    for (const auto& vertex : kf_vert_) before_solve.push_back(vertex->Estimate());
    if (!candidates_.empty()) {
        // Give a geometrically consistent revisit a chance to pull the graph
        // into the inlier basin before applying the normal robust cutoff.
        for (auto &e : edge_loops_) {
            if (e->Level() == 0 && e->GetRobustKernel()) e->GetRobustKernel()->SetDelta(32.0);
        }
        optimizer_->Optimize(36);
        for (auto &e : edge_loops_) {
            if (e->Level() == 0 && e->GetRobustKernel()) e->GetRobustKernel()->SetDelta(options_.rk_loop_th_);
        }
    }
    optimizer_->Optimize(20);
    /// remove outliers
    int cnt_outliers = 0;
    bool rejected = false;
    for (auto& e : edge_loops_) {
        if (e->Level() != 0) {
            ++cnt_outliers;
            continue;
        }
        if (e->GetRobustKernel() == nullptr) {
            continue;
        }

        if (!std::isfinite(e->Chi2()) || e->Chi2() > e->GetRobustKernel()->Delta()) {
            e->SetLevel(1);
            rejected = true;
            cnt_outliers++;
        } else {
            e->SetRobustKernel(nullptr);
        }
    }

    // Publish/export a solution that no longer contains the rejected constraints.
    if (rejected) {
        // Avoid retaining the free graph's gauge shift from a rejected solve.
        for (size_t i = 0; i < kf_vert_.size(); ++i) kf_vert_[i]->SetEstimate(before_solve[i]);
        optimizer_->InitializeOptimization();
        optimizer_->Optimize(20);
    }
    for (const auto& e : edge_loops_) {
        if (e->Level() == 0 && e->GetVertex(1)->GetId() == cur_kf_->GetID()) {
            last_loop_kf_ = cur_kf_;
            break;
        }
    }

    if (options_.verbose_) {
        LOG(INFO) << "loop outliers: " << cnt_outliers << "/" << edge_loops_.size();
    }

    /// get results
    for (auto& vert : kf_vert_) {
        SE3 pose = vert->Estimate();
        all_keyframes_[vert->GetId()]->SetOptPose(pose);
    }

    if (loop_cb_) {
        loop_cb_();
    }

    LOG(INFO) << "optimize finished, loops: " << edge_loops_.size();

    // LOG(INFO) << "lc: cur kf " << cur_kf_->GetID() << ", opt: " << cur_kf_->GetOptPose().translation().transpose()
    //           << ", lio: " << cur_kf_->GetLIOPose().translation().transpose();
}

}  // namespace lightning
