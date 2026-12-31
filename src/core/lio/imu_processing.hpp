#pragma once

#ifndef FASTER_LIO_IMU_PROCESSING_H
#define FASTER_LIO_IMU_PROCESSING_H

#include <glog/logging.h>
#include <algorithm>
#include <cmath>
#include <deque>
#include <fstream>
#include <iostream>
#include <vector>

#include "common/eigen_types.h"
#include "common/measure_group.h"
#include "common/point_def.h"
#include "core/lio/eskf.hpp"
#include "core/lio/imu_filter.h"
#include "core/lio/pose6d.h"
#include "utils/timer.h"

namespace lightning {

/// IMU处理类
class ImuProcess {
   public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    ImuProcess();
    ~ImuProcess();

    void Reset();
    void SetExtrinsic(const Vec3d &transl, const Mat3d &rot);
    void SetGyrCov(const Vec3d &scaler);
    void SetAccCov(const Vec3d &scaler);
    void SetGyrBiasCov(const Vec3d &b_g);
    void SetAccBiasCov(const Vec3d &b_a);

    void Process(const MeasureGroup &meas, ESKF &kf_state, CloudPtr &scan);

    bool IsIMUInited() const { return imu_need_init_ == false; }
    void SetUseIMUFilter(bool enabled) { use_imu_filter_ = enabled; }
    bool UseIMUFilter() const { return use_imu_filter_; }

    double MissingDuration() const { return uncovered_; }
    double GetMeanAccNorm() const { return mean_acc_.norm(); }
    // A stationary IMU must cancel the gravity magnitude stored by the filter.
    double AccelScale() const { return S2::length_ / GetMeanAccNorm(); }

    // No IMU sample constrains the motion in a missing interval. Extrapolate
    // at the current 3-D velocity instead of integrating the first returning
    // acceleration or angular rate over the entire outage. Only a short
    // bracketed gap may supply a heading estimate. Restore the motion model.
    static constexpr double max_interval_ = 0.1;
    // A sub-cycle interruption still has a useful current velocity estimate.
    static constexpr double velocity_window_min_ = 0.2;
    Vec3d Advance(ESKF &filter, double dt, const Vec3d &gyro, const Vec3d &acc, bool missing = false,
                  const Vec3d &bridge = Vec3d::Zero()) const {
        if (missing || dt > max_interval_) {
            const bool previous = filter.ConstantVelocity();
            filter.SetConstantVelocity(true);
            const Vec3d coast = filter.GetX().bg_ + bridge;
            // Do not assign a single missing sample the variance of a
            // multi-second integration step. Propagate the bias and velocity
            // uncertainty over bounded steps just as for covered intervals.
            const int steps = dt < velocity_window_min_ ? 1 :
                              static_cast<int>(std::clamp(std::ceil(dt / 0.025), 1.0, 128.0));
            for (int i = 0; i < steps; ++i) filter.Predict(dt / steps, Q_, coast, Vec3d::Zero());
            filter.SetConstantVelocity(previous);
            return bridge;
        }
        filter.Predict(dt, Q_, gyro, acc);
        return gyro - filter.GetX().bg_;
    }

    // Independent hypothesis for a long period without LiDAR corrections.
    // Use two corrected endpoints only when their baseline is recent.
    bool CoastEstimate(double stamp, Vec3d &position, Vec3d &velocity) const {
        if (uncovered_ > 0 || positions_.size() < 2) return false;
        const auto &a = positions_.front();
        const auto &b = positions_.back();
        const double dt = stamp - b.time;
        const double baseline = b.time - a.time;
        if (dt < 0.5 || baseline < velocity_window_min_ || baseline > 1.5) return false;
        velocity = (b.value - a.value) / baseline;
        position = b.value + dt * velocity;
        return position.allFinite() && velocity.allFinite();
    }

    // Keep only corrected LiDAR positions; intermediate IMU-only predictions
    // cannot provide independent evidence of velocity across a sample outage.
    void RecordCorrection(ESKF &filter) {
        if (filter.ConstantVelocity()) {
            uncovered_ = 0.0;
            return;
        }
        auto state = filter.GetX();
        const double t = state.timestamp_;
        if (!positions_.empty() && positions_.back().time >= t) positions_.clear();
        while (positions_.size() >= 2 && positions_[1].time <= t - 0.65) positions_.pop_front();
        // A long interval with no position updates can leave a velocity
        // error even with gyro coverage. Blend the corrected displacement
        // back into velocity, retaining the instantaneous estimate at the
        // normal scan rate. Handle missing IMU coverage separately.
        const double gap = positions_.empty() ? 0.0 : t - positions_.back().time;
        const double interval = uncovered_ > 0 ? uncovered_ : std::max(0.0, gap - 0.3);
        if (interval >= velocity_window_min_ && !positions_.empty()) {
            const double dt = t - positions_.front().time;
            if (dt >= velocity_window_min_) {
                const Vec3d measured = (state.pos_ - positions_.front().value) / dt;
                const double weight = std::min(1.0, interval / dt);
                if (measured.allFinite()) {
                    state.vel_ += weight * (measured - state.vel_);
                    filter.ChangeX(state);
                }
            }
        }
        positions_.push_back({t, state.pos_});
        uncovered_ = 0.0;
    }

    // Specific force integrated in the odometry frame is delta-v minus
    // gravity times duration. Use corrected velocities at BOTH ends so
    // acceleration while walking or turning is not mistaken for tilt.
    Vec3d ObserveUp(const NavState &state, double *midpoint = nullptr) {
        const double t = state.timestamp_;
        if (!force_window_.empty() && t <= force_window_.back().time) force_window_.clear();
        force_window_.push_back({t, impulse_ - state.vel_});
        while (force_window_.size() > 1 && force_window_[1].time <= t - 5.0) force_window_.pop_front();
        const auto &first = force_window_.front();
        const double dt = t - first.time;
        if (dt < 4.0 || dt > 8.0) return Vec3d::Zero();
        const Vec3d up = (force_window_.back().value - first.value) / dt;
        if (!up.allFinite() || std::abs(up.norm() - S2::length_) > 0.5) return Vec3d::Zero();
        if (midpoint) *midpoint = first.time + 0.5 * dt;
        return state.rot_.inverse() * up.normalized();
    }

    Eigen::Matrix<double, 12, 12> Q_;
    Vec3d cov_acc_;
    Vec3d cov_gyr_;
    Vec3d cov_acc_scale_;
    Vec3d cov_gyr_scale_;
    Vec3d cov_bias_gyr_;
    Vec3d cov_bias_acc_;

   private:
    void IMUInit(const MeasureGroup &meas, ESKF &kf_state, int &N);
    void UndistortPcl(const MeasureGroup &meas, ESKF &kf_state, CloudPtr &pcl_out);

    static inline constexpr int max_init_count_ = 20;

    lightning::IMUPtr last_imu_ = nullptr;

    // Absolute IMU knots, retained briefly across overlapping sweeps.
    std::deque<Pose6D> imu_pose_;
    struct VelocitySample {
        double time;
        Vec3d value;
    };
    Vec3d impulse_ = Vec3d::Zero();
    std::deque<VelocitySample> force_window_, positions_;
    double uncovered_ = 0.;
    Mat3d R_lidar_imu_ = Mat3d ::Identity();
    Vec3d t_lidar_mu_ = Vec3d ::Zero();
    Vec3d mean_acc_ = Vec3d::Zero();
    Vec3d mean_gyr_ = Vec3d::Zero();

    double last_lidar_end_time_ = 0;
    int init_iter_num_ = 1;
    bool b_first_frame_ = true;
    bool imu_need_init_ = true;

    bool use_imu_filter_ = true;
};

inline ImuProcess::ImuProcess() : b_first_frame_(true), imu_need_init_(true) {
    init_iter_num_ = 1;
    Q_.setZero();
    Q_.diagonal() << 1e-4, 1e-4, 1e-4, 1e-4, 1e-4, 1e-4, 1e-5, 1e-5, 1e-5, 1e-5, 1e-5, 1e-5;
    cov_acc_ = Vec3d(0.1, 0.1, 0.1);
    cov_gyr_ = Vec3d(0.1, 0.1, 0.1);
    cov_bias_gyr_ = Vec3d(0.0001, 0.0001, 0.0001);
    cov_bias_acc_ = Vec3d(0.0001, 0.0001, 0.0001);
    mean_acc_ = Vec3d(0, 0, -1.0);
    mean_gyr_ = Vec3d(0, 0, 0);
    last_imu_.reset(new lightning::IMU());
}

inline ImuProcess::~ImuProcess() {}

inline void ImuProcess::Reset() {
    mean_acc_ = Vec3d(0, 0, -1.0);
    mean_gyr_ = Vec3d(0, 0, 0);

    imu_need_init_ = true;
    init_iter_num_ = 1;
    imu_pose_.clear();
    impulse_.setZero();
    force_window_.clear();
    positions_.clear();
    uncovered_ = 0.0;
    last_lidar_end_time_ = 0;
    last_imu_.reset(new lightning::IMU());
}

inline void ImuProcess::SetExtrinsic(const Vec3d &transl, const Mat3d &rot) {
    t_lidar_mu_ = transl;
    R_lidar_imu_ = rot;
}

inline void ImuProcess::SetGyrCov(const Vec3d &scaler) { cov_gyr_scale_ = scaler; }

inline void ImuProcess::SetAccCov(const Vec3d &scaler) { cov_acc_scale_ = scaler; }

inline void ImuProcess::SetGyrBiasCov(const Vec3d &b_g) { cov_bias_gyr_ = b_g; }

inline void ImuProcess::SetAccBiasCov(const Vec3d &b_a) { cov_bias_acc_ = b_a; }

inline void ImuProcess::IMUInit(const MeasureGroup &meas, ESKF &kf_state, int &N) {
    /** 1. initializing the gravity_, gyro bias, acc and gyro covariance
     ** 2. normalize the acceleration measurenments to unit gravity_ **/

    Vec3d cur_acc, cur_gyr;

    if (b_first_frame_) {
        Reset();
        N = 1;
        b_first_frame_ = false;
        const auto &imu_acc = meas.imu_.front()->linear_acceleration;
        const auto &gyr_acc = meas.imu_.front()->angular_velocity;
        mean_acc_ = imu_acc;
        mean_gyr_ = gyr_acc;
    }

    for (const auto &imu : meas.imu_) {
        const auto &imu_acc = imu->linear_acceleration;
        const auto &gyr_acc = imu->angular_velocity;
        cur_acc = imu_acc;
        cur_gyr = gyr_acc;

        mean_acc_ += (cur_acc - mean_acc_) / N;
        mean_gyr_ += (cur_gyr - mean_gyr_) / N;

        cov_acc_ =
            cov_acc_ * (N - 1.0) / N + (cur_acc - mean_acc_).cwiseProduct(cur_acc - mean_acc_) * (N - 1.0) / (N * N);
        cov_gyr_ =
            cov_gyr_ * (N - 1.0) / N + (cur_gyr - mean_gyr_).cwiseProduct(cur_gyr - mean_gyr_) * (N - 1.0) / (N * N);

        N++;
    }

    auto init_state = kf_state.GetX();
    init_state.timestamp_ = meas.imu_.back()->timestamp;
    init_state.grav_ = S2(-mean_acc_);
    init_state.bg_ = mean_gyr_;
    init_state.offset_t_lidar_ = t_lidar_mu_;
    init_state.offset_R_lidar_ = R_lidar_imu_;
    kf_state.ChangeX(init_state);

    auto init_P = kf_state.GetP();
    init_P.setIdentity();
    init_P(6, 6) = init_P(7, 7) = init_P(8, 8) = 0.00001;
    init_P(9, 9) = init_P(10, 10) = init_P(11, 11) = 0.00001;
    init_P(15, 15) = init_P(16, 16) = init_P(17, 17) = 0.0001;
    init_P(18, 18) = init_P(19, 19) = init_P(20, 20) = 0.001;
    init_P(21, 21) = init_P(22, 22) = 0.00001;
    kf_state.ChangeP(init_P);

    last_imu_ = meas.imu_.back();
}

inline void ImuProcess::UndistortPcl(const MeasureGroup &meas, ESKF &kf_state, CloudPtr &pcl_out) {
    const auto start = kf_state.GetX();
    const double anchor = last_lidar_end_time_ > 0 ? last_lidar_end_time_ : start.timestamp_;
    const double end = meas.lidar_end_time_;
    if (!std::isfinite(end) || end <= anchor) {
        LOG(WARNING) << "Discard non-advancing scan end";
        return;
    }

    // Keep the previous motion in the corrected scan frame. Only the world
    // frame changes at a LiDAR update; relative motion must stay continuous.
    while (imu_pose_.size() > 1 && imu_pose_[1].offset_time <= anchor - 0.5) {
        imu_pose_.pop_front();
    }
    if (!imu_pose_.empty()) {
        const auto prev = imu_pose_.back();
        const Mat3d correction = start.rot_.matrix() * prev.rot.transpose();
        for (auto &knot : imu_pose_) {
            knot.rot = correction * knot.rot;
            knot.pos = start.pos_ + correction * (knot.pos - prev.pos);
            knot.vel = correction * knot.vel;
        }
        imu_pose_.back().vel = start.vel_;
    } else {
        imu_pose_.emplace_back(anchor, Vec3d::Zero(), Vec3d::Zero(), start.vel_, start.pos_, start.rot_.matrix());
    }

    Q_.block<3, 3>(0, 0).diagonal() = cov_gyr_;
    Q_.block<3, 3>(3, 3).diagonal() = cov_acc_;
    Q_.block<3, 3>(6, 6).diagonal() = cov_bias_gyr_;
    Q_.block<3, 3>(9, 9).diagonal() = cov_bias_acc_;

    double time = anchor;
    auto advance = [&](double to, const Vec3d &gyro, const Vec3d &acc, double span, bool bracketed) {
        if (to <= time) return;
        const double dt = to - time;
        const bool missing = std::max(dt, span) > max_interval_;
        if (missing) {
            if (!kf_state.ConstantVelocity() && positions_.size() >= 2 && uncovered_ == 0.0 && dt >= velocity_window_min_) {
                const auto &a = positions_.front();
                const auto &b = positions_.back();
                if (b.time - a.time >= velocity_window_min_) {
                    auto current = kf_state.GetX();
                    current.vel_ = (b.value - a.value) / (b.time - a.time);
                    kf_state.ChangeX(current);
                }
            }
            uncovered_ += dt;
            LOG(WARNING) << "get abnormal dt: " << std::max(dt, span) << ", no inertial coverage";
            force_window_.clear();
            impulse_.setZero();
        } else if (!kf_state.ConstantVelocity()) {
            impulse_ += dt * (kf_state.GetX().rot_ * acc);
        }
        // A legged platform can turn through an interruption. With two
        // nearby gyro endpoints preserve the slow heading component only.
        // Never extrapolate a returning tilt rate or an unbracketed sample.
        Vec3d bridge = Vec3d::Zero();
        if (missing && bracketed && span < 6 * max_interval_) {
            const auto &x = kf_state.GetX();
            const Vec3d axis = x.rot_.inverse() * x.grav_.vec_.normalized();
            // Fade the yaw estimate smoothly as the endpoint spacing grows.
            const double u = std::clamp((span - max_interval_) / (5 * max_interval_), 0.0, 1.0);
            const double weight = 1.0 - u * u * (3.0 - 2.0 * u);
            const double turn = std::clamp(axis.dot(gyro - x.bg_), -M_PI, M_PI);
            bridge = (weight * turn) * axis;
        }
        const Vec3d rate = Advance(kf_state, dt, gyro, acc, missing, bridge);
        time = to;
        const auto state = kf_state.GetX();
        imu_pose_.emplace_back(to, Vec3d::Zero(), rate, state.vel_, state.pos_, state.rot_.matrix());
    };

    IMU previous = *last_imu_;
    const double scale = AccelScale();
    for (size_t i = 0; i < meas.imu_.size(); ++i) {
        IMU current = *meas.imu_[i];
        // Keep both interval endpoints raw so boundaries do not require future input.
        if (use_imu_filter_ && i + 1 < meas.imu_.size()) {
            const auto &left = i == 0 ? *last_imu_ : *meas.imu_[i - 1];
            current.angular_velocity = IMUFilter::CenteredRate(left, current, *meas.imu_[i + 1]);
        }
        const double span = current.timestamp - previous.timestamp;
        if (span <= 0) continue;
        if (current.timestamp > time) {
            // Integrate just the unconsumed fraction of the bracketing interval.
            const double w = 0.5 * std::min(1.0, (current.timestamp - time) / span);
            const Vec3d gyro = w * previous.angular_velocity + (1.0 - w) * current.angular_velocity;
            const Vec3d acc = scale * (w * previous.linear_acceleration + (1.0 - w) * current.linear_acceleration);
            advance(std::min(end, current.timestamp), gyro, acc, span, true);
        }
        previous = current;
    }
    advance(end, previous.angular_velocity, scale * previous.linear_acceleration, end - previous.timestamp, false);
    kf_state.SetTime(end);
    last_imu_ = meas.imu_.back();
    last_lidar_end_time_ = end;

    pcl_out = meas.scan_;
    std::sort(pcl_out->points.begin(), pcl_out->points.end(),
              [](const PointType &a, const PointType &b) { return a.timestamp < b.timestamp; });

    const auto finish = kf_state.GetX();
    const Mat3d extrinsic = finish.offset_R_lidar_.matrix();
    const Mat3d to_lidar = extrinsic.transpose() * finish.rot_.matrix().transpose();
    const Vec3d origin = finish.pos_ + finish.rot_ * finish.offset_t_lidar_;
    auto head = imu_pose_.begin();
    for (auto &p : pcl_out->points) {
        const double stamp = meas.lidar_begin_time_ + 1e-3 * p.timestamp;
        while (head + 2 < imu_pose_.end() && (head + 1)->offset_time <= stamp) ++head;
        const auto &tail = *(head + 1);
        const double span = tail.offset_time - head->offset_time;
        const double dt = std::clamp(stamp - head->offset_time, 0.0, span);
        // Match the ESKF rotation increment, including the final partial IMU interval.
        const Mat3d R = head->rot * SO3::exp(tail.gyr * dt).matrix();
        const Vec3d pos = head->pos + (dt / span) * (tail.pos - head->pos);
        const Vec3d body = extrinsic * Vec3d(p.x, p.y, p.z) + finish.offset_t_lidar_;
        const Vec3d xyz = to_lidar * (R * body + pos - origin);
        p.x = xyz.x();
        p.y = xyz.y();
        p.z = xyz.z();
    }
}

inline void ImuProcess::Process(const MeasureGroup &meas, ESKF &kf_state, CloudPtr &scan) {
    scan.reset();
    if (!meas.scan_ && !imu_need_init_) return;
    if (meas.imu_.empty()) {
        return;
    }

    if (imu_need_init_) {
        /// The very first lidar frame
        IMUInit(meas, kf_state, init_iter_num_);

        imu_need_init_ = true;

        last_imu_ = meas.imu_.back();

        auto imu_state = kf_state.GetX();
        if (init_iter_num_ > max_init_count_) {
            imu_need_init_ = false;

            cov_acc_ = cov_acc_scale_;
            cov_gyr_ = cov_gyr_scale_;
            LOG(INFO) << "imu init done, bg: " << imu_state.bg_.transpose() << ", ba: " << imu_state.ba_.transpose();
        } else {
            LOG(INFO) << "waiting for imu init ... " << init_iter_num_;
        }

        return;
    }

    Timer::Evaluate([&, this]() { UndistortPcl(meas, kf_state, scan); }, "Undistort Pcl");
}
}  // namespace lightning

#endif
