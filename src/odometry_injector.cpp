#include <deque>
#include <memory>
#include <iostream>
#include <boost/format.hpp>

#include <gtsam/inference/Symbol.h>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/slam/BetweenFactor.h>
#include <glim/util/extension_module_ros2.hpp>

#include <glim/odometry/callbacks.hpp>

#include <glim/util/concurrent_vector.hpp>
#include <glim/util/extension_module.hpp>
#include <glim/util/logging.hpp>


#include <nav_msgs/msg/odometry.hpp>

namespace glim {

using gtsam::symbol_shorthand::X;

/*
 * @brief External odometry frame
 */
struct OdomFrame {
public:
  using Ptr = std::shared_ptr<OdomFrame>;
  using ConstPtr = std::shared_ptr<const OdomFrame>;

  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  OdomFrame(double stamp)
      : stamp(stamp), valid(false),
        T_odom_base(Eigen::Isometry3d::Identity()) {}

  OdomFrame(double stamp, const Eigen::Isometry3d& T)
      : stamp(stamp), valid(true), T_odom_base(T) {}

public:
  double stamp;
  bool valid;
  Eigen::Isometry3d T_odom_base;
};

/**
 * @brief Odometry injector module
 */
class OdometryInjector : public ExtensionModuleROS2 {
public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  OdometryInjector() 
    : logger(create_module_logger("odometry_injector"))
  {
    using std::placeholders::_1;

    OdometryEstimationCallbacks::on_new_frame.add(
        std::bind(&OdometryInjector::on_new_frame, this, _1));

    logger->info("Odometry Extension Initialized!");
  }

  ~OdometryInjector() {}

  /**
   * @brief Create subscriptions (GLIM interface)
   */
  std::vector<GenericTopicSubscription::Ptr>
  create_subscriptions() override {

    const auto odom_sub =
        std::make_shared<TopicSubscription<nav_msgs::msg::Odometry>>(
            "/devo/odometry",
            [this](const nav_msgs::msg::Odometry::ConstSharedPtr msg) {
              odometry_callback(msg);
            });

    return {odom_sub};
  }

  /**
   * @brief Odometry callback
   */
  void odometry_callback(const nav_msgs::msg::Odometry::ConstSharedPtr& msg) {
    const double stamp =
        msg->header.stamp.sec +
        msg->header.stamp.nanosec * 1e-9;

    // Convert pose
    const auto& p = msg->pose.pose.position;
    const auto& q = msg->pose.pose.orientation;

    Eigen::Quaterniond quat(q.w, q.x, q.y, q.z);

    Eigen::Isometry3d T = Eigen::Isometry3d::Identity();
    T.linear() = quat.toRotationMatrix();
    T.translation() = Eigen::Vector3d(p.x, p.y, p.z);

    vodom_frames_queue.push_back(
        OdomFrame::Ptr(new OdomFrame(stamp, T)));
  }

  /**
   * @brief Estimation frame callback
   */
  void on_new_frame(const EstimationFrame::ConstPtr& frame) {
    input_odom_frames.push_back(frame);

    auto new_frames = input_odom_frames.get_all_and_clear();
    odom_frames_queue.insert(
        odom_frames_queue.end(),
        new_frames.begin(),
        new_frames.end());

    create_factors();
  }

private:
  void create_factors() {
    if (odom_frames_queue.size() < 2 ||
        vodom_frames_queue.size() < 2) {
      return;
    }

    if (odom_frames_queue[1]->stamp >
        vodom_frames_queue.back()->stamp) {
      return;
    }

    if (odom_frames_queue[0]->stamp <
        vodom_frames_queue.front()->stamp) {
      odom_frames_queue.pop_front();
      return create_factors();
    }

    size_t left = 0;
    while (left + 1 < vodom_frames_queue.size() &&
           vodom_frames_queue[left + 1]->stamp <
               odom_frames_queue[0]->stamp) {
      left++;
    }

    size_t right = left;
    while (right < vodom_frames_queue.size() &&
           vodom_frames_queue[right]->stamp <
               odom_frames_queue[1]->stamp) {
      right++;
    }

    if (right >= vodom_frames_queue.size()) {
      return;
    }

    auto interpolate = [](const OdomFrame::ConstPtr& f0,
                          const OdomFrame::ConstPtr& f1,
                          double stamp) {
      double p = (stamp - f0->stamp) /
                 (f1->stamp - f0->stamp);

      Eigen::Quaterniond q0(f0->T_odom_base.linear());
      Eigen::Quaterniond q1(f1->T_odom_base.linear());

      Eigen::Vector3d t0 = f0->T_odom_base.translation();
      Eigen::Vector3d t1 = f1->T_odom_base.translation();

      Eigen::Isometry3d T = Eigen::Isometry3d::Identity();
      T.linear() = q0.slerp(p, q1).toRotationMatrix();
      T.translation() = (1.0 - p) * t0 + p * t1;

      return T;
    };

    const auto& fL0 = vodom_frames_queue[left];
    const auto& fL1 = vodom_frames_queue[left + 1];
    const auto& fR0 = vodom_frames_queue[right - 1];
    const auto& fR1 = vodom_frames_queue[right];

    if (!(fL0->valid && fL1->valid &&
          fR0->valid && fR1->valid)) {
      return;
    }

    Eigen::Isometry3d pose0 =
        interpolate(fL0, fL1, odom_frames_queue[0]->stamp);

    Eigen::Isometry3d pose1 =
        interpolate(fR0, fR1, odom_frames_queue[1]->stamp);

    Eigen::Isometry3d odom_delta =
        pose0.inverse() * pose1;

    gtsam::Vector6 inf_scale;
    inf_scale << 1e3, 1e3, 1e3, 1e2, 1e2, 1e2;

    auto factor =
        gtsam::make_shared<
            gtsam::BetweenFactor<gtsam::Pose3>>(
            X(odom_frames_queue[0]->id),
            X(odom_frames_queue[1]->id),
            gtsam::Pose3(odom_delta.matrix()),
            gtsam::noiseModel::Isotropic::Precisions(
                inf_scale));

    new_factors_queue.push_back(factor);

    odom_frames_queue.pop_front();
    vodom_frames_queue.erase(
        vodom_frames_queue.begin(),
        vodom_frames_queue.begin() + right - 1);

    return create_factors();
  }

private:

  std::shared_ptr<spdlog::logger> logger;
  std::deque<EstimationFrame::ConstPtr> odom_frames_queue;
  std::deque<OdomFrame::ConstPtr> vodom_frames_queue;

  ConcurrentVector<EstimationFrame::ConstPtr> input_odom_frames;
  ConcurrentVector<gtsam::NonlinearFactor::shared_ptr> new_factors_queue;
};

}  // namespace glim

extern "C" glim::ExtensionModule* create_extension_module() {
  return new glim::OdometryInjector();
}