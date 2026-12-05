// Gazebo-only equivalent holonomic chassis wrench, with an independent command expiry.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <deque>
#include <mutex>
#include <string>
#include <gazebo/gazebo.hh>
#include <gazebo/physics/physics.hh>
#include <gazebo_ros/node.hpp>
#include <geometry_msgs/msg/twist_stamped.hpp>
#include <nav_msgs/msg/odometry.hpp>

namespace gazebo {
namespace {
constexpr int64_t watchdog_ns = 500000000;
using Clock = std::chrono::steady_clock;
using Command = geometry_msgs::msg::TwistStamped;

bool required_env(const char * key, const char * value) {
  const char * actual = std::getenv(key);
  return actual && std::string(actual) == value;
}
int64_t stamp_ns(const builtin_interfaces::msg::Time & stamp) {
  return int64_t(stamp.sec) * 1000000000 + stamp.nanosec;
}
}

class SmartCamDrive : public ModelPlugin {
 public:
  void Load(physics::ModelPtr model, sdf::ElementPtr config) override {
    const char * isolated = std::getenv("SMARTCAM_INDOOR_NETNS");
    const char * host = std::getenv("SMARTCAM_INDOOR_HOST_NETNS");
    if (!isolated || !host || std::string(isolated) == host ||
        !required_env("ROS_DOMAIN_ID", "86") || !required_env("ROS_LOCALHOST_ONLY", "1")) {
      gzerr << "SmartCam low-level drive rejected environment\n";
      return;
    }
    model_ = model;
    body_ = model->GetLink("base_footprint");
    if (!body_) return;
    traction_ = config->Get<double>("traction",1.0).first;
    lateral_ = config->Get<double>("lateral_gain",1.0).first;
    delay_ns_ = config->Get<int>("delay_ms",0).first * 1000000LL;
    node_ = gazebo_ros::Node::Get(config);
    if (std::string(node_->get_namespace()) != "/smartcam_lowlevel_sim") return;
    odom_ = node_->create_publisher<nav_msgs::msg::Odometry>(
      "/smartcam_lowlevel_sim/independent_odometry", 10);
    subscriber_ = node_->create_subscription<Command>(
      "/smartcam_lowlevel_sim/drive", 1, [this](const Command::SharedPtr message) {
        const auto & t = message->twist;
        std::lock_guard<std::mutex> guard(lock_);
        const auto stamp = stamp_ns(message->header.stamp);
        if (message->header.frame_id != "base_footprint" ||
            !std::isfinite(t.linear.x) || !std::isfinite(t.linear.y) || !std::isfinite(t.angular.z) ||
            std::hypot(t.linear.x,t.linear.y) > .181 || std::abs(t.angular.z) > .601 ||
            t.linear.z != 0. || t.angular.x != 0. || t.angular.y != 0. || stamp <= last_stamp_) {
          active_ = {};
          pending_.clear();
          latched_ = true;
          return;
        }
        last_stamp_ = stamp;
        last_receipt_ = Clock::now();
        pending_.push_back(*message);
        if (t.linear.x == 0 && t.linear.y == 0 && t.angular.z == 0) {
          active_ = {};
          pending_.clear();
          pending_.push_back(*message);
        }
      });
    update_ = event::Events::ConnectWorldUpdateBegin(
      [this](const common::UpdateInfo & info) { OnUpdate(info); });
  }

 private:
  void OnUpdate(const common::UpdateInfo & info) {
    const int64_t sim_ns = info.simTime.sec * 1000000000LL + info.simTime.nsec;
    const auto wall = Clock::now();
    geometry_msgs::msg::Twist command;
    {
      std::lock_guard<std::mutex> guard(lock_);
      const int64_t most_recent = last_stamp_;
      const auto age = std::chrono::duration_cast<std::chrono::nanoseconds>(wall-last_receipt_).count();
      if (!latched_ && most_recent > 0 && (age >= watchdog_ns || sim_ns-most_recent >= watchdog_ns || most_recent-sim_ns > 50000000)) {
        active_ = {};
        pending_.clear();
        latched_ = true;
      }
      while (!latched_ && !pending_.empty() && sim_ns-stamp_ns(pending_.front().header.stamp)>=delay_ns_) {
        active_=pending_.front();
        pending_.pop_front();
      }
      const int64_t active_stamp = stamp_ns(active_.header.stamp);
      if (!latched_ && active_stamp > 0 && sim_ns-active_stamp < watchdog_ns) command = active_.twist;
    }
    // Forces act in the contact plane. This model has no individual roller contacts.
    const auto v = body_->RelativeLinearVel();
    const auto w = body_->RelativeAngularVel();
    body_->AddRelativeForce({std::clamp(22*(traction_*command.linear.x-v.X()), -5., 5.),
                             std::clamp(22*(traction_*lateral_*command.linear.y-v.Y()), -5., 5.), 0});
    body_->AddRelativeTorque({0,0,std::clamp(.28*(traction_*command.angular.z-w.Z()), -.35, .35)});
    if (sim_ns - last_publish_ < 20000000) return;
    last_publish_ = sim_ns;
    nav_msgs::msg::Odometry message;
    message.header.stamp.sec = info.simTime.sec;
    message.header.stamp.nanosec = info.simTime.nsec;
    message.header.frame_id = "odom";
    message.child_frame_id = "base_footprint";
    const auto pose = body_->WorldPose();
    message.pose.pose.position.x=pose.Pos().X();
    message.pose.pose.position.y=pose.Pos().Y();
    message.pose.pose.position.z=pose.Pos().Z();
    message.pose.pose.orientation.x=pose.Rot().X();
    message.pose.pose.orientation.y=pose.Rot().Y();
    message.pose.pose.orientation.z=pose.Rot().Z();
    message.pose.pose.orientation.w=pose.Rot().W();
    message.twist.twist.linear.x=v.X();
    message.twist.twist.linear.y=v.Y();
    message.twist.twist.angular.z=w.Z();
    for (int i : {0,7,35}) {
      message.pose.covariance[i]=.0001;
      message.twist.covariance[i]=.001;
    }
    odom_->publish(message);
  }

  physics::ModelPtr model_;
  physics::LinkPtr body_;
  gazebo_ros::Node::SharedPtr node_;
  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr odom_;
  rclcpp::Subscription<Command>::SharedPtr subscriber_;
  event::ConnectionPtr update_;
  std::mutex lock_;
  Clock::time_point last_receipt_{};
  std::deque<Command> pending_;
  Command active_{};
  int64_t last_stamp_=0, last_publish_=0, delay_ns_=0;
  double traction_=1., lateral_=1.;
  bool latched_=false;
};
GZ_REGISTER_MODEL_PLUGIN(SmartCamDrive)
}
