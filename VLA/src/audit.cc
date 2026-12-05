#include <atomic>
#include <array>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <thread>
#include <ctime>

#include <gazebo/gazebo.hh>
#include <gazebo/physics/physics.hh>
#include <gazebo/physics/ContactManager.hh>

namespace {
int64_t monotonic_ns() {
  timespec now{};
  clock_gettime(CLOCK_MONOTONIC, &now);
  return static_cast<int64_t>(now.tv_sec) * 1000000000LL + now.tv_nsec;
}

void write_atomic(const std::string &path, const std::string &content) {
  const auto temporary = path + ".tmp";
  {
    std::ofstream file(temporary);
    file << content << '\n';
    if (!file) return;
  }
  std::rename(temporary.c_str(), path.c_str());
}

bool is_floor(const std::string &name) {
  return name.rfind("floor::", 0) == 0 || name.rfind("lobby_floor::", 0) == 0;
}
}  // namespace

namespace gazebo {
class DoorNavAudit : public WorldPlugin {
 public:
  ~DoorNavAudit() override {
    shutdown_ = true;
    if (watchdog_.joinable()) watchdog_.join();
    on_update_.reset();
  }

  void Load(physics::WorldPtr world, sdf::ElementPtr) override {
    world_ = std::move(world);
    world_->SetPaused(true);
    const auto *directory = std::getenv("DOOR_NAV_EPISODE");
    const auto *session = std::getenv("DOOR_NAV_SESSION");
    const auto *buffer = std::getenv("DOOR_NAV_BUFFER");
    if (!directory || !session || !buffer) return;
    directory_ = directory;
    session_ = session;
    buffer_ = buffer;
    const auto physics = world_->Physics();
    const auto config = physics->GetSDF();
    std::ostringstream parameters;
    parameters << std::setprecision(16)
               << "{\"type\":\"" << physics->GetType()
               << "\",\"step\":" << physics->GetMaxStepSize()
               << ",\"solver\":\"" << config->GetElement("ode")->GetElement("solver")->Get<std::string>("type")
               << "\",\"iters\":" << config->GetElement("ode")->GetElement("solver")->Get<int>("iters")
               << ",\"update_rate\":" << physics->GetRealTimeUpdateRate() << "}";
    write_atomic(directory_ + "/physics.json", parameters.str());
    contacts_ = physics->GetContactManager();
    contacts_->SetNeverDropContacts(true);
    on_update_ = event::Events::ConnectWorldUpdateEnd([this]() { Update(); });
    watchdog_ = std::thread([this]() { Watch(); });
  }

 private:
  void Watch() {
    std::string previous;
    bool ran = false;
    bool fault_latched = false;
    int64_t last_status_ns = 0;
    while (!shutdown_) {
      std::string session, mode, extra;
      int64_t updated = 0;
      std::ifstream lease(buffer_ + "/lease");
      std::string reason;
      bool active = false;
      if (std::ifstream(buffer_ + "/STOP")) {
        reason = "stop_requested";
        fault_latched = true;
      } else if (fault_latched) {
        reason = previous;
      } else if (!lease) {
        reason = "missing_heartbeat";
      } else if (!(lease >> session >> mode >> updated) || (lease >> extra) ||
                 session != session_ || (mode != "advance" && mode != "pause")) {
        reason = "invalid_heartbeat";
      } else {
        // Sample after reading the atomic lease so a fresh replacement is not
        // mistaken for a timestamp from the future.
        const auto now = monotonic_ns();
        if (updated <= 0 || updated > now || now - updated > 500000000LL) {
          reason = "expired_heartbeat";
        } else {
          active = mode == "advance";
          reason = active ? "advance" : "requested_pause";
        }
      }
      if (ran && !active) fault_latched = true;
      if (world_->IsPaused() == active) world_->SetPaused(!active);
      const auto now = monotonic_ns();
      if (reason != previous || (reason == "stop_requested" && now - last_status_ns >= 50000000LL)) {
        std::ostringstream result;
        result << "{\"reason\":\"" << reason << "\",\"paused\":"
               << (world_->IsPaused() ? "true" : "false") << ",\"monotonic_ns\":" << now
               << ",\"sim_ns\":" << sim_ns_.load() << "}";
        write_atomic(buffer_ + "/watchdog.json", result.str());
        previous = reason;
        last_status_ns = now;
      }
      ran = ran || active;
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
  }

  void Update() {
    const auto now = world_->SimTime();
    const int64_t ns = static_cast<int64_t>(now.sec) * 1000000000LL + now.nsec;
    sim_ns_ = ns;
    const auto robot = world_->ModelByName("door_nav_m1");
    if (!robot) return;
    const std::array<std::string, 4> wheels{
      "::wheel_lf_Link::", "::wheel_rf_Link::", "::wheel_lb_Link::", "::wheel_rb_Link::"
    };
    std::array<bool, 4> supported{};
    for (unsigned i = 0; i < contacts_->GetContactCount(); ++i) {
      const auto *contact = contacts_->GetContact(i);
      if (!contact || !contact->collision1 || !contact->collision2 || !contact->count) continue;
      const auto a = contact->collision1->GetScopedName();
      const auto b = contact->collision2->GetScopedName();
      const bool ar = a.rfind("door_nav_m1::", 0) == 0;
      const bool br = b.rfind("door_nav_m1::", 0) == 0;
      if (ar == br) continue;
      if (is_floor(ar ? b : a)) {
        const auto &robot_collision = ar ? a : b;
        for (std::size_t i = 0; i < wheels.size(); ++i) {
          if (robot_collision.find(wheels[i]) != std::string::npos) supported[i] = true;
        }
        continue;
      }
      if (!collision_) {
        collision_ = true;
        std::ostringstream event;
        event << "{\"a\":\"" << a << "\",\"b\":\"" << b << "\",\"sim_ns\":" << ns << "}";
        write_atomic(buffer_ + "/collision.json", event.str());
      }
    }
    for (std::size_t i = 0; i < wheels.size(); ++i) {
      if (supported[i]) ++wheel_floor_contact_steps_[i];
    }
    if (ns < last_sample_ + 40000000LL) return;
    last_sample_ = ns;
    const auto pose = robot->WorldPose();
    const auto linear = pose.Rot().RotateVectorReverse(robot->WorldLinearVel());
    const auto angular = robot->WorldAngularVel();
    std::ostringstream sample;
    sample << std::setprecision(16) << "{\"sim_ns\":" << ns
           << ",\"x\":" << pose.Pos().X() << ",\"y\":" << pose.Pos().Y()
           << ",\"z\":" << pose.Pos().Z() << ",\"yaw\":" << pose.Rot().Yaw()
           << ",\"roll\":" << pose.Rot().Roll() << ",\"pitch\":" << pose.Rot().Pitch()
           << ",\"wheel_floor_contact_steps\":[" << wheel_floor_contact_steps_[0] << ","
           << wheel_floor_contact_steps_[1] << "," << wheel_floor_contact_steps_[2] << ","
           << wheel_floor_contact_steps_[3] << "]"
           << ",\"v\":" << linear.X() << ",\"vy\":" << linear.Y()
           << ",\"w\":" << angular.Z() << ",\"collision\":"
           << (collision_ ? "true" : "false") << "}";
    write_atomic(buffer_ + "/truth.json", sample.str());
  }

  physics::WorldPtr world_;
  physics::ContactManager *contacts_{};
  event::ConnectionPtr on_update_;
  std::atomic<bool> shutdown_{false};
  std::atomic<int64_t> sim_ns_{0};
  int64_t last_sample_{0};
  bool collision_{false};
  std::array<int64_t, 4> wheel_floor_contact_steps_{};
  std::thread watchdog_;
  std::string directory_, buffer_, session_;
};
GZ_REGISTER_WORLD_PLUGIN(DoorNavAudit)
}  // namespace gazebo
