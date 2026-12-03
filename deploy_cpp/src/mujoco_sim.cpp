#include "mujoco_sim.hpp"

#include <GLFW/glfw3.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <set>
#include <sstream>
#include <stdexcept>
#include <thread>

namespace g1 {
namespace {
constexpr double kStandSeconds = 1.0;
constexpr double kDirectHeight = 0.80;
constexpr double kHarnessHeight = 0.79;
// 仅在 motor 没有 ctrlrange 时使用实机兜底值；XML 的 50 Nm 限幅优先保留。
constexpr JointArray kHardwareTorque = {
    88, 88, 88, 139, 25, 25, 88, 88, 88, 139, 25, 25, 88, 25, 25,
    25, 25, 25, 25, 25, 5, 5, 25, 25, 25, 25, 25, 5, 5};

double symmetricLimit(const mjtNum* bounds, const std::string& label) {
  if (!std::isfinite(bounds[0]) || !std::isfinite(bounds[1]) || bounds[0] >= 0.0 || bounds[1] <= 0.0)
    throw std::runtime_error(label + " must straddle zero with finite limits");
  return std::min(-bounds[0], bounds[1]);
}

bool isUnitTorqueMotor(const mjModel* m, int a) {
  if (m->actuator_trntype[a] != mjTRN_JOINT || m->actuator_dyntype[a] != mjDYN_NONE ||
      m->actuator_gaintype[a] != mjGAIN_FIXED || m->actuator_biastype[a] != mjBIAS_NONE ||
      std::abs(m->actuator_gainprm[a * mjNGAIN] - 1.0) > 1e-12 ||
      std::abs(m->actuator_gear[a * 6] - 1.0) > 1e-12)
    return false;
  for (int i = 1; i < 6; ++i)
    if (m->actuator_gear[a * 6 + i] != 0.0) return false;
  return true;
}

struct Gui {
  MujocoSim& sim;
  mjvCamera camera{};
  mjvOption option{};
  mjvScene scene{};
  mjrContext context{};
  GLFWwindow* window = nullptr;
  bool glfw_initialized = false;
  double mouse_x = 0.0, mouse_y = 0.0;

  explicit Gui(MujocoSim& simulation) : sim(simulation) {
    mjv_defaultCamera(&camera);
    mjv_defaultOption(&option);
    mjv_defaultScene(&scene);
    mjr_defaultContext(&context);
  }
  ~Gui() {
    // GL 资源释放必须早于销毁窗口与 OpenGL 上下文。
    mjr_freeContext(&context);
    mjv_freeScene(&scene);
    if (window) glfwDestroyWindow(window);
    if (glfw_initialized) glfwTerminate();
  }
  static Gui& get(GLFWwindow* window) {
    return *static_cast<Gui*>(glfwGetWindowUserPointer(window));
  }
  void initialize() {
    glfwSetErrorCallback([](int, const char* text) { std::cerr << "GLFW: " << text << '\n'; });
    if (!glfwInit()) throw std::runtime_error("glfwInit failed (headless machines: use --headless)");
    glfw_initialized = true;
    window = glfwCreateWindow(1280, 900, "G1 Sim2Sim", nullptr, nullptr);
    if (!window) throw std::runtime_error("GLFW window creation failed");
    glfwMakeContextCurrent(window);
    glfwSwapInterval(1);
    glfwSetWindowUserPointer(window, this);
    glfwSetKeyCallback(window, key);
    glfwSetMouseButtonCallback(window, [](GLFWwindow* w, int, int, int) {
      auto& g = get(w);
      glfwGetCursorPos(w, &g.mouse_x, &g.mouse_y);
    });
    glfwSetCursorPosCallback(window, mouse);
    glfwSetScrollCallback(window, [](GLFWwindow* w, double, double y) {
      auto& g = get(w);
      mjv_moveCamera(g.sim.model(), mjMOUSE_ZOOM, 0, -0.05 * y, &g.scene, &g.camera);
    });
    camera.azimuth = 135.0;
    camera.elevation = -20.0;
    camera.distance = 3.0;
    mjv_makeScene(sim.model(), &scene, 2000);
    mjr_makeContext(sim.model(), &context, mjFONTSCALE_150);
  }
  static void key(GLFWwindow* w, int key_code, int, int action, int) {
    if (action != GLFW_PRESS && action != GLFW_REPEAT) return;
    auto& g = get(w);
    auto cmd = g.sim.command();
    switch (key_code) {
      case GLFW_KEY_ENTER: if (action == GLFW_PRESS) g.sim.requestWalk(); break;
      case GLFW_KEY_BACKSPACE: g.sim.emergencyStop("manual_e_stop"); break;
      case GLFW_KEY_R: if (action == GLFW_PRESS) g.sim.reset(); break;
      case GLFW_KEY_P: if (action == GLFW_PRESS) g.sim.pushPelvis(); break;
      case GLFW_KEY_W: cmd[0] += 0.1; break;
      case GLFW_KEY_S: cmd[0] -= 0.1; break;
      case GLFW_KEY_A: cmd[1] += 0.1; break;
      case GLFW_KEY_D: cmd[1] -= 0.1; break;
      case GLFW_KEY_Q: cmd[2] += 0.1; break;
      case GLFW_KEY_E: cmd[2] -= 0.1; break;
      case GLFW_KEY_SPACE: cmd.fill(0.0); break;
      case GLFW_KEY_ESCAPE: glfwSetWindowShouldClose(w, GLFW_TRUE); break;
      default: return;
    }
    if (key_code == GLFW_KEY_R) cmd = g.sim.command();
    g.sim.setCommand(cmd);
  }
  static void mouse(GLFWwindow* w, double x, double y) {
    auto& g = get(w);
    int width = 0, height = 0;
    glfwGetWindowSize(w, &width, &height);
    const double dx = x - g.mouse_x, dy = y - g.mouse_y;
    g.mouse_x = x;
    g.mouse_y = y;
    if (height <= 0) return;
    const bool left = glfwGetMouseButton(w, GLFW_MOUSE_BUTTON_LEFT) == GLFW_PRESS;
    const bool middle = glfwGetMouseButton(w, GLFW_MOUSE_BUTTON_MIDDLE) == GLFW_PRESS;
    const bool right = glfwGetMouseButton(w, GLFW_MOUSE_BUTTON_RIGHT) == GLFW_PRESS;
    if (!left && !middle && !right) return;
    const bool shift = glfwGetKey(w, GLFW_KEY_LEFT_SHIFT) == GLFW_PRESS ||
                       glfwGetKey(w, GLFW_KEY_RIGHT_SHIFT) == GLFW_PRESS;
    const mjtMouse mode = right ? (shift ? mjMOUSE_MOVE_H : mjMOUSE_MOVE_V)
                              : left ? (shift ? mjMOUSE_ROTATE_H : mjMOUSE_ROTATE_V) : mjMOUSE_ZOOM;
    mjv_moveCamera(g.sim.model(), mode, dx / height, dy / height, &g.scene, &g.camera);
  }
  void render() {
    int width = 0, height = 0;
    glfwGetFramebufferSize(window, &width, &height);
    if (width <= 0 || height <= 0) return;
    const auto* pelvis = sim.data()->xpos + 3 * sim.pelvisBodyId();
    std::copy(pelvis, pelvis + 3, camera.lookat);
    const mjrRect viewport{0, 0, width, height};
    mjv_updateScene(sim.model(), sim.data(), &option, nullptr, &camera, mjCAT_ALL, &scene);
    mjr_render(viewport, &scene, &context);
    const auto cmd = sim.command();
    const std::string status = std::string("State: ") + stateName(sim.state()) + "   t=" +
        std::to_string(sim.data()->time) + "\nCommand [vx vy wz]: " + std::to_string(cmd[0]) +
        "  " + std::to_string(cmd[1]) + "  " + std::to_string(cmd[2]);
    mjr_overlay(mjFONT_NORMAL, mjGRID_TOPLEFT, viewport, status.c_str(),
        "Enter: walk | WASDQE: velocity | Space: zero\nP: push | Backspace: E_STOP | R: reset | Esc: quit",
        &context);
    glfwSwapBuffers(window);
  }
};
}  // namespace

const char* stateName(State state) {
  switch (state) {
    case State::STAND_UP: return "STAND_UP";
    case State::RL_WALK: return "RL_WALK";
    case State::E_STOP: return "E_STOP";
  }
  return "UNKNOWN";
}

MujocoSim::MujocoSim(DeployConfig config, const std::string& model, const std::string& policy,
                     StandupMode standup_mode, std::size_t debug_ticks)
    : config_(std::move(config)), policy_(policy), observations_(config_.observations),
      standup_mode_(standup_mode), debug_ticks_(debug_ticks) {
  char error[2048]{};
  model_.reset(mj_loadXML(model.c_str(), nullptr, error, sizeof(error)));
  if (!model_) throw std::runtime_error(std::string("MuJoCo model load failed: ") + error);
  const double xml_timestep = model_->opt.timestep;
  model_->opt.timestep = kPhysicsDt;
  resolveMappings();
  data_.reset(mj_makeData(model_.get()));
  if (!data_) throw std::runtime_error("mj_makeData failed");
  std::cout << "MuJoCo " << mj_versionString() << ", ONNX Runtime " << Ort::GetVersionString() << '\n'
            << "Model timestep=" << xml_timestep << " s; forced physics_dt=" << kPhysicsDt
            << " s; step_dt=" << config_.step_dt << " s; decimation=" << config_.decimation << '\n'
            << "Actor: obs [1,480] -> actions [1,29]; term-major histories (oldest -> newest)\n";
  for (const auto& term : config_.observations)
    std::cout << "  " << term.name << ": " << term.dimension() << " x " << term.history_length << '\n';
  std::cout << "Pelvis body=" << pelvis_body_id_ << ", freejoint="
            << mj_id2name(model_.get(), mjOBJ_JOINT, free_joint_id_) << ", qpos_adr=" << free_qpos_adr_
            << ", dof_adr=" << free_dof_adr_ << '\n'
            << "Standup mode: " << (standup_mode_ == StandupMode::Direct ? "direct" : "harness") << '\n';
  reset();
}

void MujocoSim::resolveMappings() {
  auto* m = model_.get();
  pelvis_body_id_ = mj_name2id(m, mjOBJ_BODY, "pelvis");
  if (pelvis_body_id_ < 0) throw std::runtime_error("missing pelvis body");
  for (int k = 0; k < m->body_jntnum[pelvis_body_id_]; ++k) {
    const int j = m->body_jntadr[pelvis_body_id_] + k;
    if (m->jnt_type[j] != mjJNT_FREE) continue;
    const char* name = mj_id2name(m, mjOBJ_JOINT, j);
    if (!name || free_joint_id_ != -1) throw std::runtime_error("pelvis must have exactly one named freejoint");
    free_joint_id_ = mj_name2id(m, mjOBJ_JOINT, name);
  }
  if (free_joint_id_ < 0 || m->jnt_bodyid[free_joint_id_] != pelvis_body_id_)
    throw std::runtime_error("failed to resolve pelvis freejoint");
  free_qpos_adr_ = m->jnt_qposadr[free_joint_id_];
  free_dof_adr_ = m->jnt_dofadr[free_joint_id_];
  std::set<int> bound_joints, bound_actuators;
  for (std::size_t s = 0; s < kJoints; ++s) {
    auto& b = joints_[s];
    const auto& name = config_.joint_names[s];
    b.jnt_id = mj_name2id(m, mjOBJ_JOINT, name.c_str());
    if (b.jnt_id < 0 || m->jnt_type[b.jnt_id] != mjJNT_HINGE || !bound_joints.insert(b.jnt_id).second)
      throw std::runtime_error("missing, duplicate, or non-hinge joint: " + name);
    b.qpos_adr = m->jnt_qposadr[b.jnt_id];
    b.dof_adr = m->jnt_dofadr[b.jnt_id];
    // 执行器顺序不能假定等于 XML joint 顺序或 SDK 顺序。
    for (int a = 0; a < m->nu; ++a) {
      if ((m->actuator_trntype[a] == mjTRN_JOINT || m->actuator_trntype[a] == mjTRN_JOINTINPARENT) &&
          m->actuator_trnid[2 * a] == b.jnt_id) {
        if (b.act_id >= 0) throw std::runtime_error("multiple actuators for " + name);
        b.act_id = a;
      }
    }
    if (b.act_id < 0 || !bound_actuators.insert(b.act_id).second)
      throw std::runtime_error("missing or duplicate actuator for " + name);
    const int a = b.act_id;
    // 显式 PD 直接写 Nm；拒绝内置位置伺服、非单位 gear/gain 或有内部动态的执行器。
    if (!isUnitTorqueMotor(m, a)) throw std::runtime_error("actuator must be a unit-gear torque motor: " + name);
    b.torque_limit = m->actuator_ctrllimited[a]
        ? symmetricLimit(m->actuator_ctrlrange + 2 * a, name + " ctrlrange") : kHardwareTorque[s];
    if (m->actuator_forcelimited[a])
      b.torque_limit = std::min(b.torque_limit, symmetricLimit(m->actuator_forcerange + 2 * a, name + " forcerange"));
    if (m->jnt_actfrclimited[b.jnt_id])
      b.torque_limit = std::min(b.torque_limit, symmetricLimit(m->jnt_actfrcrange + 2 * b.jnt_id, name + " actuatorfrcrange"));
    std::cout << "SDK[" << s << "] " << name << " -> joint=" << b.jnt_id << " qpos=" << b.qpos_adr
              << " dof=" << b.dof_adr << " actuator=" << a << " tau_max=" << b.torque_limit << " Nm\n";
  }
  if (bound_actuators.size() != static_cast<std::size_t>(m->nu))
    throw std::runtime_error("model contains unmapped actuators");
}

void MujocoSim::reset() {
  mj_resetData(model_.get(), data_.get());
  if (standup_mode_ == StandupMode::Direct) {
    // 训练重置边界：按已解析地址设置骨盆和 Policy 序关节，再刷新运动学。
    const std::array<mjtNum, 7> base{0, 0, kDirectHeight, 1, 0, 0, 0};
    std::copy(base.begin(), base.end(), data_->qpos + free_qpos_adr_);
    for (std::size_t p = 0; p < kJoints; ++p)
      data_->qpos[joints_[config_.joint_ids_map[p]].qpos_adr] = config_.default_joint_pos[p];
    mju_zero(data_->qvel, model_->nv);
  }
  mj_forward(model_.get(), data_.get());
  for (std::size_t p = 0; p < kJoints; ++p)
    initial_position_[p] = data_->qpos[joints_[config_.joint_ids_map[p]].qpos_adr];
  desired_position_ = initial_position_;
  last_action_.fill(0.0f);
  command_.fill(0.0);
  observations_.reset();
  state_ = State::STAND_UP;
  walk_requested_ = false;
  rl_tick_ = 0;
  walk_start_time_ = 0.0;
  push_end_time_ = -1.0;
  termination_reason_.clear();
  evaluation_ = {};
  if (standup_mode_ == StandupMode::Direct) enterWalk();
  else std::cout << "State -> STAND_UP (1.0 s smooth interpolation with harness, then hold)\n";
}

void MujocoSim::setCommand(const std::array<double, 3>& command) {
  for (std::size_t i = 0; i < command.size(); ++i) {
    if (!std::isfinite(command[i])) throw std::invalid_argument("command must be finite");
    command_[i] = config_.command_ranges[i].apply(command[i]);
  }
}

void MujocoSim::requestWalk() {
  if (state_ == State::STAND_UP) walk_requested_ = true;
}

void MujocoSim::enterWalk() {
  // 切换发生在 mj_step 前。吊带及未结束的起立期推扰都不能跨过释放边界。
  mju_zero(data_->xfrc_applied, 6 * model_->nbody);
  push_end_time_ = -1.0;
  observations_.reset();
  last_action_.fill(0.0f);
  rl_tick_ = 0;
  walk_start_time_ = data_->time;
  state_ = State::RL_WALK;
  std::cout << "State -> RL_WALK at t=" << data_->time << " s; pelvis_z="
            << data_->xpos[3 * pelvis_body_id_ + 2] << " m; tilt=" << tiltAngle() << " rad\n";
}

void MujocoSim::emergencyStop(const std::string& reason) {
  if (state_ == State::E_STOP) return;
  termination_reason_ = reason;
  state_ = State::E_STOP;
  push_end_time_ = -1.0;
  mju_zero(data_->xfrc_applied, 6 * model_->nbody);
  // 急停当下就切纯阻尼，不再保留上一物理步的 PD 力矩。
  applyPd();
  std::cout << "State -> E_STOP at t=" << data_->time << " s: " << reason
            << "; pelvis_z=" << data_->xpos[3 * pelvis_body_id_ + 2] << " m; tilt="
            << tiltAngle() << " rad\n";
}

void MujocoSim::pushPelvis() {
  if (state_ != State::E_STOP) {
    push_end_time_ = data_->time + 0.15;
    std::cout << "Pelvis push: world +Y, 100 N for 0.15 s\n";
  }
}

Eigen::Quaterniond MujocoSim::pelvisQuaternion() const {
  const auto* q = data_->qpos + free_qpos_adr_ + 3;  // MuJoCo 四元数顺序 w,x,y,z
  return Eigen::Quaterniond(q[0], q[1], q[2], q[3]).normalized();
}

Eigen::Vector3d MujocoSim::projectedGravity() const {
  // 共轭旋转世界单位重力至骨盆系；绕 yaw 旋转不改变倾斜角。
  return pelvisQuaternion().conjugate() * Eigen::Vector3d(0.0, 0.0, -1.0);
}

Eigen::Vector3d MujocoSim::bodyLinearVelocity() const {
  const auto* v = data_->qvel + free_dof_adr_;
  // freejoint 线速度是世界系，评测必须先转至机身系，且不输入 Actor。
  return pelvisQuaternion().conjugate() * Eigen::Vector3d(v[0], v[1], v[2]);
}

Eigen::Vector3d MujocoSim::bodyAngularVelocity() const {
  const auto* w = data_->qvel + free_dof_adr_ + 3;
  // mjJNT_FREE 的 qvel 后三维已经是机身系角速度，禁止重复旋转。
  return {w[0], w[1], w[2]};
}

double MujocoSim::tiltAngle() const {
  return std::acos(std::clamp(-projectedGravity().z(), -1.0, 1.0));
}

bool MujocoSim::fallen() const {
  return tiltAngle() > 1.05 || data_->xpos[3 * pelvis_body_id_ + 2] < 0.35;
}

bool MujocoSim::finiteState() const {
  for (int i = 0; i < model_->nq; ++i) if (!std::isfinite(data_->qpos[i])) return false;
  for (int i = 0; i < model_->nv; ++i) if (!std::isfinite(data_->qvel[i])) return false;
  return true;
}

std::vector<std::vector<float>> MujocoSim::rawObservationTerms() const {
  std::vector<std::vector<float>> terms;
  for (const auto& term : config_.observations) {
    std::vector<float> frame;
    frame.reserve(term.dimension());
    if (term.name == "base_ang_vel" || term.name == "projected_gravity") {
      const Eigen::Vector3d v = term.name == "base_ang_vel" ? bodyAngularVelocity() : projectedGravity();
      for (int i = 0; i < 3; ++i) frame.push_back(static_cast<float>(v[i]));
    } else if (term.name == "velocity_commands") {
      for (const double x : command_) frame.push_back(static_cast<float>(x));
    } else if (term.name == "last_action") {
      frame.assign(last_action_.begin(), last_action_.end());
    } else {
      for (std::size_t p = 0; p < kJoints; ++p) {
        const auto& b = joints_[config_.joint_ids_map[p]];
        const double x = term.name == "joint_pos_rel"
            ? data_->qpos[b.qpos_adr] - config_.default_joint_pos[p] : data_->qvel[b.dof_adr];
        frame.push_back(static_cast<float>(x));
      }
    }
    terms.push_back(std::move(frame));
  }
  return terms;
}

void MujocoSim::applyPd() {
  std::size_t saturated = 0;
  for (std::size_t p = 0; p < kJoints; ++p) {
    const int s = config_.joint_ids_map[p];
    const auto& b = joints_[s];
    // Kp/Kd 按 SDK 序；q_des 按 Policy 序。这里只有这一层显式 PD。
    const double raw_tau = (state_ == State::E_STOP ? 0.0 :
        config_.stiffness[s] * (desired_position_[p] - data_->qpos[b.qpos_adr])) -
        config_.damping[s] * data_->qvel[b.dof_adr];
    data_->ctrl[b.act_id] = std::clamp(raw_tau, -b.torque_limit, b.torque_limit);
    if (std::abs(raw_tau) >= b.torque_limit) ++saturated;
  }
  if (state_ == State::RL_WALK)
    evaluation_.peak_saturation_ratio = std::max(evaluation_.peak_saturation_ratio,
        static_cast<double>(saturated) / kJoints);
}

void MujocoSim::applyHarness() {
  const auto* pos = data_->xpos + 3 * pelvis_body_id_;
  const auto* world_vel = data_->qvel + free_dof_adr_;
  const double mass = model_->body_subtreemass[pelvis_body_id_];
  const double weight = mass * std::max(0.0, -model_->opt.gravity[2]);
  auto* wrench = data_->xfrc_applied + 6 * pelvis_body_id_;
  // 吊带承担自重，用有上限的弹簧和阻尼约束骨盆平移。竖直方向只拉不推。
  for (int axis = 0; axis < 2; ++axis)
    wrench[axis] = mass * std::clamp(-20.0 * pos[axis] - 8.0 * world_vel[axis], -5.0, 5.0);
  wrench[2] = std::clamp(weight + mass * (50.0 * (kHarnessHeight - pos[2]) - 14.0 * world_vel[2]),
                         0.0, weight + 5.0 * mass);
  // xfrc_applied 使用世界系。恢复力矩拉正竖直轴，角速度阻尼抑制起立时的摆动。
  const auto orientation = pelvisQuaternion();
  const Eigen::Vector3d up = orientation * Eigen::Vector3d::UnitZ();
  const Eigen::Vector3d world_omega = orientation * bodyAngularVelocity();
  const Eigen::Vector3d torque = 1000.0 * up.cross(Eigen::Vector3d::UnitZ()) - 80.0 * world_omega;
  for (int axis = 0; axis < 3; ++axis) wrench[3 + axis] = std::clamp(torque[axis], -60.0, 60.0);
}

void MujocoSim::applyExternalForces() {
  // 每步重建外力，RL_WALK 中唯一可写入的来源是显式手动推扰。
  mju_zero(data_->xfrc_applied, 6 * model_->nbody);
  if (state_ == State::STAND_UP && standup_mode_ == StandupMode::Harness) applyHarness();
  if (state_ != State::E_STOP && data_->time + 1e-10 < push_end_time_)
    data_->xfrc_applied[6 * pelvis_body_id_ + 1] += 100.0;
}

void MujocoSim::printDebugTick() const {
  double max_q_rel = 0.0, max_action = 0.0, max_tau = 0.0;
  for (std::size_t p = 0; p < kJoints; ++p) {
    const auto& joint = joints_[config_.joint_ids_map[p]];
    max_q_rel = std::max(max_q_rel, std::abs(data_->qpos[joint.qpos_adr] - config_.default_joint_pos[p]));
    max_action = std::max(max_action, std::abs(static_cast<double>(last_action_[p])));
    max_tau = std::max(max_tau, std::abs(data_->ctrl[joint.act_id]));
  }
  const auto gravity = projectedGravity();
  const auto angular = bodyAngularVelocity();
  std::ostringstream line;
  line << std::fixed << std::setprecision(6)
       << "RL tick " << evaluation_.inference_us.size() << ": t=" << data_->time
       << " pelvis_z=" << data_->xpos[3 * pelvis_body_id_ + 2] << " tilt=" << tiltAngle()
       << " projected_gravity=[" << gravity.x() << ", " << gravity.y() << ", " << gravity.z() << ']'
       << " base_ang_vel=[" << angular.x() << ", " << angular.y() << ", " << angular.z() << ']'
       << " max_|q_rel|=" << max_q_rel << " max_|action|=" << max_action << " max_|tau|=" << max_tau;
  std::cout << line.str() << '\n';
}

void MujocoSim::sampleEvaluation() {
  const auto v = bodyLinearVelocity();
  const auto w = bodyAngularVelocity();
  const std::array<double, 3> measured = {v.x(), v.y(), w.z()};
  for (std::size_t i = 0; i < measured.size(); ++i) {
    const double error = measured[i] - command_[i];
    evaluation_.squared_error[i] += error * error;
  }
  ++evaluation_.samples;
  evaluation_.walking_time = data_->time - walk_start_time_;
}

void MujocoSim::step(bool auto_walk) {
  if (!finiteState()) {
    emergencyStop("non_finite_state");
    throw std::runtime_error("MuJoCo state contains NaN/Inf");
  }
  if (state_ != State::E_STOP && fallen()) emergencyStop("fall_detected");
  if (state_ == State::STAND_UP) {
    const double t = std::clamp(data_->time / kStandSeconds, 0.0, 1.0);
    const double blend = t * t * (3.0 - 2.0 * t);
    for (std::size_t p = 0; p < kJoints; ++p)
      desired_position_[p] = initial_position_[p] + blend * (config_.default_joint_pos[p] - initial_position_[p]);
    if (data_->time + 1e-10 >= kStandSeconds && (auto_walk || walk_requested_)) enterWalk();
  }
  const bool walking = state_ == State::RL_WALK;
  const bool inference_tick = walking && rl_tick_ % config_.decimation == 0;
  if (inference_tick) {
    try {
      const auto obs = observations_.push(rawObservationTerms());
      const auto action = policy_.infer(obs);
      // 每次推理仅执行一次 scale + offset；last_action 保存未处理的原始动作。
      for (std::size_t p = 0; p < kJoints; ++p)
        desired_position_[p] = config_.action_clip[p].apply(
            static_cast<double>(action[p]) * config_.action_scale[p] + config_.action_offset[p]);
      last_action_ = action;
      evaluation_.inference_us.push_back(policy_.lastInferenceUs());
    } catch (...) {
      emergencyStop("policy_error");
      throw;
    }
  }
  applyPd();
  if (inference_tick && evaluation_.inference_us.size() <= debug_ticks_) printDebugTick();
  applyExternalForces();
  const double before = data_->time;
  mj_step(model_.get(), data_.get());
  // mj_step 后刷新运动学，确保跌倒判定/渲染使用同一时刻的 qpos 和 xpos。
  mj_forward(model_.get(), data_.get());
  if (!finiteState() || std::abs(data_->time - before - kPhysicsDt) > 1e-9) {
    emergencyStop("physics_error");
    throw std::runtime_error("MuJoCo physics became unstable or reset time");
  }
  if (walking) {
    sampleEvaluation();
    ++rl_tick_;
  }
  if (state_ != State::E_STOP && fallen()) emergencyStop("fall_detected");
}

void MujocoSim::printReport(const std::string& reason) const {
  std::cout << std::fixed << std::setprecision(6)
            << "=== Sim2Sim evaluation (RL_WALK samples only) ===\n"
            << "Survival time: " << evaluation_.walking_time << " s\n"
            << "Total simulation time: " << data_->time << " s\n"
            << "Termination reason: " << reason << '\n';
  if (evaluation_.samples) {
    std::cout << "Body-frame tracking RMSE [vx, vy, wz]: [";
    for (std::size_t i = 0; i < 3; ++i) {
      if (i) std::cout << ", ";
      std::cout << std::sqrt(evaluation_.squared_error[i] / evaluation_.samples);
    }
    std::cout << "] (m/s, m/s, rad/s); samples=" << evaluation_.samples << '\n';
  } else {
    std::cout << "Body-frame tracking RMSE [vx, vy, wz]: N/A (no RL_WALK samples)\n";
  }
  if (!evaluation_.inference_us.empty()) {
    auto sorted = evaluation_.inference_us;
    std::sort(sorted.begin(), sorted.end());
    const double mean = std::accumulate(sorted.begin(), sorted.end(), 0.0) / sorted.size();
    const std::size_t p99 = static_cast<std::size_t>(std::ceil(0.99 * sorted.size())) - 1;
    std::cout << "ONNX inference mean/P99: " << mean << " / " << sorted[p99] << " us; calls=" << sorted.size() << '\n';
  } else {
    std::cout << "ONNX inference mean/P99: N/A (no calls)\n";
  }
  std::cout << "Peak torque saturation ratio: " << evaluation_.peak_saturation_ratio << " ("
            << 100.0 * evaluation_.peak_saturation_ratio << "% of 29 joints per physics step)\n";
}

int MujocoSim::runHeadless(double duration) {
  std::cout << "Headless command=[" << command_[0] << ", " << command_[1] << ", " << command_[2]
            << "]; requested RL duration=" << duration << " s\n";
  try {
    while (state_ != State::E_STOP && evaluation_.walking_time + 1e-10 < duration) step(true);
  } catch (...) {
    printReport(termination_reason_.empty() ? "runtime_error" : termination_reason_);
    throw;
  }
  printReport(state_ == State::E_STOP ? termination_reason_ : "duration_reached");
  return state_ == State::E_STOP ? 2 : 0;
}

int MujocoSim::runGui(double duration) {
  Gui gui(*this);
  gui.initialize();
  std::cout << "GUI: Enter=walk, W/S=vx, A/D=vy, Q/E=wz, Space=zero, P=push, Backspace=E_STOP, R=reset\n";
  // 按墙钟时间推进固定 0.002 s 物理步；渲染不改变控制频率。
  auto last = std::chrono::steady_clock::now();
  double accumulator = 0.0;
  std::string reason = "window_closed";
  try {
    while (!glfwWindowShouldClose(gui.window)) {
      glfwPollEvents();
      const auto now = std::chrono::steady_clock::now();
      accumulator += std::chrono::duration<double>(now - last).count();
      last = now;
      // 暂停/拖动窗口后限制补帧，避免长时间阻塞交互；仿真步长始终不变。
      accumulator = std::min(accumulator, 0.1);
      while (accumulator >= kPhysicsDt) {
        step(false);
        accumulator -= kPhysicsDt;
        if (duration > 0.0 && evaluation_.walking_time + 1e-10 >= duration) {
          reason = "duration_reached";
          glfwSetWindowShouldClose(gui.window, GLFW_TRUE);
          break;
        }
      }
      gui.render();
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  } catch (...) {
    printReport(termination_reason_.empty() ? "runtime_error" : termination_reason_);
    throw;
  }
  printReport(state_ == State::E_STOP ? termination_reason_ : reason);
  return state_ == State::E_STOP ? 2 : 0;
}
}  // namespace g1
