#include "mujoco_sim.hpp"

#include <charconv>
#include <cmath>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <string>

namespace {
void usage() {
  std::cout << "Usage: g1_sim2sim --model MODEL.xml --policy POLICY.onnx --config deploy.yaml\n"
            << "                   [--headless | --gui] [--duration SECONDS] [--cmd VX VY WZ]\n"
            << "                   [--standup-mode harness|direct] [--debug-ticks N]\n"
            << "Headless defaults to direct (RL_WALK at t=0) and an 8 s walk.\n"
            << "GUI defaults to harness (1 s STAND_UP, then wait for Enter) and unlimited duration.\n"
            << "Debug ticks print the first N policy calls (default 0).\n"
            << "Exit codes: 0=completed, 1=error, 2=E_STOP/fall. Paths are relative to cwd.\n";
}
double number(const std::string& text) {
  std::size_t used = 0;
  const double value = std::stod(text, &used);
  if (used != text.size() || !std::isfinite(value)) throw std::invalid_argument("invalid number: " + text);
  return value;
}
}  // namespace

int main(int argc, char** argv) {
  try {
    std::string model, policy, config;
    bool gui = false, mode_set = false, duration_set = false;
    double duration = 8.0;
    std::optional<g1::StandupMode> standup_mode;
    std::size_t debug_ticks = 0;
    std::array<double, 3> command{};
    for (int i = 1; i < argc; ++i) {
      const std::string arg = argv[i];
      const auto next = [&]() -> std::string {
        if (++i >= argc) throw std::invalid_argument("missing argument after " + arg);
        return argv[i];
      };
      if (arg == "--help" || arg == "-h") { usage(); return 0; }
      if (arg == "--model") model = next();
      else if (arg == "--policy") policy = next();
      else if (arg == "--config") config = next();
      else if (arg == "--duration") {
        duration = number(next());
        duration_set = true;
        if (duration <= 0.0) throw std::invalid_argument("duration must be positive");
      } else if (arg == "--cmd") {
        for (double& value : command) value = number(next());
      } else if (arg == "--standup-mode") {
        const auto mode = next();
        if (mode == "harness") standup_mode = g1::StandupMode::Harness;
        else if (mode == "direct") standup_mode = g1::StandupMode::Direct;
        else throw std::invalid_argument("--standup-mode must be harness or direct");
      } else if (arg == "--debug-ticks") {
        const auto count = next();
        const auto end = count.data() + count.size();
        const auto parsed = std::from_chars(count.data(), end, debug_ticks);
        if (parsed.ec != std::errc{} || parsed.ptr != end)
          throw std::invalid_argument("--debug-ticks must be a nonnegative integer");
      } else if (arg == "--gui" || arg == "--headless") {
        if (mode_set) throw std::invalid_argument("choose --gui or --headless exactly once");
        mode_set = true;
        gui = arg == "--gui";
      } else throw std::invalid_argument("unknown argument: " + arg);
    }
    if (model.empty() || policy.empty() || config.empty()) {
      usage();
      throw std::invalid_argument("--model, --policy and --config are required");
    }
    const auto mode = standup_mode.value_or(gui ? g1::StandupMode::Harness : g1::StandupMode::Direct);
    g1::MujocoSim sim(g1::DeployConfig::load(config), model, policy, mode, debug_ticks);
    sim.setCommand(command);
    if (sim.command() != command) std::cout << "Command clipped to configured base_velocity ranges\n";
    return gui ? sim.runGui(duration_set ? duration : 0.0) : sim.runHeadless(duration);
  } catch (const std::exception& error) {
    std::cerr << "Error: " << error.what() << '\n';
    return 1;
  }
}
