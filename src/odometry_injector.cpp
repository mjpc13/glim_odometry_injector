#include <deque>
#include <memory>
#include <iostream>
#include <boost/format.hpp>


#include <gtsam/nonlinear/GraphvizFormatting.h>

#include <gtsam/inference/Symbol.h>
#include <gtsam/geometry/Pose3.h>
#include <gtsam/slam/BetweenFactor.h>
#include <glim/util/extension_module_ros2.hpp>



#include <gtsam_points/optimizers/incremental_fixed_lag_smoother_ext.hpp>
#include <gtsam_points/optimizers/incremental_fixed_lag_smoother_with_fallback.hpp>
#include <gtsam_points/factors/integrated_matching_cost_factor.hpp>


#include <glim/odometry/callbacks.hpp>

#include <glim/util/concurrent_vector.hpp>
#include <glim/util/extension_module.hpp>
#include <glim/util/logging.hpp>
#include <glim/odometry/estimation_frame.hpp>
#include <glim/util/trajectory_manager.hpp>


#include <nav_msgs/msg/odometry.hpp>


#include <glk/primitives/primitives.hpp>
#include <glk/thin_lines.hpp>
#include <guik/hovered_drawings.hpp>
#include <guik/viewer/light_viewer.hpp>
#ifdef GTSAM_POINTS_USE_CUDA
#include <gtsam_points/factors/integrated_vgicp_factor_gpu.hpp>
#endif


namespace glim {

using gtsam::symbol_shorthand::X;
using FactorLine = std::tuple<Eigen::Vector3f, Eigen::Vector3f, Eigen::Vector4f, Eigen::Vector4f>;
using FactorLineGetter = std::function<std::optional<FactorLine>(const gtsam::NonlinearFactor*)>;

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
    using std::placeholders::_2;
    using std::placeholders::_3;
    using std::placeholders::_4;

    kill_switch = false;
    new_smoother_update = false;

    OdometryEstimationCallbacks::on_smoother_update.add(
      std::bind(&OdometryInjector::on_smoother_update, this, _1, _2, _3, _4)
    );

    //OdometryEstimationCallbacks::on_marginalized_keyframes.add(
    //  std::bind(&OdometryInjector::on_marginalized_keyframes, this, _1)
    //);

    //OdometryEstimationCallbacks::on_update_keyframes.add(
    //  std::bind(&OdometryInjector::on_update_keyframes, this, _1)
    //);

    OdometryEstimationCallbacks::on_new_frame.add(
        std::bind(&OdometryInjector::on_new_frame, this, _1));

    guik::LightViewer::instance()->register_ui_callback("odometry_validation", [this] { ui_callback(); });

    trajectory.reset(new TrajectoryManager);

    // Was the smoother graph updated? NEW VAR
    // ADD THE KILL_SWITCH

    // Sets up a thread for the sub_viewer
    thread = std::thread([this] { viewer_loop(); });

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

    trajectory->add_odom(frame->stamp, frame->T_world_sensor(), 2);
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
 
    // Track this as an injected odometry factor for visualization
    injected_factor_keys.insert({
      X(odom_frames_queue[0]->id),
      X(odom_frames_queue[1]->id)
    });
 
    new_factors_queue.push_back(factor);
 
    odom_frames_queue.pop_front();
    vodom_frames_queue.erase(
        vodom_frames_queue.begin(),
        vodom_frames_queue.begin() + right - 1);
 
    return create_factors();
  }
 
 

  void viewer_loop(){

    // Setup initial viewer and sub-viewer;
    auto smoother_viewer = guik::LightViewer::instance()->sub_viewer("odometry injector viewer");
    auto hovered = glk::make_shared<guik::HoveredDrawings>(smoother_viewer);
    smoother_viewer->register_ui_callback("hovered", hovered->create_callback());

    smoother_viewer->set_pos(Eigen::Vector2i(100, 800));
    smoother_viewer->set_draw_xy_grid(false);
    smoother_viewer->use_topdown_camera_control(3.0);

    while(!kill_switch){

      //DO THE DRAWING LOGIC!

      // If there is no change to the graph we do not need to update nothing!
      if(!new_smoother_update){
        continue;
      }





    }

  }


  /**
   * @brief Inject odometry factors and draw factor graph edges
   *
   */
  void on_smoother_update(
      gtsam_points::IncrementalFixedLagSmootherExtWithFallback& smoother,
      gtsam::NonlinearFactorGraph& new_factors,
      gtsam::Values& new_values,
      gtsam::FixedLagSmootherKeyTimestampMap& new_stamps)
  {
    // Inject our odometry factors into the smoother update
    auto factors = new_factors_queue.get_all_and_clear();
    new_factors.add(factors);
 
    // Store the full graph and full current estimate for visualization
    local_graph = new_factors;
    local_values = smoother.calculateEstimate();

    // Print the current state of the smoother
    //smoother.print("IncrementalFixedLagSmoother state: ");

    // Print all factors in the new graph
    //new_factors.print("New factors being added: ");

    // Print all new variable values
    //new_values.print("New variable values: ");

    // RESET THE GRAPH?


    // Draws edges on the render thread in a new viewer
    guik::LightViewer::instance()->invoke([this, new_factors, new_values](){
      
      auto smoother_viewer = guik::LightViewer::instance()->sub_viewer("odometry injector viewer");
      auto hovered = glk::make_shared<guik::HoveredDrawings>(smoother_viewer);
      smoother_viewer->register_ui_callback("hovered", hovered->create_callback());

      smoother_viewer->set_pos(Eigen::Vector2i(100, 800));
      smoother_viewer->set_draw_xy_grid(false);
      smoother_viewer->use_topdown_camera_control(3.0);


      // Draw Poses of the GRAPH!
      for (const auto& value : new_values) {
          gtsam::Symbol sym(value.key);

          // Only process pose variables (symbol 'x')
          if (sym.chr() == 'x') {
              const auto& pose = value.value.cast<gtsam::Pose3>();
              Eigen::Vector3f center = pose.translation().cast<float>();
              int idx = sym.index();

              // Create transform: translate to position and scale
              Eigen::Affine3f transform = Eigen::Affine3f::Identity();
              transform.translate(center);
              transform.scale(pose_radius);

              // Color based on index (rainbow effect)
              Eigen::Vector4f color(
                  0.5f + 0.5f * sin(idx * 0.1f),
                  0.5f + 0.5f * sin(idx * 0.1f + 2.0f),
                  0.5f + 0.5f * sin(idx * 0.1f + 4.0f),
                  poses_alpha
              );

              // Update sphere drawable
              smoother_viewer->update_drawable(
                  "pose_sphere_" + std::to_string(idx),
                  glk::Primitives::sphere(),
                  guik::FlatColor(0.2f, 1.0f, 0.3f, poses_alpha, transform.matrix())
              );
              hovered->add_text_on("pose_sphere_" + std::to_string(idx), std::to_string(idx));

              // Update odometry_poses for factor visualization
              odometry_poses[idx] = pose;
          }
      }



      // THIS CAN PROBABLY BE OUTSIDE OF THE INVOKE
      for (const auto& factor : new_factors){
        if (!factor) {
          continue;
        }
        //Unary Factors
        if (factor->keys().size() == 1) {



          const gtsam::Symbol symbol0(factor->keys()[0]);
          if (symbol0.chr() != 'x') {
            continue;
          }
          const int idx0 = symbol0.index();
          const auto matching_factor = dynamic_cast<gtsam_points::IntegratedMatchingCostFactor*>(factor.get()); //returns null if it is not of type IntegratedMatchingCostFactor*

          //If it is a matching factor
          if (matching_factor) {
            const auto l = [this, idx0](const gtsam::NonlinearFactor* factor) -> std::optional<FactorLine> {
              const auto found0 = odometry_poses.find(idx0);
              if (found0 == odometry_poses.end()) {
                return std::nullopt;
              }

              const Eigen::Vector3d pt1 = static_cast<const gtsam_points::IntegratedMatchingCostFactor*>(factor)->get_fixed_target_pose().translation();
              return std::make_tuple(
                found0->second.translation().cast<float>(),
                pt1.cast<float>(),
                Eigen::Vector4f(0.0f, 1.0f, 0.0f, factors_alpha),
                Eigen::Vector4f(1.0f, 0.0f, 0.0f, factors_alpha));
            };

            new_factor_lines.emplace_back(factor, l);
            continue;
          }

          #ifdef GTSAM_POINTS_USE_CUDA
            const auto gpu_factor = dynamic_cast<gtsam_points::IntegratedVGICPFactorGPU*>(factor.get());
            if (gpu_factor) {
              const auto l = [this, idx0](const gtsam::NonlinearFactor* factor) -> std::optional<FactorLine> {
                const auto found0 = odometry_poses.find(idx0);
                if (found0 == odometry_poses.end()) {
                  return std::nullopt;
                }

                const Eigen::Vector3f pt1 = static_cast<const gtsam_points::IntegratedVGICPFactorGPU*>(factor)->get_fixed_target_pose().translation();
                return std::make_tuple(found0->second.translation().cast<float>(), pt1.cast<float>(), Eigen::Vector4f(0.0f, 1.0f, 0.0f, factors_alpha), Eigen::Vector4f(1.0f, 0.0f, 0.0f, factors_alpha));
              };

              new_factor_lines.emplace_back(factor, l);
              continue;
            }
          #endif
        }

        // Constrains between consecutive nodes
        else if(factor->keys().size() == 2){

        }

      }// THIS CAN PROBABLY BE OUTSIDE OF THE INVOKE

      // I need to figure out how to print the spheres in the poses of each variable. Should be with the values!
      update_poses(new_values);

      //Show Factors
      if (show_factors) {

      std::vector<Eigen::Vector3f> line_vertices;
      std::vector<Eigen::Vector4f> line_colors;

      for (const auto& factor_line : new_factor_lines) {

          const auto factor = factor_line.first.lock();
          if (!factor) {
              continue;
          }

          const auto line = factor_line.second(factor.get());
          if (!line) {
              continue;
          }
          line_vertices.push_back(std::get<0>(*line));
          line_vertices.push_back(std::get<1>(*line));
          line_colors.push_back(std::get<2>(*line));
          line_colors.push_back(std::get<3>(*line));
      }

        auto lines = std::make_shared<glk::ThinLines>(line_vertices, line_colors);
        lines->set_line_width(4.0f);
        smoother_viewer->update_drawable("odometry_factors", lines, guik::VertexColor().set_alpha(factors_alpha));

      }

    });

  }
 


  void update_poses(const gtsam::Values& values) {
    for (const auto& key_value : values) {
      const gtsam::Symbol symbol(key_value.key);
      if (symbol.chr() == 'x') {
        // O(1) average insertion/update
        odometry_poses[symbol.index()] = key_value.value.cast<gtsam::Pose3>();
      }
    }
  }

  void prune_old_poses(int max_index_to_keep) {
    // With unordered_map, you need to iterate and erase
    for (auto it = odometry_poses.begin(); it != odometry_poses.end(); ) {
      if (it->first < max_index_to_keep) {
        it = odometry_poses.erase(it);
      } else {
        ++it;
      }
    }
  }

  /**
   * @brief ImGui UI callback (kept minimal — visualization is in the sub_viewer)
   */
  void ui_callback() {
    // Nothing needed here — all drawing happens in on_smoother_update
    // and on_update_keyframes via invoke(). Add ImGui controls here
    // if you want toggles for the different layers.

    // Create a window
      ImGui::Begin("Odometry Injector Options");
      // Checkboxes
      ImGui::Text("Checkboxes:");
      ImGui::Checkbox("Show Factor", &show_factors);
      ImGui::Checkbox("Show Edges", &show_edges);
      ImGui::Checkbox("Show Errors", &show_errors);
      ImGui::Separator(); // Horizontal line
      // Sliders
      ImGui::Text("Sliders:");
      ImGui::SliderFloat("Float Slider", &sliderValue, 0.0f, 1.0f);
      ImGui::SliderFloat("Pose Radius", &pose_radius, 0.0f, 0.2f);
      ImGui::SliderInt("Graph Size", &graph_size, 0, 100);
      ImGui::Separator();
      // Display current values
      ImGui::Text("Current Values:");
      ImGui::Text("Option 1: %s", show_factors ? "Enabled" : "Disabled");
      ImGui::Text("Option 2: %s", show_edges ? "Enabled" : "Disabled");
      ImGui::Text("Option 3: %s", show_errors ? "Enabled" : "Disabled");
      ImGui::Text("Float Slider Value: %.2f", sliderValue);
      ImGui::Text("Int Slider Value: %d", graph_size);
      // Add some logic based on checkboxes
      if (show_factors && show_edges) {
          ImGui::TextColored(ImVec4(0, 1, 0, 1), "Both options 1 and 2 are selected!");
      }
      ImGui::End();

  }
 
private:
  std::shared_ptr<spdlog::logger> logger;
 
  std::deque<EstimationFrame::ConstPtr> odom_frames_queue;
  std::deque<OdomFrame::ConstPtr> vodom_frames_queue;
  std::unique_ptr<TrajectoryManager> trajectory;
  std::unordered_map<int, gtsam::Pose3> odometry_poses;

  std::vector<std::pair<std::weak_ptr<gtsam::NonlinearFactor>, FactorLineGetter>> new_factor_lines;
 
  ConcurrentVector<EstimationFrame::ConstPtr> input_odom_frames;
  ConcurrentVector<gtsam::NonlinearFactor::shared_ptr> new_factors_queue;
 
  gtsam::NonlinearFactorGraph local_graph;
  gtsam::Values local_values;

  // ImGUI options:
  bool show_factors = true;
  bool show_edges = true;
  bool show_errors = false;
  float sliderValue = 0.8f;
  float factors_alpha = 0.8f;
  int graph_size = 5;
  float pose_radius = 0.1f;
  float poses_alpha = 0.7f;
 
  // Tracks which factor edges were injected by this module (for coloring)
  std::set<std::pair<gtsam::Key, gtsam::Key>> injected_factor_keys;
  
  std::atomic_bool new_smoother_update;
  std::atomic_bool kill_switch;
  std::thread thread;
};
 
}  // namespace glim
 
extern "C" glim::ExtensionModule* create_extension_module() {
  return new glim::OdometryInjector();
}