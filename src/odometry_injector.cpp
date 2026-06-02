#include <deque>
#include <atomic>
#include <fstream>
#include <functional>
#include <memory>
#include <iostream>
#include <optional>
#include <set>
#include <shared_mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
#include <boost/format.hpp>

#include <ament_index_cpp/get_package_share_directory.hpp>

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
#include <glim/util/config.hpp>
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
        T_odom_sensor(Eigen::Isometry3d::Identity()) {}

  OdomFrame(double stamp, const Eigen::Isometry3d& T)
      : stamp(stamp), valid(true), T_odom_sensor(T) {}

public:
  double stamp;
  bool valid;
  Eigen::Isometry3d T_odom_sensor;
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
    current_pose_id = 0;
    T_child_sensor = Eigen::Isometry3d::Identity();
    odom_factor_precisions << 1e3, 1e3, 1e3, 1e2, 1e2, 1e2;
    odom_topic = "/devo/odometry";
    odom_stamp_offset = 0.0;

    load_config();

    OdometryEstimationCallbacks::on_smoother_update.add(
      std::bind(&OdometryInjector::on_smoother_update, this, _1, _2, _3, _4)
    );

    //OdometryEstimationCallbacks::on_marginalized_keyframes.add(
    //  std::bind(&OdometryInjector::on_marginalized_keyframes, this, _1)
    //);

    OdometryEstimationCallbacks::on_update_keyframes.add(
      std::bind(&OdometryInjector::on_update_keyframes, this, _1)
    );

    OdometryEstimationCallbacks::on_new_frame.add(
        std::bind(&OdometryInjector::on_new_frame, this, _1));
    
    guik::LightViewer::instance()->invoke([this](){
      smoother_viewer = guik::LightViewer::instance()->sub_viewer("odometry injector viewer");
      smoother_viewer->register_ui_callback("nodes_and_factors_callback", [this] { simple_viewer_callback(); });
      smoother_viewer->register_ui_callback("odometry_validation", [this] { ui_callback(); });

      hovered = glk::make_shared<guik::HoveredDrawings>(smoother_viewer);
      smoother_viewer->register_ui_callback("hovered", hovered->create_callback()); 

      smoother_viewer->set_pos(Eigen::Vector2i(100, 800));
      smoother_viewer->set_draw_xy_grid(false);
      smoother_viewer->use_topdown_camera_control(1.0);
      smoother_viewer->enable_info_buffer(); // to store additional information to debug each value.

    });







    trajectory.reset(new TrajectoryManager);

    // Sets up a thread for the sub_viewer
    //thread = std::thread([this] { viewer_loop(); });

    logger->info("Odometry Extension Initialized!");
  }

  ~OdometryInjector() {
    kill_switch = true;
    if (thread.joinable()) {
      thread.join();
    }
  }

  /**
   * @brief Create subscriptions (GLIM interface)
   */
  std::vector<GenericTopicSubscription::Ptr>
  create_subscriptions() override {
 
    const auto odom_sub =
        std::make_shared<TopicSubscription<nav_msgs::msg::Odometry>>(
            odom_topic,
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
        msg->header.stamp.nanosec * 1e-9 +
        odom_stamp_offset;
 
    const auto& p = msg->pose.pose.position;
    const auto& q = msg->pose.pose.orientation;
 
    Eigen::Quaterniond quat(q.w, q.x, q.y, q.z);
    if (quat.norm() < 1e-12) {
      logger->warn("Dropping odometry message with invalid orientation at stamp={:.6f}", stamp);
      return;
    }
    quat.normalize();
 
    Eigen::Isometry3d T_odom_child = Eigen::Isometry3d::Identity();
    T_odom_child.linear() = quat.toRotationMatrix();
    T_odom_child.translation() = Eigen::Vector3d(p.x, p.y, p.z);

    const Eigen::Isometry3d T_odom_sensor = T_odom_child * T_child_sensor;
 
    input_vodom_frames.push_back(
        OdomFrame::Ptr(new OdomFrame(stamp, T_odom_sensor)));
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
  std::string resolve_config_path() const {
    const auto exists = [](const std::string& path) {
      std::ifstream ifs(path);
      return ifs.good();
    };

    const std::string global_path =
        glim::GlobalConfig::get_config_path("config_odometry_injector");
    if (exists(global_path)) {
      return global_path;
    }

    const std::string legacy_global_path =
        glim::GlobalConfig::get_config_path("odometry_injector");
    if (exists(legacy_global_path)) {
      return legacy_global_path;
    }

    try {
      const std::string share_path =
          ament_index_cpp::get_package_share_directory("glim_odometry_injector") +
          "/config/odometry_injector.json";
      if (exists(share_path)) {
        return share_path;
      }
    } catch (const std::exception& e) {
      logger->debug("Package share lookup failed: {}", e.what());
    }

    const std::string source_path = "config/odometry_injector.json";
    if (exists(source_path)) {
      return source_path;
    }

    return "";
  }

  void load_config() {
    const std::string config_path = resolve_config_path();
    if (config_path.empty()) {
      logger->warn("No odometry injector config found; using built-in defaults");
      return;
    }

    logger->info("Loading odometry injector config from {}", config_path);
    glim::Config config(config_path);
    odom_topic = config.param<std::string>("odometry_injector", "odom_topic", odom_topic);
    odom_stamp_offset = config.param<double>("odometry_injector", "stamp_offset", odom_stamp_offset);
    T_child_sensor = config.param<Eigen::Isometry3d>(
        "odometry_injector",
        "T_child_sensor",
        T_child_sensor);

    const double rotation_precision =
        config.param<double>("odometry_injector", "rotation_precision", 1e3);
    const double translation_precision =
        config.param<double>("odometry_injector", "translation_precision", 1e2);
    odom_factor_precisions << rotation_precision, rotation_precision, rotation_precision,
                              translation_precision, translation_precision, translation_precision;

  }

  void drain_vodom_frames() {
    const auto new_frames = input_vodom_frames.get_all_and_clear();
    for (const auto& frame : new_frames) {
      if (!vodom_frames_queue.empty() &&
          frame->stamp <= vodom_frames_queue.back()->stamp) {
        logger->warn(
            "Dropping non-monotonic odometry message stamp={:.6f} last={:.6f}",
            frame->stamp,
            vodom_frames_queue.back()->stamp);
        continue;
      }

      vodom_frames_queue.push_back(frame);
    }
  }

  void create_factors() {
    drain_vodom_frames();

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
 
      Eigen::Quaterniond q0(f0->T_odom_sensor.linear());
      Eigen::Quaterniond q1(f1->T_odom_sensor.linear());
 
      Eigen::Vector3d t0 = f0->T_odom_sensor.translation();
      Eigen::Vector3d t1 = f1->T_odom_sensor.translation();
 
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
 
    auto factor =
        gtsam::make_shared<
            gtsam::BetweenFactor<gtsam::Pose3>>(
            X(odom_frames_queue[0]->id),
            X(odom_frames_queue[1]->id),
            gtsam::Pose3(odom_delta.matrix()),
            gtsam::noiseModel::Diagonal::Precisions(
                odom_factor_precisions));
 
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
 
 

  void simple_viewer_callback(){

    //DO THE DRAWING LOGIC!

    // If there is no change to the graph we do not need to update nothing!
    if(!new_smoother_update || freeze_graph){
      return;
    }

    //smoother_viewer->update_drawable("solid_sphere", glk::Primitives::sphere(), guik::Rainbow().translate(0.0f, 0.0f, 0.0f));

    if(show_edges){
      std::shared_lock<std::shared_mutex> lock(poses_mutex);
      for (auto it = odometry_poses.begin(); it != odometry_poses.end(); ++it) {
          if ((it->first < (current_pose_id - graph_size))) {
              smoother_viewer->remove_drawable("pose_sphere_" + std::to_string(it->first));
              continue;
          } 
          
          Eigen::Vector3f center = it->second.translation().cast<float>();
          Eigen::Affine3f transform = Eigen::Affine3f::Identity();
          transform.translate(center);
          transform.scale(pose_radius);

          smoother_viewer->update_drawable(
              "pose_sphere_" + std::to_string(it->first),
              glk::Primitives::sphere(),
              guik::FlatColor(0.2f, 1.0f, 0.3f, poses_alpha, transform.matrix()).add("info_values", Eigen::Vector4i(it->first, 0, 0, 0))
          );
          hovered->add_text_on("pose_sphere_" + std::to_string(it->first), "x" + std::to_string(it->first));

          if ((it->first == (current_pose_id - graph_size))) {
              // Keep the older pose at the center of the camera view

              //Find the youngest pose center
              Eigen::Vector3f new_center = odometry_poses[current_pose_id].translation().cast<float>();
              Eigen::Vector3f view_center = (center + new_center) / 2.0f;

              smoother_viewer->lookat(view_center);
              continue;
          } 

      }
    }



    if (show_factors) {
      std::shared_lock<std::shared_mutex> lock(factors_mutex);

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



    new_smoother_update = false;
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

    for (const auto& key_value : new_values) {
      accumulated_values_.insert_or_assign(key_value.key, key_value.value);
    }


    // Print the current state of the smoother
    //smoother.print("IncrementalFixedLagSmoother state: ");

    // Print all factors in the new graph
    //new_factors.print("New factors being added: ");
    // Print all new variable values
    //new_values.print("New variable values: ");

    // Print the errors:
    //gtsam::Values full_values = smoother.calculateEstimate();
    //full_values.insert(new_values);
    //new_factors.printErrors(full_values);


    //Extract Poses from the graph and store them in an odometry factor.
    update_poses(new_values);
    update_factors(new_factors);

    new_smoother_update = true;

  }







    void on_update_keyframes(const std::vector<EstimationFrame::ConstPtr>& keyframes) { current_keyframes = keyframes; }



  void update_poses(const gtsam::Values& values) {
    std::unique_lock<std::shared_mutex> lock(poses_mutex);
    for (const auto& key_value : values) {
      const gtsam::Symbol symbol(key_value.key);
      if (symbol.chr() == 'x') {
        // O(1) average insertion/update
        odometry_poses[symbol.index()] = key_value.value.cast<gtsam::Pose3>();
        if (symbol.index()>current_pose_id){
          current_pose_id = symbol.index();
        }
      }
    }
  }

  void prune_old_poses(int max_index_to_keep) {
    std::unique_lock<std::shared_mutex> lock(poses_mutex);
    // With unordered_map, you need to iterate and erase
    for (auto it = odometry_poses.begin(); it != odometry_poses.end(); ) {
      if (it->first < max_index_to_keep) {
        it = odometry_poses.erase(it);
      } else {
        ++it;
      }
    }
  }

  void update_factors(const gtsam::NonlinearFactorGraph new_factors){

      std::unique_lock<std::shared_mutex> lock(factors_mutex);
    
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
          //TODO!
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





    //auto& io = ImGui::GetIO();
    //  if (!io.WantCaptureMouse && io.MouseClicked[ImGuiMouseButton_Right]) {
    //        smoother_viewer->append_text("working...");
    //};


    ImGuiIO& io = ImGui::GetIO();
    if (ImGui::IsWindowHovered() && ImGui::IsMouseClicked(0)) {
        float depth = smoother_viewer->pick_depth({io.MousePos.x, io.MousePos.y});

        
      
        // If the clicked pixel is a foreground object
        if (depth < 1.0f) {
          // Pick the info_values of the clicked pixel
          ImVec2 mouse = ImGui::GetMousePos();
          ImVec2 win   = ImGui::GetWindowPos();

          Eigen::Vector4i info =
            smoother_viewer->pick_info({mouse.x - win.x, mouse.y - win.y});

          if (info[0] < 0) {
            logger->info("No pick result");
          } else {
              if (accumulated_values_.exists(gtsam::Symbol('x', info[0]))) {
                  gtsam::Pose3 pose = accumulated_values_.at<gtsam::Pose3>(gtsam::Symbol('x', info[0]));

                  std::stringstream ss;
                  //ss << "Pose estimate:\n" << pose.print() << "\n";
                  smoother_viewer->append_text(ss.str());

              } else{
                  smoother_viewer->append_text("did not work I guess");
              }
            
          }
          

        }
    }

    // Create a window, for now I won't create a new window
      ImGui::Begin("OptionsPanel");
      // Checkboxes
      ImGui::Text("Checkboxes:");
      ImGui::Checkbox("Show Factor", &show_factors);
      ImGui::Checkbox("Show Edges", &show_edges);
      ImGui::Checkbox("Show Errors", &show_errors);
      ImGui::Checkbox("Freeze Graph", &freeze_graph);
      ImGui::Separator(); // Horizontal line
      // Sliders
      ImGui::Text("Sliders:");
      ImGui::SliderFloat("Float Slider", &sliderValue, 0.0f, 1.0f);
      ImGui::SliderFloat("Pose Radius", &pose_radius, 0.0f, 0.2f);
      ImGui::SliderInt("Graph Size", &graph_size, 0, 100);
      ImGui::Separator();

      /*auto& io = ImGui::GetIO();
      if (!io.WantCaptureMouse && io.MouseClicked[ImGuiMouseButton_Right]) {
        float depth = smoother_viewer->pick_depth({io.MousePos.x, io.MousePos.y});
      
        // If the clicked pixel is a foreground object
        if (depth < 1.0f) {
          // Pick the info_values of the clicked pixel
          Eigen::Vector4i info = smoother_viewer->pick_info({io.MousePos.x, io.MousePos.y});
          
        if (accumulated_values_.exists(info[0])) {
            gtsam::Pose3 pose = accumulated_values_.at<gtsam::Pose3>(info[0]);
            smoother_viewer->append_text("it exists?");
        } else{
            smoother_viewer->append_text("did not work I guess");
        }
        }
      };*/

      ImGui::End();

  }
 






private:
  std::shared_ptr<spdlog::logger> logger;
 
  std::deque<EstimationFrame::ConstPtr> odom_frames_queue;
  std::deque<OdomFrame::ConstPtr> vodom_frames_queue;
  std::unique_ptr<TrajectoryManager> trajectory;
  
  std::unordered_map<int, gtsam::Pose3> odometry_poses;
  std::shared_mutex poses_mutex;

  std::vector<std::pair<std::weak_ptr<gtsam::NonlinearFactor>, FactorLineGetter>> new_factor_lines;
  std::shared_mutex factors_mutex;

 
  ConcurrentVector<EstimationFrame::ConstPtr> input_odom_frames;
  ConcurrentVector<OdomFrame::ConstPtr> input_vodom_frames;
  ConcurrentVector<gtsam::NonlinearFactor::shared_ptr> new_factors_queue;

  std::string odom_topic;
  double odom_stamp_offset;
  Eigen::Isometry3d T_child_sensor;
  gtsam::Vector6 odom_factor_precisions;
 
  gtsam::NonlinearFactorGraph local_graph;
  gtsam::Values accumulated_values_;

  // ImGUI options:
  bool show_factors = true;
  bool show_edges = true;
  bool show_errors = false;
  bool freeze_graph = false;
  float sliderValue = 0.8f;
  float factors_alpha = 0.8f;
  int graph_size = 5;
  float pose_radius = 0.01f;
  float poses_alpha = 0.9f;
 
  // Tracks which factor edges were injected by this module (for coloring)
  std::set<std::pair<gtsam::Key, gtsam::Key>> injected_factor_keys;

  std::shared_ptr<guik::LightViewerContext> smoother_viewer;
  std::shared_ptr<guik::HoveredDrawings> hovered;
  std::vector<EstimationFrame::ConstPtr> current_keyframes;
  
  std::atomic_bool new_smoother_update;
  std::atomic_bool kill_switch;
  std::atomic_int current_pose_id;

  std::thread thread;
};
 
}  // namespace glim
 
extern "C" glim::ExtensionModule* create_extension_module() {
  return new glim::OdometryInjector();
}
