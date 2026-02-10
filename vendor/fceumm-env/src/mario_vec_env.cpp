// mario_vec_env.cpp - VectorMarioFCEUMMEnv implementation

#include "mario_vec_env.h"

#include <cstring>
#include <stdexcept>

// ---------------------------------------------------------------------------
// Constructor / Destructor
// ---------------------------------------------------------------------------

VectorMarioFCEUMMEnv::VectorMarioFCEUMMEnv(
    const std::string &rom_path,
    int num_envs,
    LevelMode level_mode,
    std::array<uint8_t, 2> default_level,
    bool auto_reset,
    float death_penalty,
    float reward_min,
    float reward_max
)
    : rom_path_(rom_path),
      num_envs_(num_envs),
      level_mode_(level_mode),
      default_level_(default_level),
      auto_reset_(auto_reset),
      reward_min_(reward_min),
      reward_max_(reward_max),
      current_levels_(num_envs),
      done_(num_envs, false),
      rng_(std::random_device{}())
{
    // Create vectorized emulator
    vec_emu_ = std::make_unique<VectorFCEUMMEmulator>(rom_path, num_envs);

    // Create MarioGame instances for each environment
    for (int i = 0; i < num_envs_; i++) {
        py::object ram_buffer = vec_emu_->memory_buffer(py::cast(i));
        auto ram_array = ram_buffer.cast<py::array_t<uint8_t>>();
        auto ram_info = ram_array.request();
        uint8_t *ram_ptr = static_cast<uint8_t *>(ram_info.ptr);
        
        auto game = std::make_unique<Mario::MarioGame>(ram_ptr);
        game->death_penalty = death_penalty;
        
        // Set target level for SINGLE mode
        if (level_mode_ == LevelMode::SINGLE) {
            auto level_data = Mario::get_level_data(default_level_[0], default_level_[1]);
            game->target_world = level_data[0];
            game->target_stage = level_data[1];
            game->target_area = level_data[2];
        }
        
        games_.push_back(std::move(game));
    }

    // Pre-warm level snapshots
    prewarm_snapshots();
}

VectorMarioFCEUMMEnv::~VectorMarioFCEUMMEnv() {
    close();
}

void VectorMarioFCEUMMEnv::close() {
    if (vec_emu_) {
        vec_emu_->close();
    }
}

// ---------------------------------------------------------------------------
// Helper Methods
// ---------------------------------------------------------------------------

int VectorMarioFCEUMMEnv::level_key(int world, int stage) const {
    return (world - 1) * 4 + (stage - 1);
}

void VectorMarioFCEUMMEnv::prewarm_snapshots() {
    if (level_mode_ == LevelMode::SINGLE) {
        // Only need default level
        create_snapshot_for_level(default_level_[0], default_level_[1]);
    } else {
        // Pre-warm all levels for SEQUENTIAL/RANDOM
        for (int i = 0; i < Mario::SMB_NUM_LEVELS; i++) {
            create_snapshot_for_level(
                Mario::SMB_LEVELS[i][0],
                Mario::SMB_LEVELS[i][1]
            );
        }
    }
}

void VectorMarioFCEUMMEnv::create_snapshot_for_level(
    int world,
    int level
) {
    // Map (world, level) to (world, stage, area)
    auto level_data = Mario::get_level_data(world, level);
    int key = level_key(level_data[0], level_data[1]);
    if (level_snapshots_.find(key) != level_snapshots_.end()) return;

    // Use first environment to create snapshot
    warm_up_single(level_data[0], level_data[1], level_data[2]);
    
    // Save snapshot (copy the data)
    py::bytes snapshot = vec_emu_->save_state(0);
    
    // Convert bytes to array for storage
    auto snapshot_buf = py::array_t<uint8_t>(snapshot.cast<std::string>().size());
    std::memcpy(
        snapshot_buf.mutable_data(),
        snapshot.cast<std::string>().data(),
        snapshot.cast<std::string>().size()
    );
    level_snapshots_[key] = snapshot_buf;
}

void VectorMarioFCEUMMEnv::load_level(int idx, int world, int level) {
    // Map (world, level) to (world, stage, area)
    auto level_data = Mario::get_level_data(world, level);
    int key = level_key(level_data[0], level_data[1]);
    
    // Create snapshot if needed
    if (level_snapshots_.find(key) == level_snapshots_.end()) {
        create_snapshot_for_level(world, level);
    }
    
    // Load snapshot - convert array back to bytes
    auto snapshot_array = level_snapshots_[key];
    auto info = snapshot_array.request();
    py::bytes snapshot_bytes(
        std::string(
            reinterpret_cast<const char*>(info.ptr),
            info.size
        )
    );
    vec_emu_->load_state(idx, snapshot_bytes);
    
    // Update state
    current_levels_[idx] = {
        static_cast<uint8_t>(world),
        static_cast<uint8_t>(level)
    };
    games_[idx]->reset_reward_state();
    done_[idx] = false;
}

void VectorMarioFCEUMMEnv::warm_up_single(int world, int stage, int area) {
    // Reset environment
    vec_emu_->reset(py::cast(0));
    auto &game = *games_[0];
    
    // Set target level for this warmup
    game.target_world = world;
    game.target_stage = stage;
    game.target_area = area;
    
    // Press start to skip title
    for (int i = 0; i < 10; i++) {
        vec_emu_->step(py::cast<uint8_t>(8), py::cast(0));  // START pressed
        game.write_stage();  // Write the level to RAM
    }
    
    vec_emu_->step(py::cast<uint8_t>(0), py::cast(0));  // Release START
    
    // Wait for game to start (time != 0)
    for (int i = 0; i < 500; i++) {
        if (game.time() != 0) break;
        
        vec_emu_->step(py::cast<uint8_t>(8), py::cast(0));
        game.write_stage();  // Keep writing level
        vec_emu_->step(py::cast<uint8_t>(0), py::cast(0));
        game.runout_prelevel_timer();
    }
    
    // Wait for time to start decreasing (game ready)
    int time_last = game.time();
    for (int i = 0; i < 100; i++) {
        if (game.time() < time_last) break;
        time_last = game.time();
        
        vec_emu_->step(py::cast<uint8_t>(0), py::cast(0));
    }
    
    // Skip any busy states
    int safety = 0;
    while ((game.is_busy() || game.is_world_over()) && safety < 100) {
        game.runout_prelevel_timer();
        vec_emu_->step(py::cast<uint8_t>(0), py::cast(0));
        safety++;
    }
}

std::array<uint8_t, 2> VectorMarioFCEUMMEnv::select_level_for_reset(int idx) {
    if (level_mode_ == LevelMode::SINGLE) {
        return default_level_;
    } else if (level_mode_ == LevelMode::RANDOM) {
        std::uniform_int_distribution<int> dist(0, Mario::SMB_NUM_LEVELS - 1);
        int level_idx = dist(rng_);
        return {
            Mario::SMB_LEVELS[level_idx][0],
            Mario::SMB_LEVELS[level_idx][1]
        };
    } else {  // SEQUENTIAL
        // Advance to next level
        if (done_[idx]) {
            auto &game = *games_[idx];
            int world = game.world();
            int stage = game.stage();
            
            // Find current level and get next
            for (int i = 0; i < Mario::SMB_NUM_LEVELS; i++) {
                if (Mario::SMB_LEVELS[i][0] == world &&
                    Mario::SMB_LEVELS[i][1] == stage) {
                    int next_idx = (i + 1) % Mario::SMB_NUM_LEVELS;
                    return {
                        Mario::SMB_LEVELS[next_idx][0],
                        Mario::SMB_LEVELS[next_idx][1]
                    };
                }
            }
        }
        
        // Default to first level if not found
        return {Mario::SMB_LEVELS[0][0], Mario::SMB_LEVELS[0][1]};
    }
}

void VectorMarioFCEUMMEnv::skip_occupied_states(int idx) {
    auto &game = *games_[idx];
    int safety = 0;
    while ((game.is_busy() || game.is_world_over()) && safety < 100) {
        game.runout_prelevel_timer();
        vec_emu_->step(py::cast<uint8_t>(0), py::cast(idx));
        safety++;
    }
}

void VectorMarioFCEUMMEnv::skip_end_of_world(int idx) {
    auto &game = *games_[idx];
    if (game.is_world_over()) {
        int time = game.time();
        int safety = 0;
        while (game.time() == time && safety < 500) {
            vec_emu_->step(py::cast<uint8_t>(0), py::cast(idx));
            safety++;
        }
    }
}

void VectorMarioFCEUMMEnv::kill_mario(int idx) {
    games_[idx]->kill_mario();
    vec_emu_->step(py::cast<uint8_t>(0), py::cast(idx));
}

// ---------------------------------------------------------------------------
// Gym API
// ---------------------------------------------------------------------------

py::tuple VectorMarioFCEUMMEnv::step(py::array_t<uint8_t> actions) {
    // Step all environments in parallel
    vec_emu_->step(actions, py::none());
    
    // Allocate return arrays
    auto rewards = py::array_t<float>({num_envs_});
    auto terminated = py::array_t<bool>({num_envs_});
    auto truncated = py::array_t<bool>({num_envs_});
    
    auto rewards_ptr = rewards.mutable_data();
    auto terminated_ptr = terminated.mutable_data();
    auto truncated_ptr = truncated.mutable_data();
    
    // Initialize truncated to false (not used in Mario)
    for (int i = 0; i < num_envs_; i++) {
        truncated_ptr[i] = false;
    }
    
    // Compute rewards and check termination for each environment
    for (int i = 0; i < num_envs_; i++) {
        auto &game = *games_[i];
        
        // Compute reward and clip
        float r = game.compute_reward();
        rewards_ptr[i] = std::max(reward_min_, std::min(reward_max_, r));
        
        // Check done
        bool is_done = game.done();
        done_[i] = is_done;
        terminated_ptr[i] = is_done;
        
        // Post-step logic for non-terminated environments
        if (!is_done) {
            if (game.is_dying()) {
                kill_mario(i);
            }
            if (level_mode_ != LevelMode::SINGLE) {
                skip_end_of_world(i);
            }
            game.skip_change_area();
            skip_occupied_states(i);
        }
    }
    
    // Collect info before auto-reset
    py::dict infos = collect_info();
    
    // Handle auto-reset for terminated environments
    if (auto_reset_) {
        // Create final_observation and final_info arrays if needed
        py::list final_obs(num_envs_);
        py::list final_info(num_envs_);
        bool has_terminated = false;
        
        for (int i = 0; i < num_envs_; i++) {
            if (terminated_ptr[i]) {
                has_terminated = true;
                
                // Save final observation
                py::array_t<uint8_t> screen = vec_emu_->screen_buffer(py::cast(i));
                final_obs[i] = screen;
                
                // Save final info
                final_info[i] = infos[py::cast(i)];
                
                // Select and load next level
                auto level = select_level_for_reset(i);
                load_level(i, level[0], level[1]);
                
                // Skip busy states after reset
                skip_occupied_states(i);
            } else {
                final_obs[i] = py::none();
                final_info[i] = py::none();
            }
        }
        
        // Add final_observation and final_info to each env's info dict
        if (has_terminated) {
            for (int i = 0; i < num_envs_; i++) {
                py::dict env_info = infos[py::cast(i)];
                env_info["final_observation"] = final_obs[i];
                env_info["final_info"] = final_info[i];
            }
        }
    }
    
    return py::make_tuple(rewards, terminated, truncated, infos);
}

py::tuple VectorMarioFCEUMMEnv::reset() {
    // Reset all environments to their initial levels
    for (int i = 0; i < num_envs_; i++) {
        auto level = select_level_for_reset(i);
        load_level(i, level[0], level[1]);
        skip_occupied_states(i);
    }
    
    py::dict infos = collect_info();
    return py::make_tuple(infos);
}

py::array_t<uint8_t> VectorMarioFCEUMMEnv::screen_buffer() {
    return vec_emu_->screen_buffer(py::none());
}

py::dict VectorMarioFCEUMMEnv::collect_info() {
    py::dict infos;
    
    for (int i = 0; i < num_envs_; i++) {
        auto &game = *games_[i];
        
        py::dict env_info;
        env_info["score"] = game.score();
        env_info["time"] = game.time();
        env_info["coins"] = game.coins();
        env_info["life"] = game.life();
        env_info["world"] = game.world();
        env_info["stage"] = game.stage();
        env_info["area"] = game.area();
        env_info["x_pos"] = game.x_position();
        env_info["y_pos"] = game.y_position();
        env_info["player_status"] = game.player_status();
        env_info["player_state"] = game.player_state();
        env_info["flag_get"] = game.flag_get();
        
        infos[py::cast(i)] = env_info;
    }
    
    return infos;
}

// ---------------------------------------------------------------------------
// Save/Load State
// ---------------------------------------------------------------------------

py::array_t<uint8_t> VectorMarioFCEUMMEnv::dump_state(int idx) {
    py::bytes state_bytes = vec_emu_->save_state(idx);
    auto state_str = state_bytes.cast<std::string>();
    
    auto result = py::array_t<uint8_t>(state_str.size());
    std::memcpy(result.mutable_data(), state_str.data(), state_str.size());
    return result;
}

void VectorMarioFCEUMMEnv::load_state(int idx, py::array_t<uint8_t> state) {
    auto info = state.request();
    py::bytes state_bytes(
        std::string(
            reinterpret_cast<const char*>(info.ptr),
            info.size
        )
    );
    vec_emu_->load_state(idx, state_bytes);
}
