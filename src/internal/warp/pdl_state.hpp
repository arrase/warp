#pragma once

namespace warp {

struct PdlThreadState {
    bool active = false;
    bool first_plain = true;
};

[[nodiscard]] inline PdlThreadState& pdl_thread_state() noexcept {
    thread_local PdlThreadState state{};
    return state;
}

inline void pdl_mark_plain_boundary() noexcept {
    pdl_thread_state().first_plain = true;
}

[[nodiscard]] inline bool pdl_consume_launch_flag() noexcept {
    PdlThreadState& state = pdl_thread_state();
    if (!state.active) {
        return false;
    }
    if (state.first_plain) {
        state.first_plain = false;
        return false;
    }
    return true;
}

class PdlScope {
  public:
    PdlScope() noexcept : previous_(pdl_thread_state()) {
        pdl_thread_state() = {.active = true, .first_plain = true};
    }

    ~PdlScope() noexcept {
        const bool ended_plain = pdl_thread_state().first_plain;
        pdl_thread_state() = previous_;
        if (previous_.active && ended_plain) {
            pdl_thread_state().first_plain = true;
        }
    }

    PdlScope(const PdlScope&) = delete;
    PdlScope& operator=(const PdlScope&) = delete;
    PdlScope(PdlScope&&) = delete;
    PdlScope& operator=(PdlScope&&) = delete;

  private:
    PdlThreadState previous_;
};

} // namespace warp
