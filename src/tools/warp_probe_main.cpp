#include "warpinfer.h"
#include "warpinfer/prober_core.hpp"

#include <cstddef>
#include <iostream>
#include <string_view>
#include <vector>

int main(int argc, char** argv) {
    std::vector<std::string_view> args;
    args.reserve(argc > 1 ? static_cast<size_t>(argc - 1) : 0U);
    for (int i = 1; i < argc; ++i) {
        args.emplace_back(argv[i]);
    }
    return warpinfer::run_probe_cli(args, wi_prober_run, std::cout, std::cerr);
}
