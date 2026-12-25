#pragma once

#include <string>

struct AppConfig {
    std::string input_path;
    std::string output_path = "output.mp4";
    int camera_index = 0;
};

bool parseArguments(int argc, char** argv, AppConfig& config);
