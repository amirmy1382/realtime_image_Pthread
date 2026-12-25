#include "app.hpp"

#include <cstring>
#include <iostream>

namespace {
void printUsage(const char* program) {
    std::cout
        << "Usage: " << program
        << " [--input path] [--camera index] [--output path]\n";
}
}

bool parseArguments(int argc, char** argv, AppConfig& config) {
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--input") && i + 1 < argc)
            config.input_path = argv[++i];
        else if (!std::strcmp(argv[i], "--camera") && i + 1 < argc)
            config.camera_index = std::stoi(argv[++i]);
        else if (!std::strcmp(argv[i], "--output") && i + 1 < argc)
            config.output_path = argv[++i];
        else if (!std::strcmp(argv[i], "--help")) {
            printUsage(argv[0]);
            return false;
        }
    }
    return true;
}
