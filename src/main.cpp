/*
 * Group Members: <First Name Last Name - Student Number>
 * Parallel Programming Assignment 3
 * Serial OpenCV Pipeline
 */

#include <opencv2/opencv.hpp>
#include <opencv2/imgproc.hpp>

#include <chrono>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

struct CapturedFrame {
    int id;
    long long captureTimeMs;
    cv::Mat image;
};

struct FilteredFrame {
    int id;
    cv::Mat image;
};

struct MotionResult {
    int id;
    std::vector<cv::Rect> boxes;
};

struct PipelineState {
    cv::Mat previousGray;
    cv::Mat lastComposed;
    bool paused;
    bool closing;
};

static long long currentTimeMs()
{
    std::chrono::steady_clock::time_point now = std::chrono::steady_clock::now();
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               now.time_since_epoch())
        .count();
}

static bool captureFrame(cv::VideoCapture& camera,
                         int frameId,
                         CapturedFrame& frame)
{
    cv::Mat image;
    if (!camera.read(image) || image.empty()) {
        return false;
    }

    frame.id = frameId;
    frame.captureTimeMs = currentTimeMs();
    frame.image = image;
    return true;
}

static bool filterFrame(const CapturedFrame& frame, FilteredFrame& result)
{
    if (frame.image.empty() || frame.image.depth() != CV_8U) {
        return false;
    }

    // Emboss luminance only, to avoid colored fringes
    cv::Mat gray;
    switch (frame.image.channels()) {
        case 1: gray = frame.image; break;
        case 3: cv::cvtColor(frame.image, gray, cv::COLOR_BGR2GRAY); break;
        case 4: cv::cvtColor(frame.image, gray, cv::COLOR_BGRA2GRAY); break;
        default: return false;
    }

    // Zero-sum directional kernel: flat regions map to exactly 128
    static const cv::Matx33f kernel(
        -1.0f, -0.5f, 0.0f,
        -0.5f,  0.0f, 0.5f,
         0.0f,  0.5f, 1.0f);

    cv::Mat embossed;
    cv::filter2D(gray, embossed, CV_8U, kernel, cv::Point(-1, -1), 128.0);

    // Keep the output's channel count the same as the input's
    if (frame.image.channels() == 3) {
        cv::cvtColor(embossed, embossed, cv::COLOR_GRAY2BGR);
    } else if (frame.image.channels() == 4) {
        cv::Mat bgra;
        cv::cvtColor(embossed, bgra, cv::COLOR_GRAY2BGRA);
        const int fromTo[] = {3, 3};  // preserve original alpha
        cv::mixChannels(&frame.image, 1, &bgra, 1, fromTo, 1);
        embossed = bgra;
    }

    result.id = frame.id;
    result.image = embossed;
    return true;
}

static bool detectMotion(const CapturedFrame& frame,
                         PipelineState& state,
                         MotionResult& result)
{
    if (frame.image.empty()) {
        return false;
    }

    cv::Mat gray;
    cv::cvtColor(frame.image, gray, cv::COLOR_BGR2GRAY);
    cv::GaussianBlur(gray, gray, cv::Size(5, 5), 0);

    result.id = frame.id;
    result.boxes.clear();

    // Also reset if the resolution changes
    if (state.previousGray.size() != gray.size()) {
        state.previousGray = gray;
        return true;
    }

    cv::Mat mask;
    cv::absdiff(state.previousGray, gray, mask);
    state.previousGray = gray;

    cv::threshold(mask, mask, 20, 255, cv::THRESH_BINARY);

    // Remove noise specks first, so they don't get merged into boxes
    cv::morphologyEx(mask, mask, cv::MORPH_OPEN,
        cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(3, 3)));
    // Then connect nearby fragments
    cv::morphologyEx(mask, mask, cv::MORPH_CLOSE,
        cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(21, 21)));
    cv::dilate(mask, mask, cv::Mat(), cv::Point(-1, -1), 3);

    std::vector<std::vector<cv::Point> > contours;
    cv::findContours(mask, contours, cv::RETR_EXTERNAL,
                     cv::CHAIN_APPROX_SIMPLE);

    std::vector<cv::Rect> boxes;
    for (std::size_t i = 0; i < contours.size(); ++i) {
        boxes.push_back(cv::boundingRect(contours[i]));
    }

    // Merge until no two boxes are within 'gap' pixels of each other
    const int gap = 10;
    bool merged = true;
    while (merged) {
        merged = false;
        for (std::size_t i = 0; i < boxes.size(); ++i) {
            for (std::size_t j = i + 1; j < boxes.size(); ) {
                const cv::Rect grown(boxes[i].x - gap, boxes[i].y - gap,
                                     boxes[i].width + 2 * gap,
                                     boxes[i].height + 2 * gap);
                if ((grown & boxes[j]).area() > 0) {
                    boxes[i] |= boxes[j];
                    boxes.erase(boxes.begin() + j);
                    merged = true;
                } else {
                    ++j;
                }
            }
        }
    }

    // Filter by size only after merging
    for (std::size_t i = 0; i < boxes.size(); ++i) {
        if (boxes[i].area() >= 1500) {
            result.boxes.push_back(boxes[i]);
        }
    }

    return true;
}

static bool composeFrame(const FilteredFrame& filtered,
                         const MotionResult& motion,
                         cv::Mat& composed)
{
    composed = filtered.image.clone();

    if (filtered.id != motion.id) {
        return false;
    }

    for (std::size_t i = 0; i < motion.boxes.size(); ++i) {
        cv::rectangle(composed, motion.boxes[i], cv::Scalar(0, 0, 255), 2);
    }
    return true;
}

static bool openVideoWriter(cv::VideoWriter& writer,
                            const cv::Size& frameSize,
                            double fps,
                            const std::string& outputPath)
{
    int codec = cv::VideoWriter::fourcc('m', 'p', '4', 'v');
    return writer.open(outputPath, codec, fps, frameSize, true);
}

static bool recordFrame(cv::VideoWriter& writer,
                        const FilteredFrame& filtered)
{
    if (!writer.isOpened() || filtered.image.empty()) {
        return false;
    }

    writer.write(filtered.image);
    return true;
}

static bool displayFrame(const cv::Mat& composed,
                         PipelineState& state)
{
    cv::imshow("Real-time Emboss + Motion", composed);

    int key = cv::waitKey(state.paused ? 30 : 1);
    if (key == 'q' || key == 27) {
        state.closing = true;
    } else if (key == 'p') {
        state.paused = !state.paused;
        std::cout << (state.paused ? "Paused" : "Resumed") << std::endl;
    }
    return true;
}

static void printUsage(const char* programName)
{
    std::cout
        << "Usage: " << programName
        << " [camera_index_or_video_path] [output_path] [fps]" << std::endl
        << "Example: " << programName << " 0 filtered_output.mp4 30" << std::endl;
}

int main(int argc, char** argv)
{
    std::string source = "0";
    std::string outputPath = "filtered_output.mp4";
    double fps = 30.0;

    if (argc > 1) {
        source = argv[1];
    }
    if (argc > 2) {
        outputPath = argv[2];
    }
    if (argc > 3) {
        fps = std::stod(argv[3]);
        if (fps <= 0.0) {
            printUsage(argv[0]);
            return 1;
        }
    }

    cv::VideoCapture camera;
    bool isCamera = true;

    try {
        int cameraIndex = std::stoi(source);
        camera.open(cameraIndex);
    } catch (const std::invalid_argument&) {
        isCamera = false;
        camera.open(source);
    } catch (const std::out_of_range&) {
        isCamera = false;
        camera.open(source);
    }

    if (!camera.isOpened()) {
        std::cerr << "Could not open source: " << source << std::endl;
        printUsage(argv[0]);
        return 1;
    }

    if (!isCamera) {
        double sourceFps = camera.get(cv::CAP_PROP_FPS);
        if (sourceFps > 0.0) {
            fps = sourceFps;
        }
    }

    cv::Mat firstFrame;
    if (!camera.read(firstFrame) || firstFrame.empty()) {
        std::cerr << "Could not read the first frame." << std::endl;
        return 1;
    }

    camera.set(cv::CAP_PROP_POS_FRAMES, 0);

    cv::VideoWriter writer;
    cv::Size frameSize(firstFrame.cols, firstFrame.rows);
    if (!openVideoWriter(writer, frameSize, fps, outputPath)) {
        std::cerr << "Could not open output video: " << outputPath << std::endl;
        return 1;
    }

    PipelineState state;
    state.previousGray = cv::Mat();
    state.lastComposed = cv::Mat();
    state.paused = false;
    state.closing = false;

    int frameId = 0;

    while (!state.closing) {
        if (!state.paused) {
            CapturedFrame captured;
            if (!captureFrame(camera, frameId, captured)) {
                break;
            }

            FilteredFrame filtered;
            if (!filterFrame(captured, filtered)) {
                break;
            }

            MotionResult motion;
            detectMotion(captured, state, motion);

            cv::Mat composed;
            composeFrame(filtered, motion, composed);

            recordFrame(writer, filtered);
            state.lastComposed = composed.clone();
            displayFrame(composed, state);

            ++frameId;
        } else {
            if (!state.lastComposed.empty()) {
                displayFrame(state.lastComposed, state);
            }
        }
    }

    camera.release();
    writer.release();
    cv::destroyAllWindows();

    std::cout << "Processed " << frameId << " frames." << std::endl;
    std::cout << "Filtered video saved to: " << outputPath << std::endl;
    return 0;
}
