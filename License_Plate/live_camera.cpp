
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#pragma comment(lib, "gdi32.lib")
#pragma comment(lib, "user32.lib")

#include "live_camera.h"
#include "find_plate.h"
#include "read_plate.h"
#include <opencv2/opencv.hpp>
#include <chrono>
#include <cctype>
#include <iostream>
#include <string>

using namespace std;

// Check the Danish license plate format: 2 letters and 5 numbers
static bool validPlate(const string& text) {
    if (text.size() != 7) return false;
    for (size_t i = 0; i < text.size(); i++) {
        unsigned char c = static_cast<unsigned char>(text[i]);
        if (i < 2 && !isupper(c)) return false;
        if (i >= 2 && !isdigit(c)) return false;
    }
    return true;
}

// Detect and recognize a plate from one frame
static void scanPlate(const cv::Mat& frame, bool plateOnly, string& detected) {
    cv::Mat plate = plateOnly ? frame : findplate(frame, 200, 300, 10000);
    string result;

    if (!plate.empty()) {
        result = readPlate(plate);
        cv::imshow("Cropped Plate", plate);
    }

    if (validPlate(result)) {
        if (result != detected) {
            detected = result;
            cout << "Detected plate: " << detected << endl;
        }
    }
    else {
        detected.clear();
    }
}

// Display recognition result on the preview
static void drawResult(cv::Mat& frame, const string& detected) {
    string text = detected.empty() ? "Scanning..." : "Detected: " + detected;
    cv::putText(frame, text, cv::Point(15, 35),
        cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(0, 255, 0), 2);
}

// Original webcam functionality
int runLiveCamera(int cameraIndex) {
    cv::VideoCapture camera(cameraIndex, cv::CAP_DSHOW);
    if (!camera.isOpened()) camera.open(cameraIndex);

    if (!camera.isOpened()) {
        cerr << "Could not open camera." << endl;
        return -1;
    }

    camera.set(cv::CAP_PROP_FRAME_WIDTH, 1280);
    camera.set(cv::CAP_PROP_FRAME_HEIGHT, 720);

    cv::Mat frame;
    string detected;
    bool plateOnly = false;
    auto lastScan = chrono::steady_clock::now() - chrono::seconds(1);

    cout << "Webcam started. ESC/Q = quit, P = plate-only mode." << endl;

    while (camera.read(frame) && !frame.empty()) {
        auto now = chrono::steady_clock::now();

        if (now - lastScan >= chrono::milliseconds(200)) {
            //scanPlate(frame, plateOnly, detected);
            lastScan = chrono::steady_clock::now();
        }

        cv::Mat preview = frame.clone();
        drawResult(preview, detected);
        cv::imshow("Live Camera", preview);

        int key = cv::waitKey(1);
        if (key == 27 || key == 'q' || key == 'Q') break;
        if (key == 'p' || key == 'P') {
            plateOnly = !plateOnly;
            detected.clear();
            cout << "Plate-only mode: " << (plateOnly ? "ON" : "OFF") << endl;
        }
    }

    camera.release();
    cv::destroyAllWindows();
    return 0;
}

// Capture the primary computer screen using Windows GDI
class ScreenCapture {
    HDC screenDC = nullptr;
    HDC memoryDC = nullptr;
    HBITMAP bitmap = nullptr;
    HGDIOBJ oldBitmap = nullptr;
    void* pixels = nullptr;

public:
    int width = 0, height = 0;

    ScreenCapture() {
        width = GetSystemMetrics(SM_CXSCREEN);
        height = GetSystemMetrics(SM_CYSCREEN);
        screenDC = GetDC(nullptr);
        if (!screenDC) return;

        memoryDC = CreateCompatibleDC(screenDC);
        if (!memoryDC) return;

        BITMAPINFO info{};
        info.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
        info.bmiHeader.biWidth = width;
        info.bmiHeader.biHeight = -height;
        info.bmiHeader.biPlanes = 1;
        info.bmiHeader.biBitCount = 32;
        info.bmiHeader.biCompression = BI_RGB;

        bitmap = CreateDIBSection(screenDC, &info, DIB_RGB_COLORS, &pixels, nullptr, 0);
        if (bitmap) oldBitmap = SelectObject(memoryDC, bitmap);
    }

    ~ScreenCapture() {
        if (oldBitmap && oldBitmap != HGDI_ERROR) SelectObject(memoryDC, oldBitmap);
        if (bitmap) DeleteObject(bitmap);
        if (memoryDC) DeleteDC(memoryDC);
        if (screenDC) ReleaseDC(nullptr, screenDC);
    }

    bool ready() const {
        return screenDC && memoryDC && bitmap && pixels &&
            oldBitmap && oldBitmap != HGDI_ERROR;
    }

    cv::Mat capture() {
        if (!ready()) return cv::Mat();
        if (!BitBlt(memoryDC, 0, 0, width, height, screenDC, 0, 0, SRCCOPY | CAPTUREBLT))
            return cv::Mat();

        cv::Mat bgra(height, width, CV_8UC4, pixels);
        cv::Mat frame;
        cv::cvtColor(bgra, frame, cv::COLOR_BGRA2BGR);
        return frame;
    }
};

// Real-time screen capture and license plate recognition
int runScreenCapture() {
    ScreenCapture screen;

    if (!screen.ready()) {
        cerr << "Could not initialize screen capture." << endl;
        return -1;
    }

    cv::Mat firstFrame = screen.capture();
    if (firstFrame.empty()) {
        cerr << "Could not capture screen." << endl;
        return -1;
    }

    cout << "Select the screen area containing the car or plate." << endl;
    cv::Rect selection = cv::selectROI("Select Screen Area", firstFrame, false, false);
    cv::destroyWindow("Select Screen Area");

    if (selection.empty()) {
        cout << "No area selected." << endl;
        return 0;
    }

    string detected;
    bool plateOnly = false;
    auto lastScan = chrono::steady_clock::now() - chrono::seconds(1);

    cout << "Screen capture started." << endl;
    cout << "ESC/Q = quit, P = toggle plate-only mode." << endl;
    int frameCount = 0;
    while (true) {
        cv::Mat fullScreen = screen.capture();
        if (fullScreen.empty()) break;

        cv::Mat frame = fullScreen(selection).clone();
        auto now = chrono::steady_clock::now();

        // Scan as often as possible, with at least 200 ms between scans
        if (now - lastScan >= chrono::milliseconds(200)) {
            scanPlate(frame, plateOnly, detected);
            lastScan = chrono::steady_clock::now();
        }
        drawResult(frame, detected);
        cv::putText(frame, "Frame: " + to_string(++frameCount), cv::Point(15, 75),
            cv::FONT_HERSHEY_SIMPLEX, 0.8, cv::Scalar(0, 255, 0), 2);
        cv::imshow("Screen Capture", frame);

        int key = cv::waitKey(1);
        if (key == 27 || key == 'q' || key == 'Q') break;

        if (key == 'p' || key == 'P') {
            plateOnly = !plateOnly;
            detected.clear();
            cout << "Plate-only mode: " << (plateOnly ? "ON" : "OFF") << endl;
        }
    }

    cv::destroyAllWindows();
    return 0;
}


int runVideoFile(const char* videoPath) {
    cv::VideoCapture video(videoPath);

    if (!video.isOpened()) {
        cerr << "Could not open video: " << videoPath << endl;
        return -1;
    }

    double fps = video.get(cv::CAP_PROP_FPS);
    if (fps <= 0 || fps > 120) fps = 30;

    int scanEvery = static_cast<int>(fps / 5);
    if (scanEvery < 1) scanEvery = 1;

    int delay = static_cast<int>(1000.0 / fps);
    if (delay < 1) delay = 1;

    cv::Mat frame;
    string detected;
    int frameCount = 0;

    cout << "Video scanning started. Press ESC or Q to stop." << endl;

    while (video.read(frame) && !frame.empty()) {
        if (frameCount++ % scanEvery == 0) {
            cv::Mat plate = findplate(frame, 200, 300, 10000);
            string result = plate.empty() ? "" : readPlate(plate);

            if (!plate.empty()) cv::imshow("Cropped Plate", plate);

            if (validPlate(result)) {
                if (result != detected) {
                    detected = result;
                    cout << "Detected plate: " << detected << endl;
                }
            }
            else {
                detected.clear();
            }
        }

        cv::Mat preview = frame.clone();
        string label = detected.empty() ? "Scanning..." : "Detected: " + detected;

        cv::putText(preview, label, cv::Point(20, 40),
            cv::FONT_HERSHEY_SIMPLEX, 0.9,
            cv::Scalar(0, 255, 0), 2);

        cv::imshow("Video Plate Scanner", preview);

        int key = cv::waitKey(delay);
        if (key == 27 || key == 'q' || key == 'Q') break;
    }

    video.release();
    cv::destroyAllWindows();
    return 0;
}
