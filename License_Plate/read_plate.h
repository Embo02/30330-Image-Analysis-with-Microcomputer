#pragma once
#include <opencv2/opencv.hpp>
#include <string>
#include <opencv2/imgproc.hpp>
//#include <opencv2/geometry.hpp> // OpenCV 5.0
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <utility>
#include <vector>

std::string readPlate(const cv::Mat& plateImage);
void showPlateResult(const cv::Mat& croppedImage, int index, const cv::Mat originalImage);