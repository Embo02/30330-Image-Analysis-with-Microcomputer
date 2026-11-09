#pragma once
#include <opencv2/opencv.hpp>
#include <string>

std::string readPlate(const cv::Mat& plateImage);
void showPlateResult(const cv::Mat& croppedImage);