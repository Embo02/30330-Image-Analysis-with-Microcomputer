#pragma once
#include <stdio.h>
#include <iostream>
#include<opencv4/opencv2/opencv.hpp>
#include <array>
#include <vector>
using namespace cv;
using namespace std;

Mat sobeledgedetect(Mat image);
Mat applyKernal(Mat image, float kernel[3][3]);
Mat gaussianfilter3x3(Mat image);
Mat gaussianfilter5x5(Mat image);
Mat CreateBinaryImage(Mat image, int threshold);
Mat findContoursAndDraw(Mat binaryImage, int minArea, int maxArea);
vector<vector<Point>> findContoursAndSaveCorners(Mat binaryImage);
vector<Point> mostrectangle(vector<vector<Point>> contours);
vector<Point> convexHullRectangleFit(const vector<vector<Point>>& contours);
vector<vector<Point>> convexHullRectangleFitTop3(const vector<vector<Point>>& contours);
Mat cropImage(Mat image, vector<Point> corners);
Mat lowpass5x5filter(Mat image);
vector<vector<Point>> filterContoursByArea(vector<vector<Point>> contours, double minArea, double maxArea);
Mat findplate(Mat image, int threshold, double minArea, double maxArea);
vector<Mat> findplates(Mat image, int threshold, double minArea, double maxArea);