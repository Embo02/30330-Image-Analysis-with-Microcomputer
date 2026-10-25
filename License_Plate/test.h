#pragma once
#include <stdio.h>
#include <iostream>
#include<opencv2/opencv.hpp>
#include <array>
using namespace cv;
using namespace std;

void imageinfo(Mat image);
void DisplayHistogramBGR(string imagepath, int channel);
void DisplayHistogramWhite(string imagepath);
void DisplayBinaryImage(Mat image, int threshold);
std::pair<int, int> CenterMass(Mat binaryimage);
std::array<float, 4> secondOrderMoments(Mat binaryimage, int cx, int cy);
Mat lowpassfilter(Mat image);
Mat percentfilter(Mat image, float percent);
// Returns first white pixel (value 255) coordinate or Point(-1,-1) if none
Point FindFirstWhitePixel(Mat binaryImage);
// Contour search using 4-neighborhood (4-connected).
void contourSearch4(Mat pic, Point pos, int rimx[], int rimy[], int local_tresh);
void contourSearch(Mat pic, Point pos, int rimx[], int rimy[], int local_tresh);

