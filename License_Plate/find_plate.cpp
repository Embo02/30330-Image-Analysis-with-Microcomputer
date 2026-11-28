#include "find_plate.h"
#include <opencv2/imgproc.hpp>
//#include <opencv2/geometry.hpp>
#include <cmath>

using namespace cv;
using namespace std;
//apply a 3x3 kernel to the image and return the filtered image
Mat applyKernal(Mat image, float kernel[3][3]) {
	Mat padded;
	copyMakeBorder(image, padded, 1, 1, 1, 1, BORDER_REPLICATE);

	Mat filtered = Mat::zeros(image.size(), CV_32F);

	for (int i = 0; i < image.rows; i++) {
		for (int j = 0; j < image.cols; j++) {
			float sum = 0.0f;
			for (int k = -1; k <= 1; k++) {
				for (int l = -1; l <= 1; l++) {
					sum += kernel[k + 1][l + 1] * padded.at<uchar>(i + 1 + k, j + 1 + l);
				}
			}
			filtered.at<float>(i, j) = sum;
		}
	}

	return filtered;
}

//uses sobel edge detection algorithm to detect edges in the image
Mat sobeledgedetect(Mat image) {
	Mat filtered_image = image.clone();
	//Mat filtered_image = gaussianfilter3x3(image);
	//Mat filtered_image = gaussianfilter5x5(image);
	//Mat filtered_image = lowpass5x5filter( image);
	float kernelX[3][3] = { { -1, 0, 1 }, { -2, 0, 2 }, { -1, 0, 1 } };
	float kernelY[3][3] = { { -1, -2, -1 }, { 0, 0, 0 }, { 1, 2, 1 } };

	Mat filtered_image_x = applyKernal(filtered_image, kernelX);
	Mat filtered_image_y = applyKernal(filtered_image, kernelY);

	Mat gradient_magnitude;
	//Use the absolute value of the gradient magnitude to get the edges
	
	gradient_magnitude = abs(filtered_image_x) + abs(filtered_image_y);

	//magnitude(filtered_image_x, filtered_image_y, gradient_magnitude);

	convertScaleAbs(gradient_magnitude, filtered_image);
	//Cut the border of the image by 6 pixels on each side
	filtered_image = filtered_image(Rect(3, 3, filtered_image.cols - 6, filtered_image.rows - 6));

	return filtered_image;
}

Mat lowpass5x5filter(Mat image) {
	Mat filtered_image = Mat::zeros(image.size(), CV_8U);
	Mat padded_image;
	copyMakeBorder(image, padded_image, 2, 2, 2, 2, BORDER_REPLICATE);

	float kernel[5][5] = { { 1 / 25.0,1 / 25.0,1 / 25.0,1 / 25.0,1 / 25.0 },{1/25.0,1/25.0,1/25.0,1/25.0,1/25.0},{1/25.0,1/25.0,1/25.0,1/25.0,1/25.0},{1/25.0,1/25.0,1/25.0,1/25.0,1/25.0},{1/25.0,1/25.0,1/25.0,1/25.0,1/25.0} };

	for (int i = 2; i < image.rows - 2; i++) {
		for (int j = 2; j < image.cols - 2; j++) {
			float sum = 0.0;
			for (int k = -2; k < 3; k++) {
				for (int l = -2; l < 3; l++) {
					sum += kernel[k + 2][l + 2] * padded_image.at<uchar>(i + k, j + l);
				}
			}
			filtered_image.at<uchar>(i, j) = cv::saturate_cast<uchar>(sum);
		}
	}

	return filtered_image;
}




Mat gaussianfilter3x3(Mat image) {
	//make a gaussian filter kernel of size 3x3 and sigma = 1.0
	Mat filtered_image;
	// Zero padding the image 1 pixel on each side
	float kernel[3][3] = { { 1 / 16.0, 2 / 16.0, 1 / 16.0 },{ 2 / 16.0, 4 / 16.0, 2 / 16.0 },{ 1 / 16.0, 2 / 16.0, 1 / 16.0 } };	
	int top = 1, bottom = 1, left = 1, right = 1;
	cv::copyMakeBorder(image, filtered_image, top, bottom, left, right, BORDER_REPLICATE);
	// Convolution operation for all pixels in the image except the border pixels
	for (int i = 1; i < filtered_image.rows - 1; i++) {
		for (int j = 1; j < filtered_image.cols - 1; j++) {
			float sum = 0.0;
			for (int k = -1; k <= 1; k++) {
				for (int l = -1; l <= 1; l++) {
					sum += kernel[k + 1][l + 1] * filtered_image.at<uchar>(i + k, j + l);
				}
			}
			filtered_image.at<uchar>(i, j) = static_cast<uchar>(sum);
		}
	}
	return filtered_image;
}

//make a gaussian filter kernel of size 5x5 and sigma = 1.0
Mat gaussianfilter5x5(Mat image) {
	Mat filtered_image = Mat::zeros(image.size(), CV_8U);
	Mat padded_image;
	copyMakeBorder(image, padded_image, 2, 2, 2, 2, BORDER_REPLICATE);

	float kernel[5][5] = {
		{ 1.0f / 273.0f, 4.0f / 273.0f, 7.0f / 273.0f, 4.0f / 273.0f, 1.0f / 273.0f },
		{ 4.0f / 273.0f, 16.0f / 273.0f, 26.0f / 273.0f, 16.0f / 273.0f, 4.0f / 273.0f },
		{ 7.0f / 273.0f, 26.0f / 273.0f, 41.0f / 273.0f, 26.0f / 273.0f, 7.0f / 273.0f },
		{ 4.0f / 273.0f, 16.0f / 273.0f, 26.0f / 273.0f, 16.0f / 273.0f, 4.0f / 273.0f },
		{ 1.0f / 273.0f, 4.0f / 273.0f, 7.0f / 273.0f, 4.0f / 273.0f, 1.0f / 273.0f }
	};

	for (int i = 2; i < image.rows - 2; i++) {
		for (int j = 2; j < image.cols - 2; j++) {
			float sum = 0.0;
			for (int k = -2; k < 3; k++) {
				for (int l = -2; l < 3; l++) {
					sum += kernel[k + 2][l + 2] * padded_image.at<uchar>(i + k , j + l );
				}
			}
			filtered_image.at<uchar>(i, j) = cv::saturate_cast<uchar>(sum);
		}
	}

	return filtered_image;
}


//create a binary image from the input image using the given threshold light pixels will be white and dark pixels will be black
Mat CreateBinaryImage(Mat image, int threshold) {
	int width = image.cols;
	int height = image.rows;
	for (int i = 0; i < height; i++) {
		for (int j = 0; j < width; j++) {
			if (image.at<uchar>(i, j) > threshold) {
				image.at<uchar>(i, j) = 255;
			}
			else {
				image.at<uchar>(i, j) = 0;
			}
		}
	}
	return image;
}

// use opencv function to find all the contours of the binary image and draw with different colors on the binary image and return the image
//filter out small contours
Mat findContoursAndDraw(Mat binaryImage , int minArea , int maxArea) {
	Mat colorImage;
	cvtColor(binaryImage, colorImage, COLOR_GRAY2BGR);
	vector<vector<Point>> contours;
	vector<Vec4i> hierarchy;
	findContours(binaryImage, contours, hierarchy, RETR_TREE, CHAIN_APPROX_SIMPLE);
	for (size_t i = 0; i < contours.size(); i++) {
		if (contourArea(contours[i]) < minArea || contourArea(contours[i]) > maxArea) {
			continue;
		}
		Scalar color(rand() % 256, rand() % 256, rand() % 256);
		drawContours(colorImage, contours, (int)i, color, 2, LINE_8, hierarchy, 0);
	}
	return colorImage;		
}

//use opencv function to find all the contours of the binary image save their corners in a vector and return the vector
//filter out small contours with area less than 100
vector<vector<Point>> findContoursAndSaveCorners(Mat binaryImage) {
	vector<	vector<Point>> contours;
	vector<Vec4i> hierarchy;
	findContours(binaryImage, contours, hierarchy, RETR_TREE, CHAIN_APPROX_SIMPLE);
	return contours;
}

vector<vector<Point>> filterContoursByArea(vector<vector<Point>> contours, double minArea, double maxArea) {
	vector<vector<Point>> filteredContours;
	for (size_t i = 0; i < contours.size(); i++) {
		double area = contourArea(contours[i]);
		if (area >= minArea && area <= maxArea) {
			//remove the contour if it does not have the right area
			filteredContours.push_back(contours[i]);
		}
	}
	return filteredContours;
}


//use opencv function cv2.approxPolyDP to find the most rectangular contour from the given contours and return its corners
vector<Point> mostrectangle(vector<vector<Point>> contours) {
	vector<Point> mostrect;
	double maxArea = 0;
	for (size_t i = 0; i < contours.size(); i++) {
		vector<Point> approx;
		approxPolyDP(contours[i], approx, arcLength(contours[i], true) * 0.02, true);
		if (approx.size() == 4 && isContourConvex(approx)) {
			double area = contourArea(approx);
			if (area > maxArea) {
				maxArea = area;
				mostrect = approx;
			}
		}
	}
	return mostrect;
}

// Fit a minimum-area rectangle to each contour's convex hull and return the
// rectangle for the contour whose hull fills its fitted rectangle best.
vector<Point> convexHullRectangleFit(const vector<vector<Point>>& contours) {
	vector<Point> bestRectangle;
	double bestScore = 0.0;
	double bestArea = 0.0;
	constexpr double minimumRectangleArea = 10;
	constexpr double targetAspectRatio = 4.2;
	constexpr double aspectRatioDecay = 5.0;

	for (const vector<Point>& contour : contours) {
		if (contour.size() < 3) {
			continue;
		}

		vector<Point> hull;
		convexHull(contour, hull);
		if (hull.size() < 3) {
			continue;
		}

		// boundingRect is axis-aligned, so the object is never rotated.
		Rect fittedRectangle = boundingRect(hull);
		double rectangleArea = static_cast<double>(fittedRectangle.area());


		double rectangularity = contourArea(hull) / rectangleArea;
		double aspectRatio = static_cast<double>(fittedRectangle.width) /
			fittedRectangle.height;
		double distanceToTarget = abs(aspectRatio - targetAspectRatio);
		double aspectRatioScore = exp(-aspectRatioDecay * distanceToTarget);
		//double aspectRatioScore = (aspectRatioDecay/distanceToTarget);
		double score = rectangularity * aspectRatioScore;
		//prints score
		cout << "Score: " << score << "\n";

		if (score > bestScore ||
			(score == bestScore && rectangleArea > bestArea)) {
			bestRectangle = {
				Point(fittedRectangle.x, fittedRectangle.y),
				Point(fittedRectangle.x + fittedRectangle.width, fittedRectangle.y),
				Point(fittedRectangle.x + fittedRectangle.width,
					fittedRectangle.y + fittedRectangle.height),
				Point(fittedRectangle.x, fittedRectangle.y + fittedRectangle.height)
			};
			bestScore = score;
			bestArea = rectangleArea;
		}
	}
	//prints the best score to the console
	cout << "Best score: " << bestScore << ", Best area: " << bestArea << "\n";
	return bestRectangle;
}

// Return the three highest-scoring axis-aligned rectangle candidates, ordered best to worst.
vector<vector<Point>> convexHullRectangleFitTop3(const vector<vector<Point>>& contours) {
	struct Candidate {
		vector<Point> rectangle;
		double score;
		double area;
	};

	vector<Candidate> candidates;
	const double minimumRectangleArea = 10.0;
	const double targetAspectRatio = 4.2;
	const double aspectRatioDecay = 5.0;

	for (const vector<Point>& contour : contours) {
		if (contour.size() < 3) {
			continue;
		}

		vector<Point> hull;
		convexHull(contour, hull);
		if (hull.size() < 3) {
			continue;
		}

		Rect fittedRectangle = boundingRect(hull);
		double rectangleArea = static_cast<double>(fittedRectangle.area());
		if (rectangleArea < minimumRectangleArea) {
			continue;
		}

		double rectangularity = contourArea(hull) / rectangleArea;
		double aspectRatio = static_cast<double>(fittedRectangle.width) /
			fittedRectangle.height;
		double distanceToTarget = abs(aspectRatio - targetAspectRatio);
		double aspectRatioScore = exp(-aspectRatioDecay * distanceToTarget);
		double score = rectangularity * aspectRatioScore;
		cout << "Score: " << score << "\n";

		Candidate candidate = {
			{
				Point(fittedRectangle.x, fittedRectangle.y),
				Point(fittedRectangle.x + fittedRectangle.width, fittedRectangle.y),
				Point(fittedRectangle.x + fittedRectangle.width,
					fittedRectangle.y + fittedRectangle.height),
				Point(fittedRectangle.x, fittedRectangle.y + fittedRectangle.height)
			},
			score,rectangleArea
		};
		candidates.push_back(candidate);
	}

	sort(candidates.begin(), candidates.end(), [](const Candidate& a, const Candidate& b) {
		if (a.score != b.score) {
			return a.score > b.score;
		}
		return a.area > b.area;
	});

	vector<vector<Point>> topThree;
	const size_t candidateCount = candidates.size() < 3 ? candidates.size() : 3;
	for (size_t i = 0; i < candidateCount; i++) {
		topThree.push_back(candidates[i].rectangle);
	}
	return topThree;
}





Mat cropImage(Mat image, vector<Point> corners) {
	if (image.empty() || corners.empty()) {
		return Mat();
	}

	Rect cropBounds = boundingRect(corners);
	Rect imageBounds(0, 0, image.cols, image.rows);
	cropBounds &= imageBounds;
	if (cropBounds.empty()) {
		return Mat();
	}

	return image(cropBounds).clone();
}

Mat findplate(Mat image, int threshold, double minArea, double maxArea) {
	Mat grayImage;
	cvtColor(image, grayImage, COLOR_BGR2GRAY);
	
	float starttime = getTickCount();
	
	Mat sobelImage = sobeledgedetect(grayImage);
	

	float stoptime = getTickCount();
	float time = (stoptime - starttime) / getTickFrequency();
	//print time to console
	cout << "time taken for contour detection :" << time << "\n";
	
	Mat binaryImage = CreateBinaryImage(sobelImage, threshold);
	vector<vector<Point>> contours = findContoursAndSaveCorners(binaryImage);
	contours = filterContoursByArea(contours, minArea, maxArea);
	
	//vector<Point> plateCorners = mostrectangle(contours);
	vector<Point> plateCorners = convexHullRectangleFit(contours);
	Mat plateImage = cropImage(grayImage, plateCorners);
	cout << "Image width =: " << plateImage.rows << "\n";
	cout << "Image width =: " << plateImage.cols << "\n";
	//Print the x size and y size of the plate corners
	return plateImage;
}

vector<Mat> findplates(Mat image, int threshold, double minArea, double maxArea) {
	vector<Mat> plates;
	if (image.empty()) {
		return plates;
	}

	Mat grayImage;
	cvtColor(image, grayImage, COLOR_BGR2GRAY);

	Mat sobelImage = sobeledgedetect(grayImage);
	Mat binaryImage = CreateBinaryImage(sobelImage, threshold);
	vector<vector<Point>> contours = findContoursAndSaveCorners(binaryImage);
	contours = filterContoursByArea(contours, minArea, maxArea);

	vector<vector<Point>> plateCorners = convexHullRectangleFitTop3(contours);
	for (const vector<Point>& corners : plateCorners) {
		Mat plateImage = cropImage(grayImage, corners);
		if (!plateImage.empty()) {
			plates.push_back(plateImage);
		}
	}

	return plates;
}




