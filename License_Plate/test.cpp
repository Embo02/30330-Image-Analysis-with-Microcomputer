#include "test.h"

void imageinfo(Mat image) {

	if (image.empty()) {
		cout << "Error: Image1 not found or unable to read. \n";
	}
	else {
		cout << "Image loaded successfully! \n";
	}
	cout << "Image size: " << image.size() << "\n";
	cout << "Image depth: " << depthToString(image.depth()) << "\n";
	Vec3b color = image.at<Vec3b>(400, 100);
	cout << "Color at (400, 100): B=" << (int)color[0] << ", G=" << (int)color[1] << ", R=" << (int)color[2] << "\n";
	image.at<uchar>(5, 5) = 255 - image.at<uchar>(5, 5);
	cv::imshow("Modified Image", image);

}

// Simple helper: return the first white pixel (255) found in row-major order.
// Returns Point(x,y) or Point(-1,-1) if no white pixel exists.
Point FindFirstWhitePixel(Mat binaryImage) {
	if (binaryImage.empty())
		return Point(-1, -1);
	// If input is not single-channel, convert to grayscale copy for checking.
	Mat img;
	if (binaryImage.channels() == 1)
		img = binaryImage;
	else
		cvtColor(binaryImage, img, COLOR_BGR2GRAY);

	for (int y = 1; y < img.rows; ++y) {
		for (int x = 1; x < img.cols; ++x) {
			if (img.at<uchar>(y, x) == 255) {
				return Point(x, y);
			}
		}
	}
	return Point(-1, -1);
}

void DisplayHistogramBGR(string imagepath, int channel) {
	Mat img = imread(imagepath, IMREAD_COLOR);
	unsigned char value = 0; // index value for the histogram
	int histogram[256]; // histogram array - remember to set to zero initially
	int width = img.cols; // INIT USING IMAGE VALUES
	int height = img.rows; // INIT USING IMAGE VALUES
	int k = 256;
	while (k-- > 0)
		histogram[k] = 0; // reset histogram entry
	for (int i = 0; i < height; i++) {
		for (int j = 0; j < width; j++) {
			value = img.at<Vec3b>(i, j)[channel];
			histogram[value] += 1;
		}
	}
	for (int i = 0;i < 256;i++)
	{
		cout << histogram[i] << ' ';
	}

}


void DisplayHistogramWhite(string imagepath) {
	Mat img = imread(imagepath, IMREAD_GRAYSCALE);
	unsigned char value = 0; // index value for the histogram
	int histogram[256]; // histogram array - remember to set to zero initially
	int width = img.cols; // INIT USING IMAGE VALUES
	int height = img.rows; // INIT USING IMAGE VALUES
	int k = 256;
	while (k-- > 0)
		histogram[k] = 0; // reset histogram entry
	for (int i = 0; i < height; i++) {
		for (int j = 0; j < width; j++) {
			value = img.at<uchar>(i, j);
			histogram[value] += 1;
		}
	}
	for (int i = 0;i < 256;i++)
	{
		cout << i << ": " << histogram[i] << "\n";
	}

}




void DisplayBinaryImage(Mat image, int threshold) {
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
	cv::imshow("Binary Image", image);
}



// Return centroid as (x, y) where x is column index and y is row index
std::pair<int, int> CenterMass(Mat binaryimage) {
	int sumCol = 0;
	int sumRow = 0;
	int width = binaryimage.cols;
	int height = binaryimage.rows;
	int count = 0;
	for (int i = 0; i < height; i++) {
		for (int j = 0; j < width; j++) {
			if (binaryimage.at<uchar>(i, j) == 0) {
				sumCol += j;
				sumRow += i;
				++count;
			}
		}
	}
	int cx = sumCol / count; // column (x)
	int cy = sumRow / count; // row (y)
	line(binaryimage, Point(cx - 5, cy), Point(cx + 5, cy), Scalar(255), 2);
	line(binaryimage, Point(cx, cy - 5), Point(cx, cy + 5), Scalar(255), 2);
	cv::imshow("Center Mass", binaryimage);
	return { cx, cy };
}
// calculate the second order moments of the binary image
std::array<float, 4> secondOrderMoments(Mat binaryimage, int cx, int cy) {
	int width = binaryimage.cols;
	int height = binaryimage.rows;
	int m20 = 0;
	int m02 = 0;
	int m11 = 0;
	int m10 = 0;
	int m01 = 0;
	for (int i = 0; i < height; i++) {
		for (int j = 0; j < width; j++) {
			if (binaryimage.at<uchar>(i, j) == 0) {
				m10 += j;
				m01 += i;
				m20 += j * j;
				m02 += i * i;
				m11 += i * j;
			}
		}
	}
	float mu11 = m11 - cy * m10;
	float mu20 = m20 - cx * m10;
	float mu02 = m02 - cy * m01;
	float theta = 0.5 * atan2(2 * mu11, mu20 - mu02);
	//Draw line through the centroid with angle theta
	line(binaryimage, Point(cx - 100 * cos(theta), cy - 100 * sin(theta)), Point(cx + 100 * cos(theta), cy + 100 * sin(theta)), Scalar(255), 2);
	return { mu20, mu02, mu11, theta };
}

Mat lowpassfilter(Mat image) {
	Mat filtered_image;
	// Zero padding the image 1 pixel on each side
	float kernel[3][3] = { { 1 / 9.0, 1 / 9.0, 1 / 9.0 },{ 1 / 9.0, 1 / 9.0, 1 / 9.0 },{ 1 / 9.0, 1 / 9.0, 1 / 9.0 } };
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

Mat percentfilter(Mat image, float percent) {
	Mat filtered_image;
	// Zero padding the image 1 pixel on each side
	float kernel[3][3] = { { 1, 1, 1 },{ 1, 1, 1 },{ 1, 1, 1 } };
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
			filtered_image.at<uchar>(i, j) = static_cast<uchar>(sum * percent);
		}
	}
	return filtered_image;
}



void contourSearch(Mat pic, Point pos, int rimx[], int rimy[], int local_tresh) {
	// Expect a binary/gray image in 'pic'. We'll perform boundary following
	// and draw the found contour in green on a color copy and show it.
	if (pic.empty())
		return;

	Mat gray;
	if (pic.channels() == 1)
		gray = pic;
	else
		cvtColor(pic, gray, COLOR_BGR2GRAY);

	Mat colorPic;
	if (pic.channels() == 3)
		colorPic = pic.clone();
	else
		cvtColor(gray, colorPic, COLOR_GRAY2BGR);

#define MAX_RAND 100000
	int count = 0;
	Point newpos = pos;
	int draw_type = 0;

	auto isForeground = [&](int x, int y) -> bool {
		if (x < 0 || y < 0 || x >= gray.cols || y >= gray.rows) return false;
		return gray.at<uchar>(y, x) > local_tresh;
		};

	std::vector<int> rx, ry;
	rx.reserve(MAX_RAND);

	while (newpos.x >= 0 && newpos.y >= 0 && newpos.x < gray.cols && newpos.y < gray.rows) {
		// save current position in list
		rx.push_back(newpos.x);
		ry.push_back(newpos.y);
		count = (int)rx.size();

		// mark pixel green in colorPic
		if (newpos.x >= 0 && newpos.y >= 0 && newpos.x < colorPic.cols && newpos.y < colorPic.rows)
			colorPic.at<Vec3b>(newpos.y, newpos.x) = Vec3b(0, 255, 0);

		// start search from (draw_type + 6) mod 8 as in original algorithm
		draw_type = (draw_type + 6) % 8;

		bool moved = false;
		for (int k = 0; k < 8; ++k) {
			int d = (draw_type + k) % 8;
			switch (d) {
			case 0: if (isForeground(newpos.x + 1, newpos.y)) { newpos.x += 1; draw_type = 0; moved = true; } break;
			case 1: if (isForeground(newpos.x + 1, newpos.y + 1)) { newpos.x += 1; newpos.y += 1; draw_type = 1; moved = true; } break;
			case 2: if (isForeground(newpos.x, newpos.y + 1)) { newpos.y += 1; draw_type = 2; moved = true; } break;
			case 3: if (isForeground(newpos.x - 1, newpos.y + 1)) { newpos.x -= 1; newpos.y += 1; draw_type = 3; moved = true; } break;
			case 4: if (isForeground(newpos.x - 1, newpos.y)) { newpos.x -= 1; draw_type = 4; moved = true; } break;
			case 5: if (isForeground(newpos.x - 1, newpos.y - 1)) { newpos.x -= 1; newpos.y -= 1; draw_type = 5; moved = true; } break;
			case 6: if (isForeground(newpos.x, newpos.y - 1)) { newpos.y -= 1; draw_type = 6; moved = true; } break;
			case 7: if (isForeground(newpos.x + 1, newpos.y - 1)) { newpos.x += 1; newpos.y -= 1; draw_type = 7; moved = true; } break;
			}
			if (moved) break;
		}

		if (!moved) break; // no neighbor found -> stop

		// If we are back at the beginning, we declare success
		if (newpos.x == pos.x && newpos.y == pos.y)
			break;
		// Abort if the contour is too complex.
		if (count >= MAX_RAND)
			break;
	}

	// copy vector results to provided arrays (if they are large enough)
	for (int i = 0; i < (int)rx.size() && i < MAX_RAND; ++i) {
		rimx[i] = rx[i];
		rimy[i] = ry[i];
	}

	// draw full path in red
	if (rx.size() > 1) {
		for (size_t i = 1; i < rx.size(); ++i) {
			Point p1(rx[i - 1], ry[i - 1]);
			Point p2(rx[i], ry[i]);
			if (p1.x >= 0 && p1.y >= 0 && p1.x < colorPic.cols && p1.y < colorPic.rows &&
				p2.x >= 0 && p2.y >= 0 && p2.x < colorPic.cols && p2.y < colorPic.rows) {
				line(colorPic, p1, p2, Scalar(0, 0, 255), 1);
			}
		}
	}
	cv::namedWindow("Contour Path", cv::WINDOW_AUTOSIZE);
	cv::imshow("Contour Path", colorPic);
	cout << "Contour length: " << rx.size() << "\n";
}


void contourSearch4(Mat pic, Point pos, int rimx[], int rimy[], int local_tresh) {
	// Expect a binary/gray image in 'pic'. We'll perform boundary following
	// and draw the found contour in green on a color copy and show it.
	if (pic.empty())
		return;

	Mat gray;
	if (pic.channels() == 1)
		gray = pic;
	else
		cvtColor(pic, gray, COLOR_BGR2GRAY);

	Mat colorPic;
	if (pic.channels() == 3)
		colorPic = pic.clone();
	else
		cvtColor(gray, colorPic, COLOR_GRAY2BGR);

#define MAX_RAND 10000
	int count = 0;
	Point newpos = pos;
	int draw_type = 0;

	auto isForeground = [&](int x, int y) -> bool {
		if (x < 0 || y < 0 || x >= gray.cols || y >= gray.rows) return false;
		return gray.at<uchar>(y, x) > local_tresh;
		};

	std::vector<int> rx, ry;
	rx.reserve(MAX_RAND);

	while (newpos.x >= 0 && newpos.y >= 0 && newpos.x < gray.cols && newpos.y < gray.rows) {
		// save current position in list
		rx.push_back(newpos.x);
		ry.push_back(newpos.y);
		count = (int)rx.size();

		// mark pixel green in colorPic
		if (newpos.x >= 0 && newpos.y >= 0 && newpos.x < colorPic.cols && newpos.y < colorPic.rows)
			colorPic.at<Vec3b>(newpos.y, newpos.x) = Vec3b(0, 255, 0);

		// start search from (draw_type + 6) mod 8 as in original algorithm
		draw_type = (draw_type + 3) % 4;

		bool moved = false;
		for (int k = 0; k < 4; k++) {
			int d = (draw_type + k) % 4;
			switch (d) {
			case 0: if (isForeground(newpos.x + 1, newpos.y)) { newpos.x += 1; draw_type = 0; moved = true; } break;
			case 1: if (isForeground(newpos.x, newpos.y + 1)) { newpos.y += 1; draw_type = 1; moved = true; } break;
			case 2: if (isForeground(newpos.x - 1, newpos.y)) { newpos.x -= 1; draw_type = 2; moved = true; } break;
			case 3: if (isForeground(newpos.x, newpos.y - 1)) { newpos.y -= 1; draw_type = 3; moved = true; } break;
			}
			if (moved) break;
		}

		if (!moved) break; // no neighbor found -> stop

		// If we are back at the beginning, we declare success
		if (newpos.x == pos.x && newpos.y == pos.y)
			break;
		// Abort if the contour is too complex.
		if (count >= MAX_RAND)
			break;
	}

	// copy vector results to provided arrays (if they are large enough)
	for (int i = 0; i < (int)rx.size() && i < MAX_RAND; ++i) {
		rimx[i] = rx[i];
		rimy[i] = ry[i];
	}

	// draw full path in green
	if (rx.size() > 1) {
		for (size_t i = 1; i < rx.size(); ++i) {
			Point p1(rx[i - 1], ry[i - 1]);
			Point p2(rx[i], ry[i]);
			if (p1.x >= 0 && p1.y >= 0 && p1.x < colorPic.cols && p1.y < colorPic.rows &&
				p2.x >= 0 && p2.y >= 0 && p2.x < colorPic.cols && p2.y < colorPic.rows) {
				line(colorPic, p1, p2, Scalar(0, 255, 0), 1);
			}
		}
	}
	cv::namedWindow("Contour Path 4", cv::WINDOW_AUTOSIZE);
	cv::imshow("Contour Path 4", colorPic);
	cout << "Contour4 length: " << rx.size() << "\n";
}
