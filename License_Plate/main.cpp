#include "test.h"
#include "find_plate.h"
string imagepath = "C:/Users/embo7/source/repos/License_Plate/Pictures/ariane5_1b.jpg";	
string imagepath2 = "C:/Users/embo7/source/repos/License_Plate/Pictures/PEN.pgm";
string imagepath3 = "C:/Users/embo7/source/repos/License_Plate/Pictures/EAM_Nuvolari_S1_640x480.jpg";
String imagepath4 = "C:/Users/embo7/source/repos/License_Plate/Pictures/Haber-Bosch.jpg";
String imagepath5 = "C:/Users/embo7/source/repos/License_Plate/Pictures/PIC1_L.png";
String imagepath6 = "C:/Users/embo7/source/repos/License_Plate/Pictures/bil.png";
String imagepath7 = "C:/Users/embo7/source/repos/License_Plate/Pictures/bil2.png";
String imagepath8 = "C:/Users/embo7/source/repos/License_Plate/Pictures/bil3.jpg";
String imagepath9 = "C:/Users/embo7/source/repos/License_Plate/Pictures/bil4.jpg";
Mat img2 = imread(imagepath2, IMREAD_GRAYSCALE);
Mat img3 = imread(imagepath3, IMREAD_GRAYSCALE);
Mat img4 = imread(imagepath4, IMREAD_GRAYSCALE);
Mat img5 = imread(imagepath5, IMREAD_GRAYSCALE);
Mat img6 = imread(imagepath6, IMREAD_GRAYSCALE);
Mat img7 = imread(imagepath7, IMREAD_GRAYSCALE);
Mat img8 = imread(imagepath8, IMREAD_GRAYSCALE);
Mat img9 = imread(imagepath9, IMREAD_GRAYSCALE);
Mat img91 = imread(imagepath9, IMREAD_COLOR);
Mat binarypen = CreateBinaryImage(img2, 124);
/*
int main()
{
	// imageinfo(imagepath);
	DisplayHistogramWhite(imagepath3);
	// DisplayBinaryImage(imagepath2,124);
	 Mat imagebinary =  CreateBinaryImage(imagepath3, 153);
	 std::pair<int, int> centroid = CenterMass(imagebinary);
	 cout << "Centroid: (" << centroid.first << ", " << centroid.second << ")\n";
	 std::array<float,4> moments = secondOrderMoments(imagebinary, centroid.first, centroid.second);
	 cout << "Second-order moments: (" << moments[0] << ", " << moments[1] << ", " << moments[2] << ", " << moments[3] << ")\n";
	cv::imshow("Binary Image", imagebinary);
	waitKey(0);
	return 0;
}

*/
/*
int main()
{
	// imageinfo(imagepath);
	imageinfo(img3);
	DisplayHistogramWhite(imagepath3);
	int starttime = getTickCount();
	Mat paddedimage = lowpassfilter(img3);
	int endtime = getTickCount();
	cout << "Time taken for lowpass filter: " << (endtime - starttime) / getTickFrequency() << " seconds" << endl;
	imageinfo(paddedimage);
	Mat kerneldata = { 1.0 / 9, 1.0 / 9, 1.0 / 9,
		1.0 / 9, 1.0 / 9, 1.0 / 9,
		1.0 / 9, 1.0 / 9, 1.0 / 9 };
	starttime = getTickCount();
	filter2D(img3, paddedimage, -1, kerneldata, Point(-1, -1));
	endtime = getTickCount();
	cout << "Time taken to filter2D: " << (endtime - starttime) / getTickFrequency() << " seconds" << endl;
	imshow("Padded Image", paddedimage);
	Mat percentimage = percentfilter(img3, 1.0/9);
	imshow("Percent Filtered Image", percentimage);
	waitKey(0);
	// Display tick count and frequency
	return 0;
}
*/

/*
int main()
{
	//cv::imshow("Binary Image", binarypen);
	cout << "First white pixel: " << FindFirstWhitePixel(binarypen) << endl;
	cout << "First white pixel: " << FindFirstWhitePixel(binarypen) << endl;
	Point object1 = FindFirstWhitePixel(binarypen);
	contourSearch(binarypen, object1, new int[5000], new int[5000], 1);
	contourSearch4(binarypen, object1, new int[5000], new int[5000], 1);
	waitKey(0);
	return 0;
}
*/

int main()
{
	imshow("Bil", img9);
	Mat sobelimage = sobeledgedetect(img9);
	imshow("Sobel bil", sobelimage);
	Mat binarysobel = CreateBinaryImage(sobelimage, 100);

	//filter the sobel image with a lowpass filter to remove noise
	//binarysobel = lowpass5x5filter(binarysobel);

	imshow("Binary Image", binarysobel);
	Mat coloredContours = findContoursAndDraw(binarysobel, 128, 10000);
	imshow("Colored Contours", coloredContours);
	vector<	vector<Point>> contourscorners = findContoursAndSaveCorners(binarysobel);	
	vector<	vector<Point>> filteredContours = filterContoursByArea(contourscorners, 100, 10000);
	vector<Point> mostrect = mostrectangle(filteredContours);
	Mat croppedImage = findplate(img91, 128, 100, 10000);
	imshow("Cropped Image", croppedImage);

	waitKey(0);
	return 0;
}