
#include "test.h"
#include "find_plate.h"
#include "read_plate.h"

string imagepath2 = "C:/Users/Phillip/Desktop/Image analysis projekt/30330-Image-Analysis-with-Microcomputer/Pictures/sexcar.png";
string imagepath3 = "C:/Users/Phillip/Desktop/Image analysis projekt/30330-Image-Analysis-with-Microcomputer/Pictures/bil4.png";

Mat img2 = imread(imagepath2, IMREAD_GRAYSCALE);
Mat img21 = imread(imagepath2, IMREAD_COLOR);

int main()
{
    imshow("Bil", img2);

    Mat sobelimage = sobeledgedetect(img2);
    imshow("Sobel bil", sobelimage);

    Mat binarysobel = CreateBinaryImage(sobelimage, 100);

    //filter the sobel image with a lowpass filter to remove noise
    //binarysobel = lowpass5x5filter(binarysobel);

    imshow("Binary Image", binarysobel);

    Mat coloredContours = findContoursAndDraw(binarysobel, 300, 10000);
    imshow("Colored Contours", coloredContours);

    vector<vector<Point>> contourscorners = findContoursAndSaveCorners(binarysobel);
    vector<vector<Point>> filteredContours = filterContoursByArea(contourscorners, 300, 10000);
    vector<Point> mostrect = mostrectangle(filteredContours);

    Mat croppedImage = findplate(img21, 200, 300, 10000);
    showPlateResult(croppedImage);

    waitKey(0);
    return 0;
}
