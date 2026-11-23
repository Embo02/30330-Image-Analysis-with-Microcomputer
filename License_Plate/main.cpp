
#include "test.h"
#include "find_plate.h"
#include "read_plate.h"
#include "live_camera.h"

int runImageTest()
{
    string imagepath2 = "C:/Users/phill/OneDrive/Skrivebord/Image analysis projekt/30330-Image-Analysis-with-Microcomputer/Pictures/bil.png";
    string imagepath3 = "C:/Users/phill/OneDrive/Skrivebord/Image analysis projekt/30330-Image-Analysis-with-Microcomputer/Pictures/bil2.png";

    Mat img2 = imread(imagepath2, IMREAD_GRAYSCALE);
    Mat img21 = imread(imagepath2, IMREAD_COLOR);
    Mat img3 = imread(imagepath3, IMREAD_COLOR);
    /*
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
    */


    float starttime = getTickCount();

    Mat croppedImage = findplate(img21, 200, 300, 10000);
    showPlateResult(croppedImage,1);

    float stoptime = getTickCount();
    float time = (stoptime - starttime) / getTickFrequency();
    //print time to console
    cout << "time taken for picture 1 :" << time << "\n";


    starttime = getTickCount();

    Mat croppedImage2 = findplate(img21, 200, 300, 10000);
    showPlateResult(croppedImage2,2);

    stoptime = getTickCount();
    time = (stoptime - starttime) / getTickFrequency();
    //print time to console
    cout << "time taken for picture 2 :" << time << "\n";





    waitKey(0);
    return 0;
}

// Switch to runImageTest() to run the original still-image tests.
int main() {
    //return runLiveCamera(0);       // Webcam
    //return runScreenCapture();     // Screen capture
    //return runVideoFile(R"(C:/Users/phill/OneDrive/Skrivebord/Image analysis projekt/30330-Image-Analysis-with-Microcomputer/Pictures/carvideo.mkv)");
      return runImageTest();        // still picture
}
