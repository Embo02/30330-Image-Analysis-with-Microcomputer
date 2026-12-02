
#include "test.h"
#include "find_plate.h"
#include "read_plate.h"
#include "live_camera.h"
#include <opencv2/freetype.hpp>
#include <opencv2/imgproc.hpp>


string imagepath2 = "C:\\Users\\embo7\\Desktop\\DTU\\30330 Image Analysis with Microcomputer\\Project\\30330-Image-Analysis-with-Microcomputer\\Pictures\\Haber-Bosch2.jpg";


Mat img2 = imread(imagepath2, IMREAD_GRAYSCALE);
Mat img21 = imread(imagepath2, IMREAD_COLOR);
Mat img3 = imread(imagepath2, IMREAD_COLOR);





int main()
{
    
    imshow("Bil", img2);

    Mat sobelimage = sobeledgedetect(img2);
    imshow("Sobel bil", sobelimage);

    Mat binarysobel = CreateBinaryImage(sobelimage, 200);

    //filter the sobel image with a lowpass filter to remove noise
    //binarysobel = lowpass5x5filter(binarysobel);

    imshow("Binary Image", binarysobel);

    Mat coloredContours = findContoursAndDraw(binarysobel, 1000, 100000);
    imshow("Colored Contours", coloredContours);

    vector<vector<Point>> contourscorners = findContours(binarysobel);
    vector<vector<Point>> filteredContours = filterContoursByArea(contourscorners, 1000, 100000);
    vector<Point> mostrect = mostrectangle(filteredContours);
    
    

    

    vector<Mat> croppedImages = findplates(img21, 200, 1000, 100000);
    showPlateResult(croppedImages[0], 1, img21);
    showPlateResult(croppedImages[1], 2, img21);
    showPlateResult(croppedImages[2], 3, img21);

    
    //print time to console
   

    
    /*
    cv::Mat img(300, 1200, CV_8UC3, cv::Scalar(0, 0, 0));

    auto ft2 = cv::freetype::createFreeType2();

    ft2->loadFontData("C:\\Users\\embo7\\Desktop\\DTU\\30330 Image Analysis with Microcomputer\\Project\\30330-Image-Analysis-with-Microcomputer\\Fonts\\din1451alt.ttf", 0);

    ft2->putText(
        img,
        "Sphinx of Black Quartz, Judge My Vow 1234567890",
        cv::Point(50, 200),
        48,                         // size in pixels
        cv::Scalar(255, 255, 255),
        -1,
        cv::LINE_AA,
        true
    );

    cv::imshow("Text", img);
    cv::waitKey(0);
	
    */


    //runLiveCamera(0);

    waitKey(0);
    return 0;
}



