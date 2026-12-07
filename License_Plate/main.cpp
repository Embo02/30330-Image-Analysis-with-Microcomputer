
#include "test.h"
#include "find_plate.h"
#include "read_plate.h"
#include "live_camera.h"
#include <opencv2/freetype.hpp>
#include <opencv2/imgproc.hpp>



string imagepath2 = "C:\\Users\\embo7\\Desktop\\DTU\\30330 Image Analysis with Microcomputer\\Project\\30330-Image-Analysis-with-Microcomputer\\Pictures\\tysknummerplade.jpg";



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
  
    namedWindow("Colored Contours", WINDOW_NORMAL | WINDOW_KEEPRATIO);
    resizeWindow("Colored Contours", 4000 / 2, 3000 / 2);
    imshow("Colored Contours", coloredContours);



    vector<vector<Point>> contourscorners = findContours(binarysobel);
    vector<vector<Point>> filteredContours = filterContoursByArea(contourscorners, 1000, 100000);
    vector<Point> mostrect = mostrectangle(filteredContours);
    
    

    float starttime = getTickCount();
   
    vector<Mat> croppedImages = findplates(img21, 200, 1000, 100000);
    showPlateResult(croppedImages[0], 1, img21);
    showPlateResult(croppedImages[1], 2, img21);
    showPlateResult(croppedImages[2], 3, img21);

    float stoptime = getTickCount();
    float time = (stoptime - starttime) / getTickFrequency();
    //print time to console
    cout << "time taken for first image:" << time << "\n";



   
    float starttime2 = getTickCount();

    vector<Mat> croppedImages2 = findplates(img21, 200, 1000, 100000);

    float stoptime2 = getTickCount();
    float time2 = (stoptime2 - starttime2) / getTickFrequency();
    //print time to console
    cout << "time taken for findplates :" << time2 << "\n";
    

    float starttime3 = getTickCount();

    showPlateResult(croppedImages2[0], 1, img21);
    showPlateResult(croppedImages2[1], 2, img21);
    showPlateResult(croppedImages2[2], 3, img21);

    float stoptime3 = getTickCount();
    float time3 = (stoptime3 - starttime3) / getTickFrequency();
    //print time to console
    cout << "time taken for showPlateResult after template has been created:" << time3  << "\n";

    


   

    


    //runLiveCamera(0);

    waitKey(0);
    return 0;
}



