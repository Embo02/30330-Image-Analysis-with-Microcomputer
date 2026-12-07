
#include "read_plate.h"
#include <opencv2/imgproc.hpp>
#include <opencv2/freetype.hpp>
//#include <opencv2/geometry.hpp>
#include <cmath>


using namespace cv;
using namespace std;
constexpr int HU_MOMENTS_USED = 7;

struct CharacterTemplate { char symbol; Mat shape, boundary; Point2d center; array<double, 7> hu; };
struct CharacterRegion { Rect box; };

// Normalize all characters to the same size
static Mat normalizeCharacter(const Mat& image) {
    Mat output = Mat::zeros(40, 24, CV_8U);
    vector<Point> foreground;
    findNonZero(image, foreground);
    if (foreground.empty()) return output;

    Rect box = boundingRect(foreground);
    int width = min(20, max(1, cvRound(box.width * 36.0 / box.height)));
    Mat resized;
    resize(image(box), resized, Size(width, 36), 0, 0, INTER_AREA);
    resized.copyTo(output(Rect((24 - width) / 2, 2, width, 36)));
    return output;
}

// Extract character boundary
static Mat getBoundary(const Mat& image) {
    Mat edges;
    morphologyEx(image, edges, MORPH_GRADIENT, Mat::ones(3, 3, CV_8U));
    return edges;
}

// Calculate center of mass using moments
static Point2d getCenter(const Mat& image) {
    Mat binary;
    threshold(image, binary, 127, 255, THRESH_BINARY);
    Moments m = moments(binary, true);
    if (m.m00 == 0) return Point2d(12, 20);
    return Point2d(m.m10 / m.m00, m.m01 / m.m00);
}

// Calculate the first 7 Hu moments

static array<double, 7> getHu(const Mat& image) {
    Mat binary;
    threshold(image, binary, 127, 255, THRESH_BINARY);

    double raw[7];
    HuMoments(moments(binary, true), raw);

    array<double, 7> result{};
    for (int i = 0; i < 7; ++i) {
        double sign = (raw[i] > 0) - (raw[i] < 0);
        result[i] = -sign * log10(max(abs(raw[i]), 1e-30));
    }
    return result;
}


// Generate reference characters using DIN 1451 and OpenCV Hershey fonts
static vector<CharacterTemplate> createTemplates() {
    const string alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789";
    const int heights[] = { 72, 84, 96 };
    const int thicknesses[] = { -1, 1, 2, 3 };
    const Mat kernel = Mat::ones(2, 2, CV_8U);
    vector<CharacterTemplate> refs;

    const string fontPaths[] = {
        "C:\\Users\\embo7\\Desktop\\DTU\\30330 Image Analysis with Microcomputer\\Project\\30330-Image-Analysis-with-Microcomputer\\Fonts\\din1451alt.ttf",
        "C:\\Users\\embo7\\Desktop\\DTU\\30330 Image Analysis with Microcomputer\\Project\\30330-Image-Analysis-with-Microcomputer\\Fonts\\DINEngschriftStd.otf"
    };

    for (const string& fontPath : fontPaths) {
        Ptr<freetype::FreeType2> font = freetype::createFreeType2();
        font->loadFontData(fontPath, 0);

        for (char ch : alphabet) {
            for (int height : heights) {
                for (int thickness : thicknesses) {
                    Mat canvas = Mat::zeros(100, 85, CV_8U);
                    font->putText(canvas, string(1, ch), Point(6, 80), height,
                        Scalar(255), thickness, LINE_AA, true);

                    Mat original = normalizeCharacter(canvas), thicker, thinner;
                    dilate(original, thicker, kernel);
                    erode(original, thinner, kernel);

                    for (const Mat& shape : { original, thicker, thinner }) {
                        refs.push_back({ ch, shape, getBoundary(shape), getCenter(shape), getHu(shape) });
                    }
                }
            }
        }
    }

    const int hersheyFonts[] = {
        FONT_HERSHEY_SIMPLEX,
        FONT_HERSHEY_DUPLEX,
        FONT_HERSHEY_COMPLEX,
        FONT_HERSHEY_TRIPLEX,
        FONT_HERSHEY_PLAIN
    };
    const double hersheyScales[] = { 1.0, 1.4, 1.8 };

    for (char ch : alphabet) {
        for (int font : hersheyFonts) {
            for (int thickness = 1; thickness <= 4; ++thickness) {
                for (double scale : hersheyScales) {
                    Mat canvas = Mat::zeros(100, 85, CV_8U);
                    putText(canvas, string(1, ch), Point(6, 75), font, scale,
                        Scalar(255), thickness, LINE_AA);

                    Mat original = normalizeCharacter(canvas), thicker, thinner;
                    dilate(original, thicker, kernel);
                    erode(original, thinner, kernel);

                    for (const Mat& shape : { original, thicker, thinner }) {
                        refs.push_back({ ch, shape, getBoundary(shape), getCenter(shape), getHu(shape) });
                    }
                }
            }
        }
    }

    return refs;
}

// Region analysis: find individual characters using connected components
static vector<CharacterRegion> findCharacters(const Mat& binary) {
    Mat labels, stats, centers;
    int count = connectedComponentsWithStats(binary, labels, stats, centers, 8, CV_32S);
    vector<CharacterRegion> regions;

    for (int i = 1; i < count; ++i) {
        Rect box(stats.at<int>(i, CC_STAT_LEFT), stats.at<int>(i, CC_STAT_TOP),
            stats.at<int>(i, CC_STAT_WIDTH), stats.at<int>(i, CC_STAT_HEIGHT));
        int area = stats.at<int>(i, CC_STAT_AREA);

        if (box.height < binary.rows * 0.40 || box.height > binary.rows * 0.92) continue;
        if (box.width <= 5 || box.width >= binary.cols * 0.20 || area <= 25 || box.x <= 2) continue;
        regions.push_back({ box });
    }

    sort(regions.begin(), regions.end(), [](const CharacterRegion& a, const CharacterRegion& b) {
        return a.box.x < b.box.x;
        });
    return regions;
}

// Recognize characters using Shape, Boundary, Moments and Hu moments
static pair<char, double> recognizeCharacter(const Mat& character, bool isLetter,
    const vector<CharacterTemplate>& refs) {
    Mat shape = normalizeCharacter(character), boundary = getBoundary(shape);
    Point2d center = getCenter(shape);
    array<double, 7> hu = getHu(shape);

    char best = '?';
    double bestScore = numeric_limits<double>::max();

    for (const CharacterTemplate& ref : refs) {
        if (isLetter != (ref.symbol >= 'A' && ref.symbol <= 'Z')) continue;

        double difference = norm(shape, ref.shape, NORM_L1) / (255.0 * shape.total());
        double edgeDifference = norm(boundary, ref.boundary, NORM_L1) / (255.0 * shape.total());
        double centerDifference = abs(center.x - ref.center.x) + abs(center.y - ref.center.y);

        const double scales[7] = { 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0 };
        double huDifference = 0.0;

        for (int i = 0; i < HU_MOMENTS_USED; ++i) {
            huDifference += min(abs(hu[i] - ref.hu[i]) / scales[i], 1.0);
        }
        huDifference /= HU_MOMENTS_USED;

        double originalScore = 0.85 * difference + 0.15 * edgeDifference + 0.0002 * centerDifference;
        double score = 0.80 * originalScore + 0.20 * huDifference;

        if (score < bestScore) {
            bestScore = score;
            best = ref.symbol;
        }
    }
    return { best, bestScore };
}

// Main function: detect and recognize the seven characters
string readPlate(const Mat& plateImage) {
    if (plateImage.empty()) {
        cerr << "No cropped plate was supplied.\n";
        return "";
    }
    //float starttime = getTickCount();
    static const vector<CharacterTemplate> refs = createTemplates();
    //float stoptime = getTickCount();
    //float time = (stoptime - starttime) / getTickFrequency();
    //print time to console
    //cout << "time taken for createTemplates :" << time << "\n";
    Mat gray;

    if (plateImage.channels() == 3) cvtColor(plateImage, gray, COLOR_BGR2GRAY);
    else if (plateImage.channels() == 4) cvtColor(plateImage, gray, COLOR_BGRA2GRAY);
    else gray = plateImage.clone();

    const double cropFractions[] = { 0.0, 0.08, 0.12, 0.14 };
    string bestText;
    double bestScore = numeric_limits<double>::max();
    Mat bestPreview;

    for (double fraction : cropFractions) {
        int left = cvRound(gray.cols * fraction);
        Mat enlarged, binary;

        resize(gray(Rect(left, 0, gray.cols - left, gray.rows)), enlarged, Size(), 3.0, 3.0, INTER_CUBIC);
        GaussianBlur(enlarged, enlarged, Size(3, 3), 0);
        threshold(enlarged, binary, 0, 255, THRESH_BINARY_INV | THRESH_OTSU);

        vector<CharacterRegion> regions = findCharacters(binary);
        if (regions.size() < 7) continue;

        // Try groups of seven to avoid the DK strip and plate frame
        for (size_t start = 0; start + 7 <= regions.size(); ++start) {
            string text;
            double score = 0;
            int smallestHeight = binary.rows, largestHeight = 0;

            for (int i = 0; i < 7; ++i) {
                Rect box = regions[start + i].box;
                auto prediction = recognizeCharacter(binary(box), i < 2, refs);

                text += prediction.first;
                score += prediction.second;
                smallestHeight = min(smallestHeight, box.height);
                largestHeight = max(largestHeight, box.height);
            }

            score += 0.10 * (largestHeight - smallestHeight) / max(1.0, double(largestHeight));
            if (score >= bestScore) continue;

            bestScore = score;
            bestText = text;

            cvtColor(binary, bestPreview, COLOR_GRAY2BGR);
            for (int i = 0; i < 7; ++i) {
                Rect box = regions[start + i].box;
                //rectangle(bestPreview, box, Scalar(0, 255, 0), 2);

                string character(1, text[i]);
                int baseline = 0;
                /*
                Size labelSize = getTextSize(character, FONT_HERSHEY_SIMPLEX, 0.7, 2, &baseline);
                int labelX = box.x + (box.width - labelSize.width) / 2;
                int labelY = box.y - 5;
                
                    labelY = box.y + box.height + labelSize.height + 5;
                
                putText(bestPreview, character, Point(max(0, labelX), labelY),
                        FONT_HERSHEY_SIMPLEX, 0.9, Scalar(0, 0, 255), 2, LINE_AA);
                putText(bestPreview, character, Point(max(0, labelX)+2, labelY-2),
                        FONT_HERSHEY_SIMPLEX, 0.7, Scalar(120, 200, 80), 2, LINE_AA);
                        */
            }
        }
    }

    //if (!bestPreview.empty()) imshow("Classical Character Segmentation", bestPreview);
    if (bestText.empty()) cerr << "Could not isolate seven characters.\n";

    return bestText;
}
void showPlateResult(const Mat& croppedImage, int index, const Mat originalImage) {
    if (croppedImage.empty()) {
        cout << "No license plate detected." << endl;
        return;
    }
	String DisplayText = "Score :";
	DisplayText += to_string(index);
	String plateText = readPlate(croppedImage);

    imshow(DisplayText + " - Cropped Image", croppedImage);

    namedWindow(DisplayText, WINDOW_NORMAL | WINDOW_KEEPRATIO);
    resizeWindow(DisplayText, 4000/2 , 3000/2);

	Mat preview = originalImage.clone();
    putText(preview, plateText, Point(20-2, 100-2), FONT_HERSHEY_SIMPLEX, 3.1, Scalar(0, 0, 255), 5, LINE_AA);
	//putText(preview, plateText, Point(80, 400), FONT_HERSHEY_SIMPLEX,16.0, Scalar(0, 0, 255), 16, LINE_AA);
	imshow(DisplayText, preview);

	cout << "Detected plate: " << plateText << endl;
	// Print original image with the text of the detected plate on top of the image
    
}