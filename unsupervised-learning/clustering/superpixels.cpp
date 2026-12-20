#include "../../utils/image.hpp"

cv::Mat rgb_to_cielab(cv::Mat &img){
    // First, we need to convert sRGB to linear RGB by gamma decompression
    for (int i = 0; i < img.rows; i++){
        for (int j = 0; j < img.cols; j++){
            cv::Vec3b values = img.at<cv::Vec3b>(i, j);

            std::cout << (int)values[0] << " " << (int)values[1] << " " << (int)values[2] << std::endl;
        }
    }

    return img;
}

int main(){
    std::string img_path = "../../data/cloudy_mountains.jpg";
    // std::string img_path = "../../data/rocking_horse.jpg";

    cv::Mat img = read_image(img_path);
    // show_image(img);

    cv::Mat cie_img = rgb_to_cielab(img);

    return 0;
}