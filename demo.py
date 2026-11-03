"""
MMFeat: Image Matching and Homography Estimation Demo.
"""

import argparse
import cv2
import numpy as np

from modules.mmfeat import MMFeat


def argparser():
    parser = argparse.ArgumentParser(description="Configurations for the MMFeat image matching demo.")
    parser.add_argument('--max_kpts', type=int, default=30000,
                        help='Maximum number of keypoints.')
    parser.add_argument('--weight', type=str,
                        default=r"weights/mmfeat_final.pth",
                        help='Path to the pretrained MMFeat weights.')
    parser.add_argument('--query', type=str,
                        default='img/SO1a.png',
                        help='Path to the query image to be matched.')
    parser.add_argument('--gallery', type=str,
                        default='img/SO1b.png',
                        help='Path to the candidate reference image.')
    return parser.parse_args()


def perspective_draw(img1_projected, img2):
    """Overlay the warped query image onto the reference image with increased brightness."""
    # Create binary mask for the projected region
    if img1_projected.ndim != 2:
        gray_projected = cv2.cvtColor(img1_projected, cv2.COLOR_BGR2GRAY)
    else:
        gray_projected = img1_projected
    _, mask_projected = cv2.threshold(gray_projected, 1, 255, cv2.THRESH_BINARY)

    # Increase brightness in the projected region for clearer visualization
    brightness_increase = 20
    img1_brightened = cv2.add(img1_projected, np.ones_like(img1_projected) * brightness_increase)

    # Blend the brightened projected region into the reference image
    result = img2.copy()
    result = cv2.bitwise_and(result, result, mask=cv2.bitwise_not(mask_projected))
    result += cv2.bitwise_and(img1_brightened, img1_brightened, mask=mask_projected)
    return result


class MatchingDemo:
    def __init__(self, args):
        self.args = args
        self.ref_frame = None
        self.current_frame = None
        self.H = None

        # Homography RANSAC threshold
        self.ransac_thr = 3.0

        # Initialize MMFeat matcher
        self.matcher = MMFeat(weights=args.weight, top_k=args.max_kpts)

        # Font settings for captions
        self.font = cv2.FONT_HERSHEY_SIMPLEX
        self.font_scale = 0.9
        self.line_type = cv2.LINE_AA

    def put_text(self, canvas, text, org, font_face, font_scale, border_color, thickness, line_type):
        """Draw caption text on the canvas."""
        cv2.putText(img=canvas, text=text, org=org, fontFace=font_face, fontScale=font_scale,
                    color=border_color, thickness=thickness + 2, lineType=line_type)

    def process(self):
        self.ref_frame = cv2.imread(self.args.query)
        self.current_frame = cv2.imread(self.args.gallery)

        if self.ref_frame is None:
            raise FileNotFoundError(f"Failed to load query image: {self.args.query}")
        if self.current_frame is None:
            raise FileNotFoundError(f"Failed to load gallery image: {self.args.gallery}")

        self.width = self.ref_frame.shape[1] + self.current_frame.shape[1]
        self.height = max(self.ref_frame.shape[0], self.current_frame.shape[0])
        self.window_name = "MMFeat Image Matching"
        cv2.namedWindow(self.window_name, flags=cv2.WINDOW_GUI_NORMAL)
        cv2.resizeWindow(self.window_name, self.width, self.height)

        # Match features and draw matches
        matched_frame, projected_img = self.match_and_draw(self.ref_frame, self.current_frame)

        cv2.imshow(self.window_name, matched_frame)
        cv2.imshow("Projected & Brightened", projected_img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    def match_and_draw(self, ref_frame, current_frame):
        # Detect, compute, and match features using MMFeat
        points1, points2 = self.matcher.match_mmfeat(ref_frame, current_frame, top_k=self.args.max_kpts)

        if len(points1) > 3 and len(points2) > 3:
            self.H, inliers = cv2.findHomography(
                points1, points2, cv2.USAC_MAGSAC,
                ransacReprojThreshold=self.ransac_thr,
                maxIters=5000,
                confidence=0.995
            )
            inliers = inliers.flatten() > 0

            kp1 = [cv2.KeyPoint(p[0], p[1], 5) for p in points1[inliers]]
            kp2 = [cv2.KeyPoint(p[0], p[1], 5) for p in points2[inliers]]
            good_matches = [cv2.DMatch(i, i, 0) for i in range(len(kp1))]

            # Warp the query image into the reference image coordinate frame
            ref_projected = cv2.warpPerspective(
                ref_frame, self.H, (current_frame.shape[1], current_frame.shape[0])
            )

            # Draw inlier matches
            matched_frame = cv2.drawMatches(
                ref_frame, kp1, current_frame, kp2, good_matches, None,
                matchColor=(0, 200, 0), flags=2
            )
        else:
            return ref_frame, current_frame

        project_img = perspective_draw(ref_projected, current_frame)
        color = (240, 89, 169)

        # Draw border rectangle around the matched frame
        cv2.rectangle(matched_frame, (2, 2), (self.width - 2, self.height - 2), color, 5)

        # Draw match count caption
        self.put_text(
            canvas=matched_frame,
            text=f"MMFeat Matches: {len(good_matches)}",
            org=(10, 30),
            font_face=self.font,
            font_scale=self.font_scale,
            border_color=color,
            thickness=1,
            line_type=self.line_type
        )

        return matched_frame, project_img


if __name__ == "__main__":
    demo = MatchingDemo(args=argparser())
    demo.process()
