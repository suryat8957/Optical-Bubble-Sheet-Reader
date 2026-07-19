from pathlib import Path

import cv2
import numpy as np


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_IMAGE_PATH = BASE_DIR / "images" / "sample_sheet.jpg"
DEFAULT_OUTPUT_PATH = BASE_DIR / "output" / "result.jpg"
ANSWER_KEY = {0: 1, 1: 4, 2: 0, 3: 3, 4: 1}


def order_points(points: np.ndarray) -> np.ndarray:
    ordered = np.zeros((4, 2), dtype="float32")
    point_sum = points.sum(axis=1)
    ordered[0] = points[np.argmin(point_sum)]
    ordered[2] = points[np.argmax(point_sum)]

    point_diff = np.diff(points, axis=1)
    ordered[1] = points[np.argmin(point_diff)]
    ordered[3] = points[np.argmax(point_diff)]
    return ordered


def find_document_contour(edged: np.ndarray):
    contours, _ = cv2.findContours(edged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    for contour in contours:
        perimeter = cv2.arcLength(contour, True)
        approximation = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
        if len(approximation) == 4:
            return approximation
    return None


def detect_bubbles(thresh: np.ndarray):
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    bubbles = []

    for contour in contours:
        _, _, width, height = cv2.boundingRect(contour)
        aspect_ratio = width / float(height)
        if width >= 20 and height >= 20 and 0.8 <= aspect_ratio <= 1.2:
            bubbles.append(contour)

    return sorted(bubbles, key=lambda contour: cv2.boundingRect(contour)[1])


def process_omr_image(image_bgr: np.ndarray, answer_key=None, save_path: Path | None = None):
    if image_bgr is None:
        raise ValueError("No image data provided.")

    answer_key = answer_key or ANSWER_KEY

    ratio = 800.0 / image_bgr.shape[0]
    resized = cv2.resize(image_bgr, (int(image_bgr.shape[1] * ratio), 800))

    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edged = cv2.Canny(blurred, 75, 200)

    doc_contour = find_document_contour(edged)
    if doc_contour is None:
        raise ValueError("Could not find the paper in the uploaded image.")

    rect = order_points(doc_contour.reshape(4, 2))
    width = max(int(np.linalg.norm(rect[2] - rect[3])), int(np.linalg.norm(rect[1] - rect[0])))
    height = max(int(np.linalg.norm(rect[1] - rect[2])), int(np.linalg.norm(rect[0] - rect[3])))

    destination = np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]],
        dtype="float32",
    )
    matrix = cv2.getPerspectiveTransform(rect, destination)
    warped = cv2.warpPerspective(resized, matrix, (width, height))
    warped_gray = cv2.warpPerspective(gray, matrix, (width, height))

    thresh = cv2.threshold(warped_gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    bubbles = detect_bubbles(thresh)

    if len(bubbles) < 25:
        raise ValueError(
            f"Only {len(bubbles)} bubbles were detected. Check the sheet alignment and image quality."
        )

    bubbles = bubbles[:25]
    bubbles = sorted(bubbles, key=lambda contour: cv2.boundingRect(contour)[1])

    total_questions = len(answer_key)
    correct_count = 0
    responses = []

    for question_index in range(total_questions):
        row = bubbles[question_index * 5 : (question_index + 1) * 5]
        row = sorted(row, key=lambda contour: cv2.boundingRect(contour)[0])

        max_pixels = 0
        bubbled_index = -1

        for choice_index, bubble in enumerate(row):
            mask = np.zeros(thresh.shape, dtype="uint8")
            cv2.drawContours(mask, [bubble], -1, 255, -1)
            pixels = cv2.countNonZero(cv2.bitwise_and(thresh, thresh, mask=mask))

            if pixels > max_pixels:
                max_pixels = pixels
                bubbled_index = choice_index

        correct_index = answer_key[question_index]
        is_correct = bubbled_index == correct_index
        responses.append(
            {
                "question": question_index + 1,
                "selected": bubbled_index,
                "correct": correct_index,
                "is_correct": is_correct,
            }
        )

        if is_correct:
            correct_count += 1
            cv2.drawContours(warped, [row[correct_index]], -1, (0, 255, 0), 3)
        else:
            if bubbled_index >= 0:
                cv2.drawContours(warped, [row[bubbled_index]], -1, (0, 0, 255), 3)
            cv2.drawContours(warped, [row[correct_index]], -1, (0, 255, 0), 3)

    percentage = (correct_count / total_questions) * 100 if total_questions else 0
    score_text = f"Score: {correct_count}/{total_questions} ({percentage:.1f}%)"
    cv2.putText(warped, score_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 0, 0), 2)

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(save_path), warped)

    return {
        "original": resized,
        "gray": gray,
        "blurred": blurred,
        "edged": edged,
        "threshold": thresh,
        "warped": warped,
        "score_text": score_text,
        "correct_count": correct_count,
        "total_questions": total_questions,
        "percentage": percentage,
        "responses": responses,
        "bubble_count": len(bubbles),
    }


def load_image(path: Path) -> np.ndarray:
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return image


def main():
    result = process_omr_image(load_image(DEFAULT_IMAGE_PATH), save_path=DEFAULT_OUTPUT_PATH)
    print(f"Detected {result['bubble_count']} bubbles.")
    print(result["score_text"])
    print(f"Saved output to {DEFAULT_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
