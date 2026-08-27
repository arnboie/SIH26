"""
Aadhaar card field extractor (v3).

Why v3 exists
-------------
v1 used fixed pixel crops -> broke on any photo with different framing.
v2 tried to auto-detect text "rows" from Tesseract's own word boxes and
re-OCR each row -> better, but Tesseract's row/word detection itself
becomes unreliable on a noisy phone photo (it will sometimes merge
unrelated rows into one garbled blob, or split "Year of Birth : 2006"
into two disconnected pieces and drop half of it). Debugging that showed
the row-boundary math isn't the fragile part - Tesseract's own internal
segmentation on noisy input is.

v3's approach: stop trying to get one clean row crop right. Instead:
  1. Run one OCR pass over the whole (enhanced) image just to find the
     approximate vertical position of an anchor keyword ("Year", "जन्म",
     "वर्ष", "Birth", "Male", "Female", etc.) - we only need the anchor's
     position, not the whole line's text.
  2. Crop a generously padded band around that position (full width,
     +/-200px vertically at 3x scale) rather than a tightly fitted box.
  3. Re-OCR that band using SEVERAL different preprocessing variants
     (CLAHE contrast, Otsu threshold, plain grayscale, sharpened) and pool
     every variant's text together, instead of picking one "best" variant.
     Different variants read different parts of a noisy image cleanly, so
     pooling means we only need ONE of them to get each field right.
  4. Run the same variant-pooling on the whole page too (for the Aadhaar
     number and gender, which tend to read fine at full-page scale).
  5. Extract fields with regex over the whole pooled corpus, and for the
     name specifically, cluster near-duplicate OCR readings and vote for
     the most consistent spelling instead of trusting a single reading.

This trades some extra OCR calls (a handful of small crops, not the whole
image repeated many times) for much better resilience to a single bad
OCR pass on any one field.

Requirements
------------
    pip install opencv-python pytesseract numpy
    Tesseract-OCR installed. If the card has Hindi/Marathi text, also
    install the Hindi language pack:
        Windows: reinstall via https://github.com/UB-Mannheim/tesseract/wiki
                 and check "Hindi" under additional language data, OR
                 download hin.traineddata from
                 https://github.com/tesseract-ocr/tessdata and drop it in
                 C:\\Program Files\\Tesseract-OCR\\tessdata\\
        Linux:   sudo apt install tesseract-ocr-hin
"""

import cv2
import re
import sys
import pytesseract
import numpy as np
from collections import Counter

# ---------------------------------------------------------
# Config
# ---------------------------------------------------------
# pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

IMAGE_PATH = "aadhar.jpg"
OUTPUT_TXT = "aadhar_details.txt"
LANG_MODE = "eng+hin"
SCALE = 3

ANCHOR_WORDS = {"Year", "YOB", "Birth", "DOB", "जन्म", "वर्ष", "जन्‍्म"}


# ---------------------------------------------------------
# Language check
# ---------------------------------------------------------

def check_language_support():
    try:
        available = pytesseract.get_languages(config="")
    except Exception:
        return
    if "hin" in LANG_MODE and "hin" not in available:
        print(
            "WARNING: Hindi language data ('hin') is not installed for "
            "Tesseract. Lines with Hindi/Marathi text will read as garbage "
            "instead of erroring, which silently hurts accuracy.\n"
            "Fix: download hin.traineddata from "
            "https://github.com/tesseract-ocr/tessdata and place it in "
            "your Tesseract 'tessdata' folder.\n"
        )


def ocr_lang():
    try:
        available = pytesseract.get_languages(config="")
        return LANG_MODE if "hin" not in LANG_MODE or "hin" in available else "eng"
    except Exception:
        return LANG_MODE


# ---------------------------------------------------------
# Preprocessing variants
# ---------------------------------------------------------

def make_variants(gray_img):
    """Return several differently-processed versions of the same crop.
    Different variants read different parts of a noisy photo cleanly, so
    pooling their OCR output gives much better recall than trusting one."""
    variants = {}
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    variants["clahe"] = clahe.apply(gray_img)
    _, otsu = cv2.threshold(gray_img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    variants["otsu"] = otsu
    variants["plain"] = gray_img
    sharpen_kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    variants["sharpen"] = cv2.filter2D(variants["clahe"], -1, sharpen_kernel)
    return variants


def ocr_pool(gray_img, lang, psm=6):
    """OCR every preprocessing variant of gray_img and concatenate the text."""
    texts = []
    for img in make_variants(gray_img).values():
        try:
            texts.append(pytesseract.image_to_string(img, lang=lang, config=f"--oem 3 --psm {psm}"))
        except pytesseract.TesseractError:
            texts.append(pytesseract.image_to_string(img, lang="eng", config=f"--oem 3 --psm {psm}"))
    return "\n".join(texts)


# ---------------------------------------------------------
# Anchor-based region location
# ---------------------------------------------------------

def find_anchor_band(enhanced, lang, band_pad=200):
    """Find the approximate vertical position of the DOB/YOB/gender text
    block by locating a keyword, then return a generously padded
    full-width band around it (not a tight crop - tight crops are exactly
    what breaks on noisy input)."""
    data = pytesseract.image_to_data(enhanced, lang=lang, config="--oem 3 --psm 6",
                                      output_type=pytesseract.Output.DICT)
    H, W = enhanced.shape
    for i, word in enumerate(data["text"]):
        if word.strip() in ANCHOR_WORDS:
            top = data["top"][i]
            y0 = max(0, top - band_pad)
            y1 = min(H, top + band_pad)
            return enhanced[y0:y1, :]
    return None


# ---------------------------------------------------------
# Field extraction
# ---------------------------------------------------------

AADHAAR_RE = re.compile(r"\b\d{4}\s?\d{4}\s?\d{4}\b")
YOB_NEAR_KEYWORD_RE = re.compile(r"(?:Year|जन्म|वर्ष|Birth)[^\d]{0,15}(\d{4})", re.IGNORECASE)
YOB_STANDALONE_RE = re.compile(r"\b(19\d{2}|20\d{2})\b")
GENDER_RE = re.compile(r"\b(Male|Female)\b", re.IGNORECASE)

NAME_LINE_RE = re.compile(r"\b([A-Z][a-zA-Z.]+(?:\s+[A-Z][a-zA-Z.]+){1,3})\b")
NAME_BLACKLIST = {
    "government", "india", "aadhaar", "aadhar", "birth", "year", "date",
    "male", "female", "your", "ref", "no", "unique", "identification",
    "authority", "govt",
}


def collect_name_candidates(corpus):
    candidates = []
    for line in corpus.splitlines():
        for match in NAME_LINE_RE.finditer(line):
            candidate = match.group(1).strip()
            words = re.findall(r"[a-z]+", candidate.lower())
            if any(w in NAME_BLACKLIST for w in words):
                continue
            if len(candidate.split()) >= 2:
                candidates.append(candidate)
    return candidates


def pick_name(candidates):
    """Different OCR passes will mis-read one or two letters differently
    each time (e.g. 'Puthran' vs 'Puthwam'). Rather than trusting whichever
    reading happens to be longest, cluster readings that share the same
    first two words and vote for the most common full spelling within the
    largest such cluster."""
    if not candidates:
        return None

    def first_two(name):
        parts = name.split()
        return " ".join(p.lower() for p in parts[:2])

    clusters = {}
    for c in candidates:
        clusters.setdefault(first_two(c), []).append(c)

    best_cluster = max(clusters.values(), key=len)
    counts = Counter(best_cluster)
    # Prefer the most frequent exact spelling; tie-break on length.
    top_count = max(counts.values())
    tied = [name for name, cnt in counts.items() if cnt == top_count]
    return max(tied, key=len)


def extract_yob(corpus, band_corpus, aadhaar_number):
    """Try progressively looser patterns. OCR often drops a letter or two
    from 'Birth' ('Year of ith 2006'), so requiring the literal word
    'Birth' next to the year is too strict - fall back to any keyword
    within ~15 characters of a plausible year, and finally to any
    standalone plausible year found specifically in the anchor band
    (not the whole page, to avoid picking up barcode/ref-number digits)."""
    match = YOB_NEAR_KEYWORD_RE.search(corpus)
    if match:
        return match.group(1)

    aadhaar_digits = set()
    if aadhaar_number:
        aadhaar_digits = set(re.findall(r"\d{4}", aadhaar_number))

    for text in (band_corpus, corpus):
        for candidate in YOB_STANDALONE_RE.findall(text):
            if candidate not in aadhaar_digits:
                return candidate
    return None


def extract_fields(corpus, band_corpus, name_candidates):
    aadhaar_match = AADHAAR_RE.search(corpus)
    aadhaar_number = aadhaar_match.group(0) if aadhaar_match else None
    gender_match = GENDER_RE.search(corpus)

    return {
        "name": pick_name(name_candidates),
        "yob": extract_yob(corpus, band_corpus, aadhaar_number),
        "gender": gender_match.group(1).capitalize() if gender_match else None,
        "aadhaar_number": aadhaar_number,
    }


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------

def main():
    check_language_support()
    lang = ocr_lang()

    image = cv2.imread(IMAGE_PATH)
    if image is None:
        print(f"ERROR: Could not load image at '{IMAGE_PATH}'")
        sys.exit(1)
    print("Image loaded successfully")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray_up = cv2.resize(gray, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_CUBIC)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray_up)

    print("Running full-page OCR (multiple variants)...")
    full_corpus = ocr_pool(gray_up, lang)

    print("Locating and refining the DOB/YOB/gender text band...")
    band = find_anchor_band(enhanced, lang)
    band_corpus = ocr_pool(band, lang) if band is not None else ""

    corpus = full_corpus + "\n" + band_corpus
    name_candidates = collect_name_candidates(corpus)
    fields = extract_fields(corpus, band_corpus, name_candidates)

    report_lines = [
        "EXTRACTED DETAILS",
        "-------------------------",
        f"Name           : {fields['name'] or 'NOT FOUND'}",
        f"Year of Birth  : {fields['yob'] or 'NOT FOUND'}",
        f"Gender         : {fields['gender'] or 'NOT FOUND'}",
        f"Aadhaar Number : {fields['aadhaar_number'] or 'NOT FOUND'}",
        "",
        "-------------------------",
        "RAW OCR TEXT (for debugging)",
        "-------------------------",
        corpus.strip(),
    ]
    report = "\n".join(report_lines)
    print("\n" + report)

    with open(OUTPUT_TXT, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"\nSaved results to {OUTPUT_TXT}")


if __name__ == "__main__":
    main()