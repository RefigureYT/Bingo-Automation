import os
import sys
import re
import json

import numpy as np

# --------------------------------------------------------
# Dependências (OpenCV + EasyOCR)
# --------------------------------------------------------
try:
    import cv2
except ImportError:
    print("OpenCV não encontrado. Instalando opencv-python-headless...", file=sys.stderr)
    os.system(f"{sys.executable} -m pip install -q opencv-python-headless")
    import cv2

try:
    import easyocr
except ImportError:
    print("EasyOCR não encontrado. Instalando...", file=sys.stderr)
    os.system(f"{sys.executable} -m pip install -q easyocr")
    import easyocr

# importa o OCR de números
import bingo_ocr

# --------------------------------------------------------
# Configuração de CPU / Threads
# --------------------------------------------------------
NUM_THREADS = os.cpu_count() or 4

os.environ["OMP_NUM_THREADS"] = str(NUM_THREADS)
os.environ["OPENBLAS_NUM_THREADS"] = str(NUM_THREADS)
os.environ["MKL_NUM_THREADS"] = str(NUM_THREADS)
os.environ["NUMEXPR_NUM_THREADS"] = str(NUM_THREADS)

try:
    cv2.setNumThreads(NUM_THREADS)
except Exception:
    pass


# --------------------------------------------------------
# Utilidades de geometria / perspectiva
# --------------------------------------------------------
def find_card_contour(image):
    """
    Encontra o quadrilátero da cartela de bingo na foto.
    Ignora contornos muito pequenos e usa o bounding box
    do maior contorno grande encontrado.
    """
    h, w = image.shape[:2]
    img_area = w * h

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 75, 200)

    # Dilata/erode para unir bordas quebradas
    kernel = np.ones((5, 5), np.uint8)
    edges = cv2.dilate(edges, kernel, iterations=2)
    edges = cv2.erode(edges, kernel, iterations=1)

    contours, _ = cv2.findContours(
        edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    if not contours:
        raise RuntimeError("Nenhum contorno encontrado na imagem.")

    contours = sorted(contours, key=cv2.contourArea, reverse=True)

    best_pts = None

    # Procura um contorno "grande" (pelo menos 20% da área da imagem)
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < img_area * 0.20:
            continue

        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)

        if len(approx) >= 4:
            pts = approx.reshape(-1, 2).astype("float32")
            # Usa o bounding box desse contorno para garantir 4 pontos
            x, y, w_box, h_box = cv2.boundingRect(pts.astype("int"))
            best_pts = np.array(
                [
                    [x, y],
                    [x + w_box, y],
                    [x + w_box, y + h_box],
                    [x, y + h_box],
                ],
                dtype="float32",
            )
            break

    # Fallback: se nada passou no filtro, usa o maior contorno mesmo
    if best_pts is None:
        cnt = contours[0]
        x, y, w_box, h_box = cv2.boundingRect(cnt)
        best_pts = np.array(
            [
                [x, y],
                [x + w_box, y],
                [x + w_box, y + h_box],
                [x, y + h_box],
            ],
            dtype="float32",
        )

    return best_pts


def order_points(pts):
    """
    Ordena pontos de um quadrilátero:
    [top-left, top-right, bottom-right, bottom-left]
    """
    rect = np.zeros((4, 2), dtype="float32")

    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]  # top-left
    rect[2] = pts[np.argmax(s)]  # bottom-right

    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]  # top-right
    rect[3] = pts[np.argmax(diff)]  # bottom-left

    return rect


def four_point_warp(image, pts):
    """
    Aplica transformação de perspectiva para "abrir" a cartela.
    """
    rect = order_points(pts)
    (tl, tr, br, bl) = rect

    widthA = np.linalg.norm(br - bl)
    widthB = np.linalg.norm(tr - tl)
    maxWidth = int(max(widthA, widthB))

    heightA = np.linalg.norm(tr - br)
    heightB = np.linalg.norm(tl - bl)
    maxHeight = int(max(heightA, heightB))

    dst = np.array(
        [
            [0, 0],
            [maxWidth - 1, 0],
            [maxWidth - 1, maxHeight - 1],
            [0, maxHeight - 1],
        ],
        dtype="float32",
    )

    M = cv2.getPerspectiveTransform(rect, dst)
    warped = cv2.warpPerspective(
        image, M, (maxWidth, maxHeight), flags=cv2.INTER_LINEAR
    )
    return warped


def crop_bingo_region(card_img):
    """
    Recorta a área BINGO + grade 5x5.

    - Ignora o contorno da folha inteira (muito grande).
    - Usa um retângulo intermediário (região do BINGO + grade).
    - Bordas de segurança menores, para não ficar tanta área branca.
    """
    h, w = card_img.shape[:2]
    card_area = w * h

    gray = cv2.cvtColor(card_img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)

    contours, _ = cv2.findContours(
        edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE
    )

    candidates = []

    for c in contours:
        x, y, wc, hc = cv2.boundingRect(c)
        area = wc * hc
        area_frac = area / float(card_area)

        # 👉 Agora NÃO deixo a folha inteira concorrer:
        #    pego apenas áreas intermediárias (~BINGO + grade)
        if area_frac < 0.15 or area_frac > 0.70:
            continue

        ratio = hc / float(wc)
        if ratio < 0.8 or ratio > 1.4:
            continue

        y_frac = y / float(h)
        # ignora coisas muito no topo (título/frase)
        if y_frac < 0.10:
            continue

        candidates.append((area, x, y, wc, hc))

    if candidates:
        # maior candidato entre os intermediários → região do BINGO
        area, x, y, wc, hc = max(candidates, key=lambda t: t[0])

        # 👉 Bordas de segurança menores (antes era 0.35, 0.08)
        pad_top = int(hc * 0.12)   # sobe só um pouco pra pegar "CARTELA N" + BINGO
        pad_bottom = int(hc * 0.05)
        pad_x = int(wc * 0.06)

        x0 = max(0, x - pad_x)
        y0 = max(0, y - pad_top)
        x1 = min(w, x + wc + pad_x)
        y1 = min(h, y + hc + pad_bottom)

        if x1 > x0 and y1 > y0:
            return card_img[y0:y1, x0:x1]

    # Fallback mais "agressivo": corta o topo da folha
    top = int(h * 0.30)     # antes era 0.18 (pegava a frase)
    bottom = int(h * 0.98)
    left = int(w * 0.10)
    right = int(w * 0.90)

    top = max(0, min(top, h - 1))
    bottom = max(top + 1, min(bottom, h))
    left = max(0, min(left, w - 1))
    right = max(left + 1, min(right, w))

    return card_img[top:bottom, left:right]

# --------------------------------------------------------
# Detecção automática de orientação (0/90/180/270)
# --------------------------------------------------------
def rotate_image(img, angle):
    if angle == 0:
        return img
    if angle == 90:
        return cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    if angle == 180:
        return cv2.rotate(img, cv2.ROTATE_180)
    if angle == 270:
        return cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)

    # fallback genérico
    (h, w) = img.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(img, M, (w, h))


def score_orientation(img, reader):
    """
    Usa EasyOCR para ler o TOPO da cartela e dar uma "nota" para a orientação.
    Quanto mais texto legível e mais parecido com 'BINGO / PARÓQUIA', maior a nota.
    """
    h, w = img.shape[:2]
    # região do topo (onde ficam PARÓQUIA + BINGO)
    roi = img[0:int(h * 0.35), :]

    results = reader.readtext(roi, detail=1, paragraph=False)
    if not results:
        return 0.0, ""

    texts = []
    score = 0.0

    for (_, text, prob) in results:
        cleaned = re.sub(r"\s+", "", text)
        if not cleaned:
            continue
        texts.append(cleaned)
        score += prob * len(cleaned)  # mais letras * probabilidade

    full = " ".join(t.upper() for t in texts)

    # Bônus se aparecer algo próximo do que esperamos
    if "BINGO" in full:
        score += 100.0
    if "PAROQUIA" in full or "PARÓQUIA" in full:
        score += 50.0

    return score, full


def auto_orient(card_img, reader):
    """
    Testa rotações 0, 90, 180 e 270 e escolhe a melhor nota.
    Retorna (imagem_upright, angulo_escolhido, texto_detectado).
    """
    best = None

    for angle in (0, 90, 180, 270):
        rotated = rotate_image(card_img, angle)
        s, text = score_orientation(rotated, reader)

        if best is None or s > best[0]:
            best = (s, angle, rotated, text)

    return best[2], best[1], best[3]


# --------------------------------------------------------
# Pré-processamento completo da foto
# --------------------------------------------------------
def preprocess_bingo_image(input_path, output_path, reader):
    """
    1) Carrega a foto original.
    2) Encontra o quadrilátero da cartela.
    3) Corrige perspectiva (warp).
    4) Ajusta orientação para deixar o texto em pé.
    5) Recorta BINGO + grade com bordas de segurança.
    6) Salva a imagem final em output_path.
    """
    img = cv2.imread(input_path)
    if img is None:
        raise FileNotFoundError(f"Não foi possível carregar a imagem em: {input_path}")

    pts = find_card_contour(img)
    warped = four_point_warp(img, pts)

    upright, angle, _ = auto_orient(warped, reader)

    # Recorta apenas BINGO + grade 5x5, com bordas de segurança
    bingo_roi = crop_bingo_region(upright)

    ok = cv2.imwrite(output_path, bingo_roi)
    if not ok:
        raise RuntimeError(f"Falha ao salvar imagem pré-processada em: {output_path}")

    return angle


# --------------------------------------------------------
# Pipeline completo: PREPROCESS + OCR
# --------------------------------------------------------
def process_full_bingo(image_path):
    image_path = os.path.abspath(image_path)
    print(f"[bingo_preprocess] Recebendo imagem: {image_path}", file=sys.stderr)

    base_dir = os.path.dirname(os.path.abspath(__file__))
    tmp_dir = os.path.join(base_dir, "tmp")
    os.makedirs(tmp_dir, exist_ok=True)

    output_path = os.path.join(tmp_dir, "bingo_preprocess.jpg")

    reader = bingo_ocr.get_reader()

    print("[bingo_preprocess] Pré-processando imagem...", file=sys.stderr)
    angle = preprocess_bingo_image(image_path, output_path, reader)

    print("[bingo_preprocess] Rodando OCR 5x5...", file=sys.stderr)
    card = bingo_ocr.process_bingo_image(
        output_path, reader=reader, verbose=False
    )

    return {
        "angle": angle,
        "card": card,
        "preprocessed_path": output_path,
    }

# --------------------------------------------------------
# Interface de linha de comando (para Node chamar)
# --------------------------------------------------------
def main():
    """
    Uso em terminal / Node:
        python bingo_preprocess.py CAMINHO_DA_FOTO

    Saída (stdout): JSON com os campos:
        { "angle": ..., "card": [[...]], "preprocessed_path": "..." }
    """
    if len(sys.argv) < 2:
        print("Uso: python bingo_preprocess.py CAMINHO_DA_FOTO", file=sys.stderr)
        sys.exit(1)

    image_path = sys.argv[1]

    result = process_full_bingo(image_path)
    # ÚNICA coisa que vai para stdout:
    print(json.dumps(result, ensure_ascii=False))

if __name__ == "__main__":
    main()
