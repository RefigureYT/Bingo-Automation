import os
import re
import cv2
import numpy as np
import sys

# --------------------------------------------------------
# Configuração de CPU / Threads (usa o máximo de núcleos)
# --------------------------------------------------------
NUM_THREADS = os.cpu_count() or 4

os.environ["OMP_NUM_THREADS"] = str(NUM_THREADS)
os.environ["OPENBLAS_NUM_THREADS"] = str(NUM_THREADS)
os.environ["MKL_NUM_THREADS"] = str(NUM_THREADS)
os.environ["NUMEXPR_NUM_THREADS"] = str(NUM_THREADS)

try:
    import easyocr
except ImportError:
    print("EasyOCR não encontrado. Instalando...", file=sys.stderr)
    os.system("pip install easyocr opencv-python-headless")
    import easyocr

# Reader global carregado uma única vez por processo
_READER = None

def get_reader():
    """
    Retorna uma instância única do EasyOCR.Reader.
    Assim o modelo é carregado apenas uma vez.
    """
    global _READER
    if _READER is None:
        _READER = easyocr.Reader(['pt', 'en'], gpu=False)
    return _READER

# Tenta configurar o OpenCV para usar vários threads
try:
    cv2.setNumThreads(NUM_THREADS)
except Exception:
    pass

# --------------------------------------------------------
# Localização automática da grade 5x5 na cartela
# --------------------------------------------------------
def crop_bingo_grid(full_img):
    """
    1) Encontra o retângulo principal da cartela (que inclui 'BINGO' e a grade).
    2) Dentro desta região, encontra o retângulo da grade 5x5 de números.
    Retorna somente a imagem da grade (5 linhas x 5 colunas).
    """
    if full_img is None:
        raise ValueError("Imagem inválida recebida em crop_bingo_grid.")

    # Passo 1: encontrar a região da cartela dentro da imagem inteira
    gray = cv2.cvtColor(full_img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 50, 150)

    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise RuntimeError("Nenhum contorno encontrado para localizar a cartela.")

    # Maior contorno: deve ser a região retangular da cartela ("CARTELA N°", BINGO + grade)
    def rect_area(cnt):
        x, y, w, h = cv2.boundingRect(cnt)
        return w * h

    card_cnt = max(contours, key=rect_area)
    x, y, w, h = cv2.boundingRect(card_cnt)
    card = full_img[y:y + h, x:x + w]

    # Passo 2: dentro da cartela, encontrar a área quadrada da grade numérica (sem a palavra BINGO)
    card_gray = cv2.cvtColor(card, cv2.COLOR_BGR2GRAY)
    card_blur = cv2.GaussianBlur(card_gray, (5, 5), 0)
    edges_card = cv2.Canny(card_blur, 50, 150)

    contours2, _ = cv2.findContours(edges_card, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours2:
        raise RuntimeError("Nenhum contorno encontrado dentro da cartela para localizar a grade.")

    ch, cw = card_gray.shape
    grid_candidates = []

    for cnt in contours2:
        x2, y2, w2, h2 = cv2.boundingRect(cnt)
        area = w2 * h2
        # ignorar coisas no topo (CARTELA N°, BINGO etc.)
        if y2 < ch * 0.20:
            continue
        # grade é aproximadamente quadrada
        ratio = h2 / float(w2)
        if 0.8 <= ratio <= 1.2:
            grid_candidates.append((area, x2, y2, w2, h2))

    if not grid_candidates:
        # fallback: pega o maior retângulo abaixo de 20% da altura
        for cnt in contours2:
            x2, y2, w2, h2 = cv2.boundingRect(cnt)
            if y2 >= ch * 0.20:
                area = w2 * h2
                grid_candidates.append((area, x2, y2, w2, h2))

    if not grid_candidates:
        raise RuntimeError("Não foi possível localizar a grade 5x5 dentro da cartela.")

    # Maior candidato válido é a grade 5x5
    _, gx, gy, gw, gh = max(grid_candidates, key=lambda t: t[0])
    grid = card[gy:gy + gh, gx:gx + gw]

    return grid


# --------------------------------------------------------
# OCR de uma célula da grade
# --------------------------------------------------------
def read_cell_number(reader, cell_img, max_value=99, min_prob=0.2):
    """
    Executa OCR em uma única célula da grade.
    - Usa apenas dígitos (0–9)
    - Converte diretamente o texto retornado pelo EasyOCR
    - Descarta qualquer número > max_value (ex.: > 99)
    - Escolhe o candidato com MAIS dígitos; em empate, maior probabilidade.
    Retorna int ou None.
    """
    # Pré-processamento: escala de cinza + CLAHE + aumento de tamanho
    gray = cv2.cvtColor(cell_img, cv2.COLOR_BGR2GRAY)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    # Aumenta o tamanho da célula para facilitar o OCR
    scale = 2.5
    resized = cv2.resize(enhanced, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)

    # EasyOCR funciona bem com imagens em 3 canais
    resized_bgr = cv2.cvtColor(resized, cv2.COLOR_GRAY2BGR)

    results = reader.readtext(
        resized_bgr,
        allowlist='0123456789',
        detail=1,
        workers=0,       # multiprocess no Windows costuma atrapalhar
        paragraph=False
    )

    if not results:
        return None

    best_num = None
    best_prob = -1.0
    best_len = 0

    for (bbox, text, prob) in results:
        if prob < min_prob:
            continue

        cleaned = re.sub(r'[^0-9]', '', text)
        if not cleaned:
            continue

        try:
            n = int(cleaned)
        except ValueError:
            continue

        if n <= 0 or n > max_value:
            continue

        length = len(cleaned)

        # Critério:
        # 1) prefere números com mais dígitos (ex.: 18 em vez de 1)
        # 2) em empate de tamanho, prefere maior probabilidade
        if (length > best_len) or (length == best_len and prob > best_prob):
            best_num = n
            best_prob = prob
            best_len = length

    return best_num


# --------------------------------------------------------
# Montar a cartela 5x5 a partir da grade
# --------------------------------------------------------
def build_bingo_card(reader, grid_img, max_value=99):
    """
    Divide a imagem da grade em 5x5 células e faz OCR em cada uma.
    Retorna uma lista de listas 5x5 com inteiros ou None.
    """
    gh, gw = grid_img.shape[:2]
    cell_h = gh // 5
    cell_w = gw // 5

    card = []

    for row in range(5):
        row_vals = []
        for col in range(5):
            y_start = row * cell_h
            y_end = (row + 1) * cell_h if row < 4 else gh
            x_start = col * cell_w
            x_end = (col + 1) * cell_w if col < 4 else gw

            cell = grid_img[y_start:y_end, x_start:x_end]
            num = read_cell_number(reader, cell, max_value=max_value)
            row_vals.append(num)
        card.append(row_vals)

    return card

def process_bingo_image(image_file, reader=None, verbose=False):
    image_file = os.path.abspath(image_file)

    if verbose:
        print(f"[bingo_ocr] Imagem recebida: {image_file}", file=sys.stderr)

    full_img = cv2.imread(image_file)
    if full_img is None:
        raise FileNotFoundError(f"Não foi possível carregar a imagem em: {image_file}")

    if verbose:
        print("[bingo_ocr] Localizando grade 5x5 na imagem...", file=sys.stderr)

    grid_img = crop_bingo_grid(full_img)

    if verbose:
        print("[bingo_ocr] Grade localizada. Executando OCR célula por célula...", file=sys.stderr)

    if reader is None:
        reader = get_reader()

    bingo_card = build_bingo_card(reader, grid_img, max_value=99)

    if verbose:
        print("\n--- Cartela de Bingo Estruturada (Linhas) ---", file=sys.stderr)
        for row in bingo_card:
            print(row, file=sys.stderr)

    return bingo_card

# --------------------------------------------------------
# Função principal (linha de comando)
# --------------------------------------------------------
def main():
    # Agora o script recebe 1 OU MAIS caminhos de imagem
    if len(sys.argv) < 2:
        print("Uso: python bingo_ocr.py CAMINHO_DA_IMAGEM [OUTRAS_IMAGENS...]")
        return

    reader = get_reader()  # carrega o modelo uma vez

    for image_file in sys.argv[1:]:
        print("\n==============================")
        print(f"Processando: {image_file}")
        print("==============================")
        process_bingo_image(image_file, reader=reader, verbose=True)

# # --------------------------------------------------------
# # Função principal
# # --------------------------------------------------------
# def main():
#     # Agora o script recebe o caminho da imagem como argumento
#     if len(sys.argv) < 2:
#         print("Uso: python bingo_ocr.py CAMINHO_DA_IMAGEM")
#         return

#     image_file = os.path.abspath(sys.argv[1])
#     print(f"Imagem recebida: {image_file}")

#     full_img = cv2.imread(image_file)
#     if full_img is None:
#         raise FileNotFoundError(f"Não foi possível carregar a imagem em: {image_file}")

#     # Localiza e recorta somente a grade numérica 5x5
#     print("Localizando grade 5x5 na imagem...")
#     grid_img = crop_bingo_grid(full_img)
#     print("Grade localizada. Executando OCR célula por célula...")

#     # Reader configurado para CPU
#     reader = easyocr.Reader(['pt', 'en'], gpu=False)

#     bingo_card = build_bingo_card(reader, grid_img, max_value=99)

#     print("\n--- Cartela de Bingo Estruturada (Linhas) ---")
#     for row in bingo_card:
#         print(row)

#     # Verifica se está 5x5
#     if bingo_card and len(bingo_card) == 5 and all(len(r) == 5 for r in bingo_card):
#         print("\n--- Cartela de Bingo Estruturada (Colunas B, I, N, G, O) ---")
#         header = ['B', 'I', 'N', 'G', 'O']
#         print(header)

#         for i in range(5):
#             col = [bingo_card[r][i] for r in range(5)]
#             print(col)
#     else:
#         print("\nNão foi possível estruturar a cartela em 5x5 de forma confiável.")

if __name__ == "__main__":
    main()
