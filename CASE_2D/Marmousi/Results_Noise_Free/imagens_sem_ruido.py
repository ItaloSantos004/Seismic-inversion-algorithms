"""
Junta 6 PDFs em um único PDF, em grade de 2 colunas x 3 linhas:
    [1] [2]
    [3] [4]
    [5] [6]

Uso:  python empilhar_pdfs.py
Requer: pip install pymupdf
"""
import fitz  # PyMuPDF

# ====== EDITE AQUI ======
ENTRADAS = [
    "artigo_marmousi_velocidade_sem_ruido.pdf", "artigo_erro_marmousi_velocidade_sem_ruido.pdf",
    "artigo_marmousi_densidade_sem_ruido.pdf", "artigo_erro_marmousi_densidade_sem_ruido.pdf",
    "artigo_marmousi_impedancia_sem_ruido.pdf", "artigo_erro_marmousi_impedancia_sem_ruido.pdf"
]
SAIDA = "saida_grade_2x3.pdf"
# ========================

docs = [fitz.open(n) for n in ENTRADAS]
r = [d[0].rect for d in docs]  # tamanho da 1ª página de cada um

# linhas de 2 em 2: (0,1), (2,3), (4,5)
linhas = [(i, i + 1) for i in range(0, len(docs), 2)]
larg_l = [r[a].width + r[b].width for a, b in linhas]
alt_l = [max(r[a].height, r[b].height) for a, b in linhas]

larg = max(larg_l)
alt = sum(alt_l)

out = fitz.open()
pag = out.new_page(width=larg, height=alt)

y = 0
for (a, b), lw, lh in zip(linhas, larg_l, alt_l):
    x = (larg - lw) / 2  # centraliza a linha
    for i in (a, b):
        ret = fitz.Rect(x, y + (lh - r[i].height) / 2,
                        x + r[i].width, y + (lh - r[i].height) / 2 + r[i].height)
        pag.show_pdf_page(ret, docs[i], 0)
        x += r[i].width
    y += lh

out.save(SAIDA)
print(f"Pronto: {SAIDA}")