"""
Gera 2 PDFs a partir de 3 PDFs de entrada:
  1) saida_vertical.pdf : as 3 empilhadas (uma acima da outra)
  2) saida_grade.pdf    : as 2 primeiras lado a lado + a 3ª embaixo, centralizada

Uso:  python empilhar_pdfs.py
Requer: pip install pymupdf
"""
import fitz  # PyMuPDF

# ====== EDITE AQUI ======
ENTRADAS = ["artigo_modelo_marmousi_velocidade.pdf", "artigo_modelo_marmousi_densidade.pdf", "artigo_modelo_marmousi_impedancia.pdf"]
SAIDA_VERTICAL = "saida_vertical.pdf"
SAIDA_GRADE = "saida_grade.pdf"
# ========================

docs = [fitz.open(n) for n in ENTRADAS]
r = [d[0].rect for d in docs]  # tamanho da 1ª página de cada um


def cola(pag, i, x, y):
    """Cola o PDF i com canto superior esquerdo em (x, y)."""
    pag.show_pdf_page(fitz.Rect(x, y, x + r[i].width, y + r[i].height), docs[i], 0)


# ---------- 1) vertical: uma abaixo da outra, centralizadas ----------
larg = max(t.width for t in r)
alt = sum(t.height for t in r)
out = fitz.open()
pag = out.new_page(width=larg, height=alt)
y = 0
for i in range(3):
    cola(pag, i, (larg - r[i].width) / 2, y)
    y += r[i].height
out.save(SAIDA_VERTICAL)

# ---------- 2) grade: [1][2] em cima, [3] centralizada embaixo ----------
larg_topo = r[0].width + r[1].width
alt_topo = max(r[0].height, r[1].height)
larg = max(larg_topo, r[2].width)
alt = alt_topo + r[2].height
out = fitz.open()
pag = out.new_page(width=larg, height=alt)

x0 = (larg - larg_topo) / 2  # centraliza o par de cima
cola(pag, 0, x0, (alt_topo - r[0].height) / 2)
cola(pag, 1, x0 + r[0].width, (alt_topo - r[1].height) / 2)
cola(pag, 2, (larg - r[2].width) / 2, alt_topo)
out.save(SAIDA_GRADE)

print(f"Pronto: {SAIDA_VERTICAL} e {SAIDA_GRADE}")