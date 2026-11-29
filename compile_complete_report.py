import os
import sys
import docx
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import qn, nsdecls
import win32com.client

from report_part1 import build_part1
from report_part2 import build_part2
from report_part3 import build_part3
from report_part4 import build_part4_appendices

print("Starting master compilation of 55+ page project report...")

os.makedirs('project report', exist_ok=True)
docx_path = os.path.abspath('project report/report.docx')
pdf_path = os.path.abspath('project report/report.pdf')

doc = Document()

# Default section setup (Section 1: Cover & Certificate)
sec1 = doc.sections[0]
sec1.page_width = Inches(8.27)
sec1.page_height = Inches(11.69)
sec1.top_margin = Inches(1.0)
sec1.bottom_margin = Inches(1.0)
sec1.left_margin = Inches(1.5)
sec1.right_margin = Inches(1.0)

# Style configuration
style_normal = doc.styles['Normal']
style_normal.font.name = 'Times New Roman'
style_normal.font.size = Pt(12)
style_normal.font.color.rgb = RGBColor(0, 0, 0)
style_normal.paragraph_format.line_spacing = 1.5
style_normal.paragraph_format.space_after = Pt(6)

def add_chap_title(text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(text.upper())
    run.font.name = 'Times New Roman'
    run.font.size = Pt(16)
    run.font.bold = True
    p.paragraph_format.space_before = Pt(18)
    p.paragraph_format.space_after = Pt(14)
    p.paragraph_format.keep_with_next = True
    return p

def add_sec_title(text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    run = p.add_run(text)
    run.font.name = 'Times New Roman'
    run.font.size = Pt(12)
    run.font.bold = True
    p.paragraph_format.space_before = Pt(14)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.keep_with_next = True
    return p

def add_subsec_title(text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    run = p.add_run(text)
    run.font.name = 'Times New Roman'
    run.font.size = Pt(12)
    run.font.bold = True
    run.font.italic = True
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    return p

def add_body_p(text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    run = p.add_run(text)
    run.font.name = 'Times New Roman'
    run.font.size = Pt(12)
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_after = Pt(6)
    return p

def add_bullet_p(text, bold_prefix=""):
    p = doc.add_paragraph(style='List Bullet')
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    if bold_prefix:
        r_bold = p.add_run(bold_prefix + " ")
        r_bold.font.name = 'Times New Roman'
        r_bold.font.size = Pt(12)
        r_bold.font.bold = True
    r_text = p.add_run(text)
    r_text.font.name = 'Times New Roman'
    r_text.font.size = Pt(12)
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_after = Pt(4)
    return p

def add_code_p(code_text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    run = p.add_run(code_text)
    run.font.name = 'Courier New'
    run.font.size = Pt(9.5)
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.left_indent = Inches(0.3)
    return p

def add_fig_image(img_path, caption_text, width_in=5.5):
    if os.path.exists(img_path):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(8)
        p.paragraph_format.space_after = Pt(2)
        run = p.add_run()
        run.add_picture(img_path, width=Inches(width_in))
    
    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run_cap = p_cap.add_run(caption_text)
    run_cap.font.name = 'Times New Roman'
    run_cap.font.size = Pt(10)
    run_cap.font.italic = True
    p_cap.paragraph_format.space_before = Pt(2)
    p_cap.paragraph_format.space_after = Pt(10)

def set_cell_background(cell, fill_hex):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    tcPr.append(shd)

def set_cell_margins(cell, top=100, bottom=100, left=150, right=150):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement('w:tcMar')
    for m, val in [('top', top), ('bottom', bottom), ('left', left), ('right', right)]:
        node = OxmlElement(f'w:{m}')
        node.set(qn('w:w'), str(val))
        node.set(qn('w:type'), 'dxa')
        tcMar.append(node)
    tcPr.append(tcMar)

helpers = {
    'add_chap_title': add_chap_title,
    'add_sec_title': add_sec_title,
    'add_subsec_title': add_subsec_title,
    'add_body_p': add_body_p,
    'add_bullet_p': add_bullet_p,
    'add_code_p': add_code_p,
    'add_fig_image': add_fig_image,
    'set_cell_background': set_cell_background,
    'set_cell_margins': set_cell_margins
}

print("Building Part 1 (Cover, Certificate, Prelim, Chapter 1)...")
build_part1(doc, helpers)

print("Building Part 2 (Chapter 2 & Chapter 3)...")
build_part2(doc, helpers)

print("Building Part 3 (Chapter 4, Chapter 5, Chapter 6, References)...")
build_part3(doc, helpers)

print("Building Part 4 (Extended Appendices A, B, C)...")
build_part4_appendices(doc, helpers)

print(f"Saving initial Word document to {docx_path}...")
doc.save(docx_path)

print("Opening Word application via COM automation...")
word = win32com.client.Dispatch('Word.Application')
word.Visible = False

doc_word = word.Documents.Open(docx_path)

# Update fields (TOC, page numbers)
print("Updating Table of Contents and page fields...")
doc_word.Fields.Update()

# Save updated DOCX and export PDF
doc_word.Save()
doc_word.SaveAs(pdf_path, FileFormat=17) # 17 = wdFormatPDF

page_count = doc_word.ComputeStatistics(2) # 2 = wdStatisticPages
print(f"Compilation Complete!")
print(f"Output DOCX: {docx_path}")
print(f"Output PDF:  {pdf_path}")
print(f"Total Pages Generated: {page_count}")

doc_word.Close()
word.Quit()
