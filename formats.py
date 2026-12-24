from io import BytesIO
from xml.sax.saxutils import escape
from markdown_it import MarkdownIt


def blocks(md):
    tokens = MarkdownIt().enable("table").parse(md)
    table = None
    for i,t in enumerate(tokens):
        if t.type == "table_open":
            table = []
        elif t.type == "tr_open":
            table.append([])
        elif t.type == "table_close":
            yield "table",table
            table = None
        elif t.type == "inline":
            value = "".join(x.content or " " for x in t.children if x.type in
                            ("text","code_inline","softbreak","hardbreak"))
            if table is not None:
                table[-1].append(value)
            elif value:
                yield tokens[i-1].tag,value
        elif t.type in ("code_block","fence"):
            yield "p", t.content


def render(md,fmt):
    if fmt == "md":
        return md.encode()
    out = BytesIO()
    if fmt == "docx":
        from docx import Document
        doc = Document()
        for tag,val in blocks(md):
            if tag == "table":
                table = doc.add_table(rows=len(val),cols=len(val[0]))
                table.style = "Table Grid"
                for row, values in zip(table.rows,val):
                    for cell,text in zip(row.cells,values):
                        cell.text = text
            elif tag.startswith("h") and tag[1:].isdigit():
                doc.add_heading(val,int(tag[1:])-1)
            else:
                doc.add_paragraph(val)
        doc.save(out)
    else:
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Table, Spacer
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.lib import colors
        styles = getSampleStyleSheet()
        doc = SimpleDocTemplate(out,title="PaperLens report",invariant=1)
        story = []
        for tag,val in blocks(md):
            if tag == "table":
                cells = [[Paragraph(escape(s),styles["BodyText"]) for s in row] for row in val]
                story.append(Table(cells,colWidths=[(doc.width-12)/len(val[0])]*len(val[0]),
                                   repeatRows=1,splitInRow=1,style=[
                    ("BACKGROUND",(0,0),(-1,0),colors.HexColor("#dbeee7")),
                    ("GRID",(0,0),(-1,-1),.4,colors.lightgrey)]))
            else:
                style = {"h1":"Title","h2":"Heading2","h3":"Heading3"}.get(tag,"BodyText")
                story.append(Paragraph(escape(val),styles[style]))
            story.append(Spacer(1,7))
        doc.build(story)
    return out.getvalue()
