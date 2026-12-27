"""Generate a self-contained SVG comparing measured quality by language route."""
from html import escape


def render_svg(result: dict) -> str:
    width, height = 1040, 530
    palette = {"bm25": "#61a5ff", "concept_bm25": "#55d6aa"}
    names = {"bm25": "Plain BM25", "concept_bm25": "Concept BM25"}
    routes = ("en->en", "ar->ar", "en->ar", "ar->en")
    graphics = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-label="Retrieval Recall at 5 comparison by language route">',
                '<rect width="1040" height="530" rx="20" fill="#102039"/>',
                '<text x="40" y="48" font-size="15" fill="#75e2b3" letter-spacing="2">BILINGUAL RAG EVALUATION LAB</text>',
                '<text x="40" y="91" font-size="30" font-weight="700" fill="#f7faff">Recall@5 across language routes</text>',
                '<text x="40" y="122" font-size="14" fill="#b7c9dd">40 answerable pairs per route · 80 synthetic passages · CPU-only lexical comparison</text>']
    for i, (key, color) in enumerate(palette.items()):
        graphics.append(f'<rect x="{40 + 240*i}" y="148" width="14" height="14" rx="3" fill="{color}"/>')
        graphics.append(f'<text x="{62 + 240*i}" y="160" font-size="14" fill="#e6effc">{names[key]}</text>')
    chart_x, chart_width = 198, 710
    for i, route in enumerate(routes):
        y = 205 + 69*i
        graphics.append(f'<text x="40" y="{y+19}" font-size="17" font-weight="600" fill="#f7faff">{escape(route.replace("->", " → "))}</text>')
        for j, (key, color) in enumerate(palette.items()):
            value = result["models"][key]["by_route"][route]["recall_at_5"]
            v = float(value or 0)
            yy = y+24*j
            graphics.append(f'<rect x="{chart_x}" y="{yy}" width="{chart_width}" height="17" rx="4" fill="#283e5c"/>')
            if v:
                graphics.append(f'<rect x="{chart_x}" y="{yy}" width="{chart_width*v:.1f}" height="17" rx="4" fill="{color}"/>')
            graphics.append(f'<text x="{chart_x+chart_width+12}" y="{yy+14}" font-size="14" font-weight="600" fill="#f4f8ff">{v:.1%}</text>')
    graphics.append('<text x="40" y="508" font-size="13" fill="#b7c9dd">Hand-authored domain concept dictionary; not a neural embedding model. Results are not a claim of generalization.</text>')
    graphics.append('</svg>')
    return '\n'.join(graphics) + '\n'
