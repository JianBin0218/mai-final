"""Optional PyMuPDF check of both editions, their destinations, and the A0 board."""
import collections
import os
from pathlib import Path

import pymupdf as pdf


BASE = Path(__file__).resolve().parent


def inspect(doc, full, article):
    names = doc.resolve_names()
    destinations = full.resolve_names()
    title = doc.metadata['title']
    author = doc.metadata['author']
    assert (title, author) == (full.metadata['title'], full.metadata['author'])
    first = ' '.join(doc[0].get_text().split())
    assert title and title in first and author and author in first
    for xref in {v[0] for page in doc for v in page.get_fonts()}:
        assert xref and doc.extract_font(xref)[-1], (doc.name, xref)
    for _, label, page in doc.get_toc():
        assert label and 1 <= page <= len(doc), (label, page)
    counts = collections.Counter()
    for page in doc:
        text = page.get_text()
        assert len(text) > 100 and '??' not in text and '\ufffd' not in text, (doc.name,page.number+1)
        assert all(page.rect.contains(pdf.Rect(w[:4])) for w in page.get_text('words'))
        for link in page.get_links():
            assert page.rect.intersects(link['from'])
            if link['kind'] == pdf.LINK_NAMED:
                assert 0 <= names[link['nameddest']]['page'] < len(doc)
                counts['local'] += 1
            elif link['kind'] == pdf.LINK_GOTO:
                assert 0 <= link['page'] < len(doc)
                counts['local'] += 1
            elif link['kind'] == pdf.LINK_URI:
                assert link['uri'].startswith('https://')
                counts['web'] += 1
            else:
                obj = doc.xref_object(link['xref'])
                assert doc is article and '/S /GoToR' in obj and '/F (reuse.pdf)' in obj, obj
                target = obj.split('/D (',1)[1].split(')',1)[0]
                assert len(article) <= destinations[target]['page'] < len(full), target
                counts['supplement'] += 1
    print(Path(doc.name).name, len(doc), 'pages, link counts', dict(counts))
    return counts


def main():
    assert __debug__ and os.sched_getaffinity(0) <= set(range(4))
    with pdf.open(BASE/'reuse.pdf') as full, pdf.open(BASE/'article.pdf') as article, pdf.open(BASE/'poster.pdf') as poster:
        assert len(full) > len(article) > 8 and len(poster) == 1
        assert full.get_toc()[:len(article.get_toc())] == article.get_toc()
        assert article.get_toc()[-1][1:] == ['Discussion',8]
        assert 'References' in article[8].get_text()
        assert len(full[len(article)].get_links()) >= 60
        for m, mm in zip((poster[0].rect.width, poster[0].rect.height), (841,1189)):
            assert abs(m*25.4/72-mm) < .1
        assert inspect(full, full, article)['local'] > 80
        assert inspect(article, full, article)['supplement'] > 0
        inspect(poster, full, article)
        for i in range(len(article)):
            short, long = article[i], full[i]
            assert short.get_text() == long.get_text(), i+1
            assert short.get_pixmap(dpi=108).digest == long.get_pixmap(dpi=108).digest, i+1
        print('All shared pages match in text and rendered pixels. All internal and companion PDF links resolve.')


if __name__ == '__main__':
    main()
