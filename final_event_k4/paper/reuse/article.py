"""Route links into the supplement to the companion PDF and retain citation numbers."""
from pathlib import Path
import re
import shutil
import argparse


def build(folder,stem):
    lines=(folder/(stem+'.aux')).read_text().splitlines()
    mark=[i for i,line in enumerate(lines) if line.startswith(r'\newlabel{app:bounds}')]
    assert len(mark)==1
    links=[]
    pages=[]
    for line in lines[mark[0]:]:
        if not line.startswith(r'\newlabel{') or '@cref}' in line:continue
        # Hyperref fields are number, page, caption, destination and filename.
        start=re.match(r'\\newlabel\{([^{}]+)\}\{\{([^{}]+)\}\{(\d+)\}',line)
        dest=re.search(r'\}\{([^{}]+)\}\{\}\}$',line)
        assert start and dest, line
        key,number,page=start.groups()
        pages.append(int(page))
        # The article uses \ref and \pageref only. Leave out expanded captions.
        links.append(r'\newlabel{'+key+'}{{'+number+'}{'+page+'}{}{'+dest[1]+'}{reuse.pdf}}')
    assert len(links)>30 and min(pages)>1
    (folder/'article-links.tex').write_text('\n'.join(links)+'\n')
    shutil.copyfile(folder/(stem+'.bbl'),folder/'article.bbl')
    print('Linked',len(links),'supplement labels. First',min(pages)-1,'pages shared.')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('build',nargs='?',type=Path,default=Path('build'))
    parser.add_argument('stem',nargs='?',default='reuse')
    args=parser.parse_args()
    build(args.build,args.stem)
