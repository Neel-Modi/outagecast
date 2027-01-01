"""Check every DOI (Crossref) and arXiv id (arXiv API) in a .bib file: title similarity, year, first author.

usage: python code/v2/reports/check_bib.py references/refs_v2.bib references/bibcheck_YYYY-MM-DD.json
Final pass D2, 2026-10-29. Titles with similarity below 0.85 and year differences are listed for a person to read
(Crossref often stores the title without its subtitle, and arXiv years can precede the conference year).
"""
import re, json, sys, time, urllib.request, urllib.parse, difflib, xml.etree.ElementTree as ET
b=open(sys.argv[1]).read()
ents=re.findall(r'@(\w+)\{([^,]+),(.*?)\n\}',b,re.S)
def field(body,name):
    m=re.search(name+r'\s*=\s*\{(.*?)\}\s*,?\s*\n',body,re.S|re.I)
    return re.sub(r'[{}\\]','',m.group(1)).strip() if m else None
def get(url):
    req=urllib.request.Request(url,headers={'User-Agent':'DS340W-bibcheck'})
    with urllib.request.urlopen(req,timeout=30) as r: return r.read()
def sim(a,b): return difflib.SequenceMatcher(None,a.lower(),b.lower()).ratio()
out=[]
for typ,key,body in ents:
    title=field(body,'title') or ''
    year=field(body,'year')
    doi=re.search(r'doi\s*=\s*\{([^}]*)\}',body,re.I)
    arx=re.search(r'arxiv(?:\.org/abs/|:)\s*([0-9]{4}\.[0-9]{4,5})',body,re.I)
    rec={'key':key,'title':title,'year':year}
    try:
        if doi:
            d=doi.group(1)
            j=json.loads(get('https://api.crossref.org/works/'+urllib.parse.quote(d)))['message']
            t=(j.get('title') or [''])[0]
            y=(j.get('issued',{}).get('date-parts') or [[None]])[0][0]
            fa=(j.get('author') or [{}])[0].get('family')
            rec.update(src='crossref',id=d,found_title=t,found_year=y,first_author=fa,sim=round(sim(title,t),2))
        elif arx:
            a=arx.group(1)
            x=get('https://export.arxiv.org/api/query?id_list='+a).decode()
            root=ET.fromstring(x); ns={'a':'http://www.w3.org/2005/Atom'}
            e=root.find('a:entry',ns)
            t=' '.join(e.find('a:title',ns).text.split()) if e is not None and e.find('a:title',ns) is not None else ''
            pub=e.find('a:published',ns).text[:4] if e is not None and e.find('a:published',ns) is not None else None
            au=e.find('a:author/a:name',ns).text if e is not None and e.find('a:author/a:name',ns) is not None else None
            rec.update(src='arxiv',id=a,found_title=t,found_year=pub,first_author=au,sim=round(sim(title,t),2))
            time.sleep(1)
        else:
            rec.update(src='none')
    except Exception as ex:
        rec.update(src='error',err=str(ex)[:120])
    out.append(rec)
    print(json.dumps(rec)[:400]); sys.stdout.flush()
json.dump(out,open(sys.argv[2],'w'),indent=1)
