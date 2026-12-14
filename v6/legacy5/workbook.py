"""Minimal values-only reader for the two fixed XLSX files from OSF and Zenodo."""
from xml.etree import ElementTree as ET
from pathlib import Path
import re,zipfile,hashlib

def read(path):
    def col(a):
        i=0
        for x in re.match('[A-Z]+',a)[0]:i=26*i+ord(x)-64
        return i-1
    with zipfile.ZipFile(path) as f:
        ss=[''.join(t.text or '' for t in a.findall('./{*}t')+a.findall('./{*}r/{*}t')) for a in ET.fromstring(f.read('xl/sharedStrings.xml'))]
        ns=[a.attrib['name'] for a in ET.fromstring(f.read('xl/workbook.xml')).findall('.//{*}sheet')]
        result={}
        for i,name in enumerate(ns,1):
            rs=[]
            for row in ET.fromstring(f.read(f'xl/worksheets/sheet{i}.xml')).findall('.//{*}row'):
                out={}
                for c in row.findall('{*}c'):
                    v=c.findtext('{*}v')
                    if v is None:continue
                    if c.get('t')=='s':v=ss[int(v)]
                    out[col(c.get('r'))]=v.strip()
                if out:rs.append(out)
            result[name]=rs
    return result

from collections import Counter
import unicodedata
def norm(key):
    return unicodedata.normalize('NFC',key.strip()).upper()
def index(rs):
    counts=Counter(norm(r[0]) for r in rs[1:])
    return {norm(r[0]):r for r in rs[1:] if counts[norm(r[0])]==1}

def getdata(d):
    names=['Target descriptives.xlsx','Dataset_physical-fitness.xlsx']
    for name,sha in zip(names,['4c2ee80f83a4b7bb33a76649db17c3937c7858712cf5f44a4447920fa123560b','d5407655c7b9ecf46654a0efba3216c80dea65a1ce70d02636df4325c207cb75']):
        if hashlib.sha256((d/name).read_bytes()).hexdigest()!=sha:raise ValueError('Source hash mismatch')
    v=index(read(d/names[0])['List1'])
    m=read(d/names[1])
    s,a,b=[index(m[k]) for k in ('Survey','Anthropometry','Body composition')]
    def val(r,i):
        try:return float(r[i])
        except (ValueError,KeyError):return float('nan')
    data={}
    for k in v:
        S,A,B=[t.get(k,{}) for t in [s,a,b]]
        data[k]=dict(age=val(S,1),female={'woman':1,'man':0}.get(S.get(2),float('nan')),
            h=val(A,1),w=val(B,4),waist=val(A,4),hip=val(A,5),fat=val(B,5),fatkg=val(B,6),
            thigh=val(A,6),arm=val(A,10),calf=val(A,8),chest=val(A,3))
    return data
