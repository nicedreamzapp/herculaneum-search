import sys, re, urllib.request, urllib.parse
S="https://vesuvius-challenge-open-data.s3.amazonaws.com"
def ls(prefix, delim=None):
    tok=None; out=[]; pre=[]
    while True:
        q={"list-type":"2","prefix":prefix,"max-keys":"1000"}
        if delim: q["delimiter"]=delim
        if tok: q["continuation-token"]=tok
        x=urllib.request.urlopen(S+"/?"+urllib.parse.urlencode(q),timeout=60).read().decode()
        out+= [(k,int(s)) for k,s in re.findall(r"<Key>([^<]*)</Key>.*?<Size>(\d+)</Size>",x)]
        pre+= re.findall(r"<CommonPrefixes><Prefix>([^<]*)</Prefix>",x)
        m=re.search(r"<NextContinuationToken>([^<]*)<",x)
        if not m: return out,pre
        tok=m.group(1)
if __name__=="__main__":
    keys,pre=ls(sys.argv[1], sys.argv[2] if len(sys.argv)>2 else None)
    for p in pre: print("DIR",p)
    for k,s in keys: print(s,k)
