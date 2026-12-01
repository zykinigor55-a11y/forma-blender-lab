#!/usr/bin/env python3
"""Official MBB public Yandex Disk: inventory and private local download.
Python 3 standard library only. Never republishes original files."""
import argparse, hashlib, json, pathlib, urllib.parse, urllib.request, time, concurrent.futures
KEY="https://disk.yandex.ru/d/k2fNT2vhxlxVeg"
API="https://cloud-api.yandex.net/v1/disk/public/resources"
p=argparse.ArgumentParser()
p.add_argument("--output",default="MBB-originals")
p.add_argument("--inventory-only",action="store_true")
p.add_argument("--workers",type=int,default=3)
a=p.parse_args()
root=pathlib.Path(a.output).resolve(); root.mkdir(parents=True,exist_ok=True)
def api(endpoint="",**kw):
    url=API+endpoint+"?"+urllib.parse.urlencode({"public_key":KEY,**kw})
    for n in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url,headers={"User-Agent":"FORMA MBB inventory/1.0"}),timeout=45) as r:return json.load(r)
        except Exception:
            if n==2:raise
            time.sleep(2**n)
def scan(path=None):
    offset=0
    while True:
        kw={"limit":100,"offset":offset}
        if path:kw["path"]=path
        doc=api(**kw); embedded=doc.get("_embedded",{}); entries=embedded.get("items",[])
        for x in entries:
            if x["type"]=="dir":yield from scan(x["path"])
            elif x["type"]=="file":
                yield {k:x.get(k) for k in ("name","path","size","md5","sha256","mime_type","modified")}
        offset+=len(entries)
        if not entries or offset>=embedded.get("total",offset):break
files=list(scan())
if not files:raise RuntimeError("No files returned from official folder")
for x in files:
    x["manufacturer"]="Мебель братьев Баженовых";x["source"]=KEY;x["redistribution"]="not verified"
    x["status"]="listed"
def save_manifest():
    (root/"manifest.json").write_text(json.dumps({"manufacturer":"Мебель братьев Баженовых","official_website":"https://mbb.ru/","source":KEY,"count":len(files),"bytes":sum(x.get("size") or 0 for x in files),"files":files},ensure_ascii=False,indent=2),encoding="utf-8")
save_manifest()
print("MBB inventory",len(files),"files",sum(x.get("size") or 0 for x in files),"bytes",flush=True)
if a.inventory_only:raise SystemExit(0)
def download(x):
    try:
        rel=x["path"].split(":/",1)[-1].lstrip("/")
        dest=(root/"files"/rel).resolve()
        if root not in dest.parents:raise ValueError("Unsafe path")
        dest.parent.mkdir(parents=True,exist_ok=True)
        expected=x.get("size")
        def checksum(file):
            h=hashlib.sha256();m=hashlib.md5()
            with file.open("rb") as r:
                for b in iter(lambda:r.read(1024*1024),b""):h.update(b);m.update(b)
            if x.get("sha256") and x["sha256"].lower()!=h.hexdigest():raise ValueError("SHA256 mismatch")
            if x.get("md5") and x["md5"].lower()!=m.hexdigest():raise ValueError("MD5 mismatch")
            return h.hexdigest()
        if dest.exists() and dest.stat().st_size==expected:
            try:
                x.update(status="downloaded",local_sha256=checksum(dest));return
            except ValueError:pass
        temp=dest.with_name(dest.name+".part")
        for attempt in range(3):
            try:
                link=api("/download",path=x["path"])["href"]
                with urllib.request.urlopen(link,timeout=120) as r,temp.open("wb") as out:
                    for b in iter(lambda:r.read(1024*1024),b""):out.write(b)
                if expected is not None and temp.stat().st_size!=expected:raise ValueError("size mismatch")
                digest=checksum(temp);temp.replace(dest);x.update(status="downloaded",local_sha256=digest);break
            except Exception:
                if attempt==2:raise
                time.sleep(2**attempt)
    except Exception as e:x.update(status="failed",error=str(e))
    print(x["status"],x["path"],flush=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=max(1,min(4,a.workers))) as pool:list(pool.map(download,files))
save_manifest()
if any(x["status"]!="downloaded" for x in files):raise SystemExit(1)
