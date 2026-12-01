import pathlib, json, urllib.request, hashlib, struct, concurrent.futures, time
root=pathlib.Path("textile-output");root.mkdir(exist_ok=True)
items=json.loads(pathlib.Path("textile/catalog-candidates.json").read_text())
def parse_glb(data):
    if len(data)<20 or data[:4]!=b"glTF":raise ValueError("Not GLB")
    magic,version,total=struct.unpack_from("<4sII",data)
    if version!=2 or total!=len(data):raise ValueError("Invalid GLB length/version")
    size,kind=struct.unpack_from("<II",data,12)
    if kind!=0x4e4f534a or 20+size>len(data):raise ValueError("Invalid GLB JSON")
    doc=json.loads(data[20:20+size])
    tris=0
    for mesh in doc.get("meshes",[]):
        for p in mesh["primitives"]:
            if p.get("mode",4)==4:
                a=p.get("indices",p["attributes"]["POSITION"])
                tris+=doc["accessors"][a]["count"]//3
    if not tris:raise ValueError("No triangle meshes")
    return doc,tris
def get(item):
    r=dict(item)
    try:
        req=urllib.request.Request(item["url"],headers={"User-Agent":"FORMA-Visual-AssetLab/1.0"})
        with urllib.request.urlopen(req,timeout=45) as response:data=response.read(80_000_001)
        if len(data)>80_000_000:raise ValueError("Asset exceeds 80MB")
        doc,tris=parse_glb(data)
        dest=root/"originals"/item["category"]/(item["id"]+".glb");dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(data)
        r.update(status="downloaded_unreviewed",file=str(dest.relative_to(root)),bytes=len(data),triangles=tris,sha256=hashlib.sha256(data).hexdigest(),required_extensions=doc.get("extensionsRequired",[]),mesh_count=len(doc.get("meshes",[])),embedded_credit=doc.get("asset",{}).get("copyright",""))
    except Exception as e:r.update(status="download_failed",error=str(e))
    print(r["id"],r["status"],r.get("triangles",r.get("error")),flush=True)
    return r
with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:results=list(pool.map(get,items))
(root/"catalog.json").write_text(json.dumps(results,ensure_ascii=False,indent=2))
(root/"CREDITS.txt").write_text("\n".join(f'{r["name"]} — {r["author"]} — {r["source"]} — {r["license"]} ({r["license_url"]}) — unmodified original' for r in results if r["status"]=="downloaded_unreviewed"))
print("TEXTILE_DOWNLOAD_SUMMARY",sum(r["status"]=="downloaded_unreviewed" for r in results),"/",len(results))
if not any(r["status"]=="downloaded_unreviewed" for r in results):raise SystemExit("No models downloaded")
