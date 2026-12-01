import json, pathlib, urllib.request, urllib.parse, hashlib
root=pathlib.Path("source");root.mkdir(exist_ok=True)
def get(url):
    req=urllib.request.Request(url,headers={"User-Agent":"FORMA-Visual-AssetLab/1.0"})
    with urllib.request.urlopen(req,timeout=60) as r:return r.read()
meta=json.loads(get("https://api.polyhaven.com/files/throw_pillows_01"))
(root/"polyhaven_files.json").write_text(json.dumps(meta,indent=2))
def walk(obj):
    if isinstance(obj,dict):
        if "url" in obj:yield obj
        for v in obj.values():yield from walk(v)
    elif isinstance(obj,list):
        for v in obj:yield from walk(v)
links=[x for x in walk(meta) if urllib.parse.urlparse(x["url"]).path.lower().endswith(".gltf")]
if not links:raise RuntimeError("No official glTF download found")
links.sort(key=lambda x:("1k" not in x["url"].lower(),x.get("size",999999999)))
info=links[0];url=info["url"];data=get(url)
if info.get("md5") and hashlib.md5(data).hexdigest()!=info["md5"]:raise RuntimeError("GLTF checksum mismatch")
doc=json.loads(data);(root/"throw_pillows.gltf").write_bytes(data)
requires=info.get("include",{})
# Official API may provide explicit URL for relative files, otherwise resolve from glTF URL.
for entry in doc.get("buffers",[])+doc.get("images",[]):
    uri=entry.get("uri","")
    if not uri or uri.startswith("data:"):continue
    dest=(root/urllib.parse.unquote(uri)).resolve()
    if root.resolve() not in dest.parents:raise RuntimeError("Unsafe asset URI")
    item=requires.get(uri,{}) if isinstance(requires,dict) else {}
    depurl=item.get("url") if isinstance(item,dict) else None
    depurl=depurl or urllib.parse.urljoin(url,uri)
    dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(get(depurl))
(root/"folded_wool_throw.glb").write_bytes(get("https://tevy.dev/models/folded-wool-throw/v1/lod1.glb"))
assert (root/"folded_wool_throw.glb").read_bytes()[:4]==b"glTF"
print("Downloaded official Poly Haven glTF and CC0 Tevy throw",url)
