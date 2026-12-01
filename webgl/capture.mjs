import { chromium } from 'playwright';
import { createServer } from 'node:http';
import { readFile, mkdir } from 'node:fs/promises';
import { resolve, extname, sep, join } from 'node:path';
const root=resolve(process.argv[2]||'output/chairs-webgl-v01');
const types={'.html':'text/html; charset=utf-8','.js':'text/javascript; charset=utf-8','.json':'application/json','.glb':'model/gltf-binary','.png':'image/png','.jpg':'image/jpeg'};
const server=createServer(async(req,res)=>{try{const u=new URL(req.url,'http://localhost');const path=resolve(root,'.'+decodeURIComponent(u.pathname==='/'?'/index.html':u.pathname));if(!path.startsWith(root+sep))throw Error('Invalid path');const body=await readFile(path);res.writeHead(200,{'Content-Type':types[extname(path)]||'application/octet-stream','Cache-Control':'no-store'});res.end(body)}catch(e){res.writeHead(404);res.end('Not found')}});
await new Promise(r=>server.listen(0,'127.0.0.1',r));let browser;
try{
 const base='http://127.0.0.1:'+server.address().port;
 browser=await chromium.launch({headless:true,args:['--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-dev-shm-usage']});
 const page=await browser.newPage({viewport:{width:800,height:800},deviceScaleFactor:1});page.on('pageerror',e=>console.error('PAGE',e.message));page.on('console',m=>{if(m.type()==='error')console.error(m.text())});
 const catalog=JSON.parse(await readFile(join(root,'catalog.json'),'utf8'));await mkdir(join(root,'renders'),{recursive:true});
 await page.goto(base+'/?capture=1',{waitUntil:'load'});await page.waitForFunction(()=>window.formaReady||window.formaError,{},{timeout:120000});
 if(await page.evaluate(()=>window.formaError))throw Error(await page.evaluate(()=>window.formaError));
 for(const model of catalog){
  await page.evaluate(id=>window.forma.pick(id),model.id);
  for(const view of ['perspective','front','side','rear','detail']){
   await page.evaluate(v=>{window.forma.view(v);window.forma.render()},view);
   await page.screenshot({path:join(root,'renders',model.id+'_'+view+'.png'),timeout:60000});
  }
  console.log('WEBGL RENDERED',model.id,await page.evaluate(()=>window.forma.stats()));
 }
}finally{await browser?.close();server.close()}
