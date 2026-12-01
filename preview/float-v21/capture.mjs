import { chromium } from 'playwright';
import { createServer } from 'node:http';
import { createReadStream } from 'node:fs';
import { stat,mkdir,writeFile } from 'node:fs/promises';
import path from 'node:path';
const cwd=process.cwd();
const server=createServer(async(req,res)=>{
 try {
 const url=new URL(req.url,'http://localhost');
 const filename=path.resolve(cwd,'.'+(url.pathname==='/'?'/preview/float-v21/studio.html':decodeURIComponent(url.pathname)));
 if(!filename.startsWith(cwd+path.sep))throw Error('Invalid path');
 const s=await stat(filename);if(!s.isFile())throw Error('Not a file');
 const type={'.html':'text/html','.js':'text/javascript','.mjs':'text/javascript','.glb':'model/gltf-binary','.json':'application/json'}[path.extname(filename)]||'application/octet-stream';
 res.writeHead(200,{'Content-Type':type,'Content-Length':s.size});createReadStream(filename).pipe(res);
 }catch(e){res.writeHead(404);res.end('Not found');}
});
await new Promise(r=>server.listen(8765,'127.0.0.1',r));
let browser;
try{
 await mkdir('preview-output',{recursive:true});
 browser=await chromium.launch({headless:true,args:['--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader','--disable-dev-shm-usage']});
 const page=await browser.newPage({viewport:{width:1400,height:900},deviceScaleFactor:1});
 page.on('pageerror',e=>console.log('PAGE ERROR',String(e)));
 await page.goto('http://127.0.0.1:8765/preview/float-v21/studio.html?capture=1');
 await page.waitForFunction(()=>window.previewReady||window.previewError,{},{timeout:120000});
 const err=await page.evaluate(()=>window.previewError);if(err)throw Error(err);
 const times={};for(const name of ['perspective','front','side','back','detail','macro']){
 const start=Date.now();await page.evaluate(n=>window.setView(n),name);await page.screenshot({path:'preview-output/'+name+'.png'});times[name]=Date.now()-start;
 }
 const info=await page.evaluate(()=>window.modelInfo);
 await writeFile('preview-output/report.json',JSON.stringify({engine:'Three.js WebGL',...info,capture_ms:times,limitations:'Raster preview, not Cycles; software SwiftShader on runner.'},null,2));
}catch(e){console.error(e);process.exitCode=1;}finally{if(browser)await browser.close();server.close();}
