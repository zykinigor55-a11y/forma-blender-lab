import { NodeIO } from '@gltf-transform/core';
import { ALL_EXTENSIONS } from '@gltf-transform/extensions';
import { MeshoptDecoder } from 'meshoptimizer';
import { readFile } from 'node:fs/promises';
await MeshoptDecoder.ready;
const io = new NodeIO().registerExtensions(ALL_EXTENSIONS).registerDependencies({'meshopt.decoder':MeshoptDecoder});
const doc=await io.read('source/folded_wool_throw_original.glb');
// Keep original geometry, UVs and transforms. Original KTX2 textures are retained
// in the untouched source GLB; replace them in Blender with compatible wool.
for(const tex of doc.getRoot().listTextures())tex.dispose();
for(const ext of doc.getRoot().listExtensionsUsed()){
  if(['EXT_meshopt_compression','KHR_texture_basisu','EXT_texture_webp','EXT_texture_avif'].includes(ext.extensionName))ext.dispose();
}
await io.write('source/folded_wool_throw.glb',doc);
const bytes=await readFile('source/folded_wool_throw.glb');
const json=JSON.parse(bytes.subarray(20,20+bytes.readUInt32LE(12)).toString());
if((json.extensionsUsed||[]).some(x=>['EXT_meshopt_compression','KHR_texture_basisu','EXT_texture_webp','EXT_texture_avif'].includes(x)))throw Error('Unsupported compression still present');
console.log('Decoded original throw, required extensions',json.extensionsRequired||[], 'bytes',bytes.length);
