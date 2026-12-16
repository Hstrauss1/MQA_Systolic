// Run the unmodified YoWASP Yosys or nextpnr distribution via Node's WASI.
const { WASI } = require('node:wasi');
const fs = require('node:fs');
const path = require('node:path');
const [prefix, name, ...args] = process.argv.slice(2);
if (!['yosys','nextpnr-ecp5'].includes(name)) throw Error('Unexpected tool');
const base = path.resolve(prefix, name==='yosys' ? 'synth/yowasp_yosys' : 'pnr/yowasp_nextpnr_ecp5');
const work = path.resolve(process.env.MQA_WASI_WORK || 'results/route/tmp');
fs.mkdirSync(work, {recursive:true});
const wasi = new WASI({version:'preview1', args:[name,...args],
  preopens:{'.':process.cwd(),'/share':path.join(base,'share'),'/tmp':work}});
const mod = new WebAssembly.Module(fs.readFileSync(path.join(base,name+'.wasm')));
process.exitCode = wasi.start(new WebAssembly.Instance(mod,wasi.getImportObject()));
