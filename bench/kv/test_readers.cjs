#!/usr/bin/env node
// Test the in-tree reports. A small DOM model exercises data binding, not visual rendering.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const results = path.resolve(__dirname, '../../results/20261226');

function load(file) {
  const html = fs.readFileSync(file, 'utf8');
  const tags = html.split('<script>')[0];
  const scripts = [...html.matchAll(/<script>([\s\S]+?)<\/script>/g)];
  assert.equal(scripts.length, 1);
  const nodes = new Map();
  const links = new Set();
  function check(text) {
    assert(!/undefined|\bNaN\b|Infinity|@@\w+@@/.test(text), String(text).slice(0, 150));
    for (const [,href] of text.matchAll(/href="([^"]+)"/g)) {
      if (/^https:/.test(href)) continue;
      links.add(href);
      if (href.startsWith('#')) assert(nodes.has(href.slice(1)), href);
      else assert(fs.existsSync(path.resolve(path.dirname(file), href.split('#')[0])), href);
    }
  }
  function register(id, item) {
    assert(!nodes.has(id), 'Duplicate ID ' + id);
    item.id = id;
    nodes.set(id, item);
  }
  function make() {
    return {
      value:'', hidden:false, children:[], handlers:{}, attrs:{},
      get valueAsNumber(){return Number(this.value)},
      set innerHTML(text){check(text);this.markup=text},
      get innerHTML(){return this.markup||''},
      set textContent(text){check(text);this.text=text},
      get textContent(){return this.text||''},
      setAttribute(k,v){check(v);this.attrs[k]=v},
      addEventListener(k,handler){this.handlers[k]=handler},
      append(item){if(item.id)register(item.id,item);this.children.push(item)},
      send(k,value){if(value!==undefined)this.value=String(value);this.handlers[k]()}
    };
  }
  const get = id => {assert(nodes.has(id), 'Missing element '+id);return nodes.get(id)};
  for (const [tag,id] of tags.matchAll(/<[^<>]+?\sid="([^"]+)"[^<>]*>/g)) {
    const node=make();
    node.hidden=/\shidden\b/.test(tag);
    node.value=(tag.match(/\svalue="([^"]+)"/)||[])[1]||'';
    node.max=Number((tag.match(/\smax="(\d+)"/)||[])[1]);
    register(id,node);
  }
  for (const [,id,opts] of tags.matchAll(/<select id="([^"]+)"[^>]*>([\s\S]*?)<\/select>/g)) {
    const list=[...opts.matchAll(/<option([^>]*)>([^<]+)<\/option>/g)];
    const values=list.map(([,attr,label])=>(attr.match(/value="([^"]+)"/)||[])[1]||label);
    get(id).options=values;
    get(id).value=values[Math.max(0,list.findIndex(([,attr])=>attr.includes('selected')))];
  }
  check(tags);
  const doc={getElementById:get,createElement:make};
  const context={document:doc};
  vm.runInNewContext(scripts[0][1],context,{filename:path.basename(file),timeout:3000});
  return {get,links,context};
}

function mainReport() {
  const {get,links}=load(path.join(results,'report.html'));
  assert.equal(get('matrix').children.length,7);
  for(let n=0;n<7;n++){
    const id='B'+n;
    get(id).send('click');
    assert(get('focus').innerHTML.includes(id));
    assert.equal((get('layerChart').innerHTML.match(/class="col"/g)||[]).length,24);
    assert.equal((get('trials').innerHTML.match(/href=/g)||[]).length,3);
  }
  for(let n=1;n<=16;n++){
    get('generated').send('input',n);
    assert.equal(get('count').value,String(n));
    assert(get('lead').textContent.includes('第 '+n+' 个输出'));
  }
  for(let n=0;n<=get('position').max;n++){
    get('position').send('input',n);
    assert.equal((get('poolRows').innerHTML.match(/class="pool"/g)||[]).length,3);
  }
  assert.equal(get('number').value,'1024');
  assert(get('flexTable').innerHTML.includes('40.25'));
  console.log('B0–B6, 16 generation lengths, 129 pool states, FlexInfer and',links.size,'local links checked');
}

function layerReport(){
  const {get,links}=load(path.join(results,'kv-index','report.html'));
  const layers=get('layers').children;
  assert.equal(layers.length,24);
  function inspect(){
    for(const [i,b] of layers.entries()){
      b.send('click');
      assert(get('summary').innerHTML.includes('第 '+(i+1)+' 层'));
      assert.equal(b.attrs['aria-pressed'],'true');
      const widths=[...b.innerHTML.matchAll(/width:([0-9.]+)%/g)].map(m=>Number(m[1]));
      assert(widths.length===2||widths.length===3);
      assert(widths.every(x=>x>=0&&x<=100.0001));
      if(widths.length===3)assert(widths.reduce((x,y)=>x+y)<=100.0001);
    }
  }
  for(const value of get('mask').options){
    get('mask').send('change',value);inspect();
    const half=layers.reduce((s,b)=>s+(b.innerHTML.match(/BF16/g)||[]).length,0);
    assert.equal(half,value==='control'?0:value==='all'?48:24);
  }
  get('weights').send('click');
  for(const n of get('n').options)for(const storage of get('storage').options){
    get('n').send('change',n);get('storage').send('change',storage);inspect();
  }
  get('timing').send('click');inspect();
  get('selection').send('click');
  for(const k of get('which').options){
    get('which').send('change',k);inspect();
    get('example').send('change',k);
    assert(get('indexTable').innerHTML.includes('共同'));
  }
  for(const k of get('cohort').options){
    get('cohort').send('change',k);
    assert.equal((get('splitTable').innerHTML.match(/<tr>/g)||[]).length,9);
  }
  get('split').send('click');
  assert(get('summary').innerHTML.includes('KiB'));
  if(fs.existsSync(path.join(results,'kv-index','kernel','medians.csv'))){
    assert.equal(get('probe').hidden,false);
    assert.equal((get('kernelTable').innerHTML.match(/<tr>/g)||[]).length,4);
  }
  console.log('24 layers across 31 settings, both cohorts and',links.size,'local links checked');
}
function calculator(){
  const dir=path.join(results,'planner');
  const {get,links,context}=load(path.join(dir,'report.html'));
  const rows=name=>{
    const [header,...data]=fs.readFileSync(path.join(dir,name+'.csv'),'utf8').trim().split('\n');
    const labels=header.split(',');
    return data.map(line=>Object.fromEntries(line.split(',').map((v,i)=>[labels[i],v])));
  };
  const bytes=id=>Number(get(id).textContent.replaceAll(',',''));
  for(const r of rows('requests')){
    get('p').send('input',r.prompt);get('g').send('input',r.output);
    assert.equal(get('answer').hidden,false);
    for(const [id,field] of [['cold','no_cache'],['stock','b6_first'],['best','optimal']])
      assert.equal(bytes(id),+r[field]);
    assert(get('runner').textContent.includes(r.runner.split('-')[0]));
    assert(get('flags').textContent.endsWith('--ctx '+r.last_position+' --new '+r.output));
    assert(get('order').textContent.includes('首批 '+r.first_batch+' 个'));
    const widths=['weightsBar','kvBar','scratchBar','reserveBar'].map(id=>parseFloat(get(id).attrs.style.split(':')[1]));
    assert(widths.every(x=>x>=0&&x<=100));
    assert(widths.reduce((a,b)=>a+b,0)<=100.000001);
  }
  for(const r of rows('deferred')){
    get('p').send('input',r.prompt);get('g').send('input',r.output);
    assert.equal(bytes('tight'),+r.token_after);
    assert.equal(bytes('stock')-bytes('tight'),+r.total_saved);
    assert.equal(context.plan(+r.prompt,+r.output).late,+r.page_after);
  }
  for(const r of rows('joint')){
    get('p').send('input',r.prompt);get('g').send('input',r.output);
    assert.equal(bytes('joint'),+r.joint);
    assert.equal(context.plan(+r.prompt,+r.output).width,+r.width);
    assert(get('choice').textContent.includes('选 '+r.prefill+' 批'));
    assert(get('choice').textContent.includes('首批 '+r.first+' 个'));
  }
  for(const [p,g] of [[0,2],[1,-1],[2,''],[2,0],[2.5,8],[8,1.3],[1024,2],[2,1024]]){
    get('p').send('input',p);get('g').send('input',g);
    assert(get('answer').hidden&&!get('warning').hidden);
  }
  for(const id of ['one','short','long','full','before','after']){
    get(id).send('click');assert.equal(get(id).attrs['aria-pressed'],'true');
    assert(!get('answer').hidden&&get('warning').hidden);
    assert.equal(get('timing').textContent.includes('/4'),['one','short'].includes(id));
  }
  get('short').send('click');
  for(const r of rows('switch')){
    get('g').send('input',r.output);
    assert(get('timing').textContent.includes(' '+r.b6_first_faster+'/4'));
  }
  // Independent recurrence for prompt cost over all allowable batch boundaries.
  // Decode extends the previous request by one full pass, with no repeat prefill.
  const table=rows('capacity'),body=8386560*24,vocab=76575744,optimal=[0],stock=[0],post=[0];
  const retained=n=>67108864-98304*Math.ceil(n/4);
  const used=n=>+table[(n-1)>>2].b6_cached;
  let count=0;
  const digest=require('node:crypto').createHash('sha256');
  for(let p=1;p<=1024;p++){
    let best=Infinity,after=Infinity;
    for(let j=Math.max(0,p-8);j<p;j++){
      best=Math.min(best,optimal[j]+body-(j===0?0:retained(p)));
      after=Math.min(after,post[j]+body-(j===0?0:67108864-j*24576));
    }
    optimal.push(best);post.push(after);
    const prev=Math.floor((p-1)/8)*8;
    stock.push(stock[prev]+body-(prev?used(p):0));
    let b6=stock[p]+vocab,exact=best+vocab,tight=after+vocab;
    for(let g=1,n=p;n<=1024;g++,n++){
      if(g>1){
        b6+=body+vocab-used(n);exact+=body+vocab-retained(n);
        tight+=body+vocab-67108864+24576*(n-1);
      }
      const r=context.plan(p,g);
      digest.update([p,g,r.width,r.pool,r.joint].join(' ')+'\n');
      assert(r.joint<=r.tight&&r.pool+34964*r.width<=72*1048576);
      assert.equal(r.stock,b6);assert.equal(r.best,exact);assert.equal(r.tight,tight);
      assert.equal(r.cold,body*(Math.ceil(p/8)+g-1)+vocab*g);
      assert(r.tight<=r.late&&r.late<=r.best&&r.best<=r.packed&&r.packed<=r.stock&&r.stock<=r.cold);
      count++;
    }
  }
  assert.equal(count,524800);
  assert.equal(digest.digest('hex'),fs.readFileSync(path.join(dir,'policy.sha256'),'utf8').slice(0,64));
  console.log('Calculator:',count,'legal request shapes, validation, presets and',links.size,'local links checked');
}
mainReport();
layerReport();
calculator();
