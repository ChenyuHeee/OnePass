// At 512 input tokens the previous optimum changes at 17 and 240 outputs.
// All movements below are logical matrix bytes. No empirical rates are fitted.
function explainLength(g) {
  if (!Number.isInteger(g) || g < 1 || g > 513) throw RangeError("1..513");
  const p = 512, body = 201277440, total = 277853184, step = 24576;
  const [lo,hi,width] = intervals.find(([lo,hi]) => g >= lo && g <= hi);
  const capacity = Math.min(64*1048576, Math.floor((72*1048576 - 34964*width)/4096)*4096);
  const b = Math.ceil(p/width);
  const parts = [p-(b-1)*width, ...Array(b-1).fill(width)];
  const head = Math.ceil(Math.max(0,p*34964-8*1048576)/524160)*524160;
  const slab = 4*Math.floor((64*1048576-head)/96);
  let old = total, next = total, lower = total;
  for (let i=1; i<b; ++i) old += body - capacity + (p-width*i)*step;
  for (let n=p; n<p+g-1; ++n) {
    old += total-capacity+n*step;
    next += total-head-24*504*Math.floor((slab-1024*n)/504);
    lower += total-64*1048576+n*step;
  }
  return {g,lo,hi,width,old,next,lower,parts};
}

function setupReader() {
  const get = id => document.getElementById(id);
  const range = get("length");
  const buttons = Array.from(document.querySelectorAll("#comparison [data-g]"));
  const mib = n => (n/1048576).toLocaleString("en-US",{minimumFractionDigits:3,maximumFractionDigits:3});
  const fill = (id,s) => {get(id).textContent=s;};
  function show(g) {
    const plan = explainLength(g);
    range.value = String(g);
    fill("selected",g);
    buttons.forEach(b => b.setAttribute("aria-pressed",String(Number(b.dataset.g)===g)));
    fill("static",plan.parts.join(" + "));
    fill("oldReads",mib(plan.old)+" MiB");
    fill("newReads",mib(plan.next)+" MiB");
    const saved=plan.old-plan.next;
    fill("delta",saved===0 ? "两种方案的读取量相同。" :
        "阶段复用的读取量"+(saved>0?"减少 ":"增加 ")+mib(Math.abs(saved))+" MiB。");
    fill("explain","预计输出 "+plan.lo+"–"+plan.hi+" 个词元时，固定分区把输入拆成 "
         +plan.parts.length+" 批。阶段复用始终为一批，读取量比容量下界多 "
         +(plan.next-plan.lower).toLocaleString("en-US")+" B。");
  }
  buttons.forEach(b=>b.addEventListener("click",()=>show(Number(b.dataset.g))));
  range.addEventListener("input",()=>show(Number(range.value)));
  show(17);
  get("comparison").hidden=false;
  for (const fig of document.querySelectorAll("figure")) {
    const panel=fig.querySelector(".figwrap");
    const btn=fig.querySelector(".zoom-button");
    const vector=fig.querySelector(".vector");
    const resize=()=>{
      const zoom=panel.classList.toggle("zoom");
      btn.setAttribute("aria-pressed",String(zoom));
      btn.textContent=zoom ? "Fit" : "Zoom";
      panel.scrollLeft=0;
    };
    btn.addEventListener("click",resize);
    panel.addEventListener("click",()=>{if (!panel.classList.contains("zoom")) resize();});
    panel.addEventListener("keydown",e=>{
      if (["Enter"," "].includes(e.key)) {e.preventDefault(); resize();}
      if (e.key==="Escape" && panel.classList.contains("zoom")) resize();
    });
    vector.addEventListener("click",()=>{
      const xml=new XMLSerializer().serializeToString(panel.querySelector("svg"));
      const anchor=document.createElement("a");
      const url=URL.createObjectURL(new Blob([xml],{type:"image/svg+xml;charset=utf-8"}));
      anchor.href=url;
      anchor.download=vector.dataset.file;
      document.body.append(anchor);
      anchor.click();
      anchor.remove();
      setTimeout(()=>URL.revokeObjectURL(url),1500);
    });
  }
  const links=Array.from(document.querySelectorAll("nav a"));
  const sections=links.map(a=>document.getElementById(a.hash.slice(1)));
  let last=-1,queued=false;
  const reflect=()=>{
    queued=false;
    const edge=Math.min(window.innerHeight*.3,190);
    let i=0;
    while(i+1<sections.length && sections[i+1].getBoundingClientRect().top<=edge) i++;
    if (window.scrollY+window.innerHeight>=document.documentElement.scrollHeight-2) i=links.length-1;
    if (last===i) return;
    if (last>=0) links[last].removeAttribute("aria-current");
    links[i].setAttribute("aria-current","location");
    last=i;
  };
  reflect();
  const onScroll=()=>{if(!queued){queued=true; requestAnimationFrame(reflect);}};
  window.addEventListener("scroll",onScroll,{passive:true});
  window.addEventListener("resize",onScroll);
}
if (typeof document!=="undefined") setupReader();

// Model the loop verified in bench/lanes/access.py. Only four translations
// are kept, in refill order. A hit does not reorder the queue.
function explainPages(pages, step) {
  if (![3,4,5].includes(pages) || !Number.isInteger(step) || step < 0 || step >= 5)
    throw RangeError("3..5 pages, 0..4 loads");
  const visits = [0,1,2,3,4].map(i=>Math.min(i,pages-1));
  const queue = [];
  let sample, refills=0;
  for (let i=0; i<320; ++i) {
    const page=visits[i%5], hit=queue.includes(page);
    if (i===160+step)
      sample={page,hit,before:queue.slice(),replaced:hit ? null : queue[0]};
    if (!hit) {
      if (queue.length===4) queue.shift();
      queue.push(page);
      if (i>=160) ++refills;
    }
    if (i===160+step) sample.after=queue.slice();
  }
  return {...sample,refills,visits};
}

function setupPages() {
  const root=document.getElementById("page-model");
  if (!root) return;
  const get=id=>document.getElementById(id);
  const pageChoices=[...root.querySelectorAll("[data-pages]")];
  const visitChoices=[...root.querySelectorAll("[data-visit]")];
  const names=["W","X0","X1","X2","X3"];
  let n=5, step=0;
  const pageName=j=>j===undefined ? "–" : "P"+j;
  function show() {
    const m=explainPages(n,step);
    for (const button of pageChoices)
      button.setAttribute("aria-pressed",String(+button.dataset.pages===n));
    visitChoices.forEach((button,i)=>{
      button.setAttribute("aria-pressed",String(i===step));
      button.querySelector("strong").textContent=pageName(m.visits[i]);
    });
    root.querySelectorAll(".slots span").forEach((box,i)=>{
      box.textContent=pageName(m.before[i]);
      box.classList.toggle("replaced",!m.hit && i===0);
      box.classList.toggle("hit",m.hit && m.before[i]===m.page);
    });
    get("refill-count").textContent=m.refills+" / 160";
    get("refill-count").classList.toggle("none",m.refills===0);
    const action=m.hit ? "hit. The entries are unchanged." :
      "miss. Evict "+pageName(m.replaced)+", the next page in the access sequence.";
    get("refill-why").textContent=names[step]+" reads "+pageName(m.page)+" · "+action;
    get("refill-next").textContent="Next · "+names[(step+1)%5]+" →";
  }
  pageChoices.forEach(b=>b.addEventListener("click",()=>{n=+b.dataset.pages; show();}));
  visitChoices.forEach(b=>b.addEventListener("click",()=>{step=+b.dataset.visit; show();}));
  get("refill-next").addEventListener("click",()=>{step=(step+1)%5; show();});
  show();
  root.hidden=false;
}
if (typeof document!=="undefined") setupPages();

// The two example FFN matrices have the same byte length, 4,864 × 504 = 896 × 2,736.
function explainCarry(stride, part, kib=512) {
  if (![504,2736].includes(stride) || !Number.isInteger(part) || part<1 || part>4)
    throw RangeError("select a projected width and a boundary");
  if (![64,128,256,512].includes(kib)) throw RangeError("slot size");
  const offset=part*kib*1024;
  const [calls,requests]=slotCounts[kib];
  const row=Math.floor(offset/stride);
  return {row,offset,calls,requests,head:offset%stride,tail:stride-offset%stride};
}
function setupCarry() {
  const root=document.getElementById("carry");
  if (!root) return;
  let stride=504,part=1,kib=512;
  const get=id=>root.querySelector("#"+id);
  const num=x=>x.toLocaleString("en-US");
  const sizes=[...root.querySelectorAll("[data-kib]")];
  const cuts=[...root.querySelectorAll("[data-cut]")], widths=[...root.querySelectorAll("[data-stride]")];
  function show() {
    const v=explainCarry(stride,part,kib);
    for (const b of sizes) b.setAttribute("aria-pressed",String(+b.dataset.kib===kib));
    get("file-calls").textContent=num(v.calls);
    get("card-requests").textContent=num(v.requests);
    for (const b of cuts) b.setAttribute("aria-pressed",String(+b.dataset.cut===part));
    for (const b of widths) b.setAttribute("aria-pressed",String(+b.dataset.stride===stride));
    get("rownum").textContent="Row "+num(v.row)+" (zero-based)";
    get("offset").textContent=num(v.offset/1024)+" KiB";
    get("prefix").style.width=(100*v.head/stride)+"%";
    get("prefix-label").textContent="Carry "+num(v.head)+" B";
    get("suffix-label").textContent="Read "+num(v.tail)+" B";
    get("carry-text").textContent="Copy "+num(v.head)+" B to the next slot. Verify all "
      +num(stride)+" B before the dot product.";
  }
  for (const b of sizes) b.addEventListener("click",()=>{kib=+b.dataset.kib;show();});
  for (const b of cuts) b.addEventListener("click",()=>{part=+b.dataset.cut;show();});
  for (const b of widths) b.addEventListener("click",()=>{stride=+b.dataset.stride;show();});
  show();
  root.hidden=false;
}
if (typeof document!=="undefined") setupCarry();
