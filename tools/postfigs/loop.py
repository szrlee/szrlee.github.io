#!/usr/bin/env python3
"""Interactive figures for the post "Move one edge, and the loop can become a solver" (loop-fixed-point).

    python3 tools/postfigs/loop.py

Writes static/figs/embed/loop-*.html, the pages that the {{< livefig "loop-<name>" >}} shortcode frames.
Each page is self-contained: the shared styles and helpers below, then the figure's own markup and script.
A page tells its parent how tall it is with postMessage({h}), as the pages from tools/postfigs/moe.py do.

The drawings and their scripts come from the post's source project (src/shell.html and build.js there), English
strings only. Two colors carry meaning in every figure: orange is state that re-enters the stack, a guess, or what
truncation drops; green is exact, kept, or memory. Figure 9 is drawn from the recorded runs in
content/post/loop-fixed-point/toy/summary.json. Figures 2 and 5 compute the toy system J = aS in the page.
Figures 1, 3, 4, 6, 7 and 8 are diagrams.
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, 'static', 'figs', 'embed')
SUMMARY = os.path.join(ROOT, 'content', 'post', 'loop-fixed-point', 'toy', 'summary.json')

# Neutrals and the orange accent of tools/postfigs/moe.py; the green pair and the three series colors are the post's own.
C = dict(PANEL='#F0EDE4', CARD='#FAF8F3', INK='#161A22', MUTE='#666C78', RULE='#C9C2B2', OR='#C2410C', ORSOFT='#F6D9C2',
         GR='#008A78', GRSOFT='#CDEBE6', S1='#257DE0', S2='#F47230', S3='#00B894')

CSS = r'''
:root{--bg:«PANEL»;--surface:«CARD»;--ink:«INK»;--muted:«MUTE»;--rule:«RULE»;--hop:«OR»;--hop-soft:«ORSOFT»;--solve:«GR»;--solve-soft:«GRSOFT»;--s1:«S1»;--s2:«S2»;--s3:«S3»;
--font-head:"IBM Plex Sans",Arial,sans-serif;--font-mono:"IBM Plex Mono",ui-monospace,Menlo,Consolas,monospace;--font-math:"Source Serif 4",Georgia,serif}
*{box-sizing:border-box}
html{-webkit-text-size-adjust:100%}
html,body{margin:0;padding:0;background:transparent;color:var(--ink);font-family:var(--font-head);font-size:16px;line-height:1.5}
#wrap{display:flow-root;padding:2px 2px 4px}
button:focus-visible,input:focus-visible{outline:2px solid var(--hop);outline-offset:3px}
strong{font-weight:600}
var{font-family:var(--font-math);font-style:italic}
.mth{font-family:var(--font-math);font-size:1.06em;white-space:nowrap}
.ss{display:inline-flex;flex-direction:column;vertical-align:.5em;font-size:.7em;line-height:.9;margin:0 1px 0 .5px}
.fig>header{display:flex;align-items:center;gap:12px;flex-wrap:wrap;margin-bottom:12px}
.panels{display:grid;grid-template-columns:repeat(auto-fit,minmax(250px,1fr));gap:20px 18px}
.panel{min-width:0}
.panel h4{font-weight:600;font-size:.9rem;line-height:1.4;margin:0 0 6px}
@media (min-width:620px){.figl .panel h4,.figw .panel h4{min-height:2.8em}}
.panel svg,.hop-svg svg,.coarse-svg svg,.draft-svg svg{width:100%;height:auto;display:block}
.count{font-size:12.5px;color:var(--muted);margin-top:6px;font-variant-numeric:tabular-nums}
.count b{font-family:var(--font-mono);color:var(--ink);font-weight:500}
button.ctl,.seg button{font-family:var(--font-head);font-weight:500;font-size:13px;color:var(--ink);background:var(--bg);border:1px solid var(--rule);border-radius:4px;padding:6px 12px;cursor:pointer}
button.ctl:hover,.seg button:hover{border-color:var(--ink)}
.seg{display:flex;gap:6px;flex-wrap:wrap}
.seg button[aria-pressed="true"]{background:var(--ink);color:var(--surface);border-color:var(--ink)}
.presets{display:flex;gap:10px 18px;flex-wrap:wrap;margin-bottom:12px}
.legend{display:flex;gap:6px 14px;flex-wrap:wrap;font-size:12.5px;color:var(--muted);margin-top:10px}
.legend i{display:inline-block;width:12px;height:12px;border-radius:2px;margin-right:5px;vertical-align:-1px;border:1px solid var(--rule)}
.legend i.exact{background:var(--solve);border-color:var(--solve)}
.legend i.heat{border-color:var(--hop);background:linear-gradient(90deg,var(--hop-soft),var(--hop));width:26px}
.legend i.drop{border-color:var(--hop);background:repeating-linear-gradient(135deg,var(--hop) 0 3px,var(--hop-soft) 3px 6px)}
.legend i.guess{background:var(--hop-soft);border-color:var(--hop)}
.legend i.approx{background:color-mix(in srgb,var(--hop) 45%,var(--surface));border-color:var(--hop)}
.readout{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:8px 18px;margin-top:12px;font-size:13px;color:var(--muted)}
.readout b{display:block;font-family:var(--font-mono);font-weight:500;font-size:1.15rem;color:var(--ink);font-variant-numeric:tabular-nums}
.readout.txt b{font-family:var(--font-head);font-size:.95rem;line-height:1.5;margin-top:2px}
.sliders{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:10px 22px;margin-bottom:12px}
.sliders.one{margin:14px 0 0;max-width:340px}
.sliders label{display:grid;gap:2px;font-size:13px;color:var(--muted)}
.sliders output{font-family:var(--font-mono);color:var(--ink);font-variant-numeric:tabular-nums}
input[type="range"]{width:100%;accent-color:var(--hop)}
svg text{font-family:var(--font-mono);font-size:11px;fill:var(--muted)}
svg text.lbl{fill:var(--ink)}
.wp polyline,.wp line,.wp path{stroke:currentColor;stroke-width:1.5;fill:none;stroke-linejoin:round}
.wp polygon{fill:currentColor}
.sq{position:relative;aspect-ratio:1;border:1px solid var(--rule);background:var(--bg);border-radius:2px;overflow:hidden;transition:background .3s,border-color .3s}
.sq.err{border-color:var(--hop);background:var(--surface)}
.sq.err::after{content:"";position:absolute;inset:0;background:var(--hop);opacity:var(--e,.5)}
.sq.exact{border-color:var(--solve);background:var(--solve)}
.l-node{fill:var(--surface);stroke:var(--ink);stroke-width:1.4;transition:fill .25s}
.l-node.on{fill:var(--hop-soft)}
.l-att{color:var(--muted)}
.l-att polyline{stroke-width:1.1}
.l-fb{color:var(--hop)}
.l-fb polyline{stroke-width:2.4}
.l-fb.skip path{stroke-width:1.3;stroke-dasharray:4 3}
@media (prefers-reduced-motion: reduce){*{transition:none !important}}
'''

JS = r'''
var reduce=!!(window.matchMedia&&window.matchMedia('(prefers-reduced-motion: reduce)').matches);
var root=document;
function head(xe,ye,dx,dy){
  var l=Math.sqrt(dx*dx+dy*dy)||1,ux=dx/l,uy=dy/l,s=7,w=3.4,bx=xe-ux*s,by=ye-uy*s;
  return '<polygon points="'+xe+','+ye+' '+(bx-uy*w)+','+(by+ux*w)+' '+(bx+uy*w)+','+(by-ux*w)+'"/>';
}
// A polyline with an arrowhead on its last segment.
function pl(pts,cls,s,noHead,l){
  var a=pts[pts.length-2],b=pts[pts.length-1],dx=b[0]-a[0],dy=b[1]-a[1],L=Math.sqrt(dx*dx+dy*dy)||1;
  var e=noHead?b:[b[0]-dx/L*5,b[1]-dy/L*5],p=[],i;
  for(i=0;i<pts.length-1;i++)p.push((+pts[i][0]).toFixed(1)+','+(+pts[i][1]).toFixed(1));
  p.push((+e[0]).toFixed(1)+','+(+e[1]).toFixed(1));
  return '<g class="wp '+cls+'"'+(s!=null?' data-s="'+s+'"':'')+(l!=null?' data-l="'+l+'"':'')+'><polyline points="'+p.join(' ')+'"/>'+(noHead?'':head(b[0],b[1],dx,dy))+'</g>';
}
function sub(b,x){return b+'<tspan dy="3" font-size="8.5">'+x+'</tspan>'}
function each(list,fn){for(var i=0;i<list.length;i++)fn(list[i],i)}
function fmt(v){return v===0?'0':v>=100?v.toFixed(0):v>=10?v.toFixed(1):v>=0.1?v.toFixed(2):v>=0.001?v.toFixed(3):v.toExponential(0)}
// A figure plays once when it scrolls into view, and again from its button.
var io=null,pending=[];
if(!reduce&&'IntersectionObserver' in window){
  io=new IntersectionObserver(function(es){
    each(es,function(e){
      if(!e.isIntersecting)return;
      for(var i=0;i<pending.length;i++)if(pending[i].el===e.target){pending[i].fn();pending.splice(i,1);io.unobserve(e.target);break}
    });
  },{threshold:0.45});
}
function player(fig,draw,last,ms){
  var btn=fig.querySelector('.play'),timer=null;
  function play(){
    if(timer){clearInterval(timer);timer=null}
    if(reduce){draw(last);return}
    var k=0;draw(0);btn.textContent='Replay';
    timer=setInterval(function(){k++;draw(k);if(k>=last){clearInterval(timer);timer=null}},ms);
  }
  btn.addEventListener('click',play);
  if(io){pending.push({el:fig,fn:play});io.observe(fig)}
}
// Figures made of panels: each panel plays when it comes into view, and the button replays all of them.
function panelPlayer(fig,panels,drawPanel,last,ms){
  var btn=fig.querySelector('.play');
  function run(list){
    if(reduce){each(list,function(p){drawPanel(p,last)});return}
    btn.textContent='Replay';
    each(list,function(p){
      if(p._timer)clearInterval(p._timer);
      var k=0;drawPanel(p,0);
      p._timer=setInterval(function(){k++;drawPanel(p,k);if(k>=last){clearInterval(p._timer);p._timer=null}},ms);
    });
  }
  btn.addEventListener('click',function(){run(panels)});
  if(io)each(panels,function(p){pending.push({el:p,fn:function(){run([p])}});io.observe(p)});
}
function post(){parent.postMessage({livefig:«NAME»,h:document.getElementById('wrap').offsetHeight},'*')}
window.addEventListener('resize',post);window.addEventListener('load',post);
if('ResizeObserver' in window){new ResizeObserver(post).observe(document.getElementById('wrap'))}
if(document.fonts&&document.fonts.ready){document.fonts.ready.then(post)}
'''

PLAY = '<button class="ctl play" type="button">▶ Play</button>'
# u_3 with the transpose sign stacked over the index, as the formulas in the text set it.
U3 = '<var>u</var><span class="ss"><span>⊤</span><span>3</span></span>'


def dF(i):
    return '∂<sub><var>θ</var></sub><var>F</var><sub>%d</sub>' % i


def Jm(ij):
    return '<var>J</var><sub>%s</sub>' % ij


FIGS = []


def fig(name, title, css, body, js):
    FIGS.append(dict(name=name, title=title, css=css, body=body, js=js))


# ---------------------------------------------------------------- Figure 1: where the feedback edge lands
def _panel1(k, title, pre, post):
    return ('<div class="panel" data-k="%s"><h4>%s</h4><div class="lat"></div>'
            '<div class="count">%s<b class="lat-n">–</b>%s</div></div>') % (k, title, pre, post)


fig('loop-edge', 'Where the edge lands, with R = 3', '', '''
<div class="fig figl">
<header>''' + PLAY + '''</header>
<div class="panels">
''' + _panel1('same', '(a) Same position: the classic loop', 'Generating 4 tokens: ', ' forward passes, 1 node each')
    + _panel1('shift', '(b) Moved to the previous position: PLT', 'Generating 4 tokens: ', ' forward passes, 3 nodes each, 12 in total')
    + _panel1('chain', '(c) Run until nothing changes: FBT, MoLT-KV', 'Generating 4 tokens: ', ' forward passes, 1 node each') + '''
</div>
</div>
''', r'''
(function(){
  var ARIA={same:'Lattice of four positions by three loops: the feedback edge is vertical and joins consecutive loops at the same position',
    shift:'Lattice of four positions by three loops: the feedback edge is diagonal, from the previous loop of the previous position to the current loop of the current position',
    chain:'A single row of four nodes z1 to z4: each node points to later nodes and there is no loop dimension'};
  var LTOT={same:12,shift:4,chain:4};
  function lattice(kind){
    var X=[78,148,218,288],Y=[0,160,105,50],R0=13,s,i,r,nodes='';
    function node(x,y,k,label){return '<circle class="l-node" data-k="'+k+'" cx="'+x+'" cy="'+y+'" r="'+R0+'"/>'+(label?'<text class="lbl" x="'+x+'" y="'+(y+4)+'" text-anchor="middle">'+label+'</text>':'')}
    function arcG(x1,y1,cxp,cyp,x2,y2){return '<g class="wp l-fb skip"><path d="M'+x1+' '+y1+' Q'+cxp+' '+cyp+' '+x2+' '+y2+'"/>'+head(x2,y2,x2-cxp,y2-cyp)+'</g>'}
    s='<svg viewBox="'+(kind==='chain'?'0 44 330 124':'0 0 330 206')+'" role="img" aria-label="'+ARIA[kind]+'">';
    if(kind==='chain'){
      var y=122;
      s+=arcG(X[0]-3,y-R0,(X[0]+X[2])/2,y-64,X[2]-3,y-R0)+arcG(X[1]+3,y-R0,(X[1]+X[3])/2,y-64,X[3]+3,y-R0)+arcG(X[0]+3,y-R0,(X[0]+X[3])/2,y-116,X[3]-3,y-R0);
      for(i=0;i<4;i++){if(i)s+=pl([[X[i-1]+R0,y],[X[i]-R0,y]],'l-fb');nodes+=node(X[i],y,i+1,sub('z',i+1))}
    }else{
      for(r=1;r<=3;r++)s+='<text x="4" y="'+(Y[r]+4)+'">loop '+r+'</text>';
      for(r=1;r<=3;r++)for(i=0;i<4;i++){
        if(i)s+=pl([[X[i-1]+R0,Y[r]],[X[i]-R0,Y[r]]],'l-att');
        if(r>1&&kind==='same')s+=pl([[X[i],Y[r-1]-R0],[X[i],Y[r]+R0]],'l-fb');
        if(r>1&&kind==='shift'&&i){
          var dx=X[i]-X[i-1],dy=Y[r]-Y[r-1],d=Math.sqrt(dx*dx+dy*dy),ux=dx/d,uy=dy/d;
          s+=pl([[X[i-1]+ux*R0,Y[r-1]+uy*R0],[X[i]-ux*R0,Y[r]-uy*R0]],'l-fb');
        }
        nodes+=node(X[i],Y[r],kind==='same'?i*3+r:i+1);
      }
    }
    s+=nodes;
    for(i=0;i<4;i++)s+='<text x="'+X[i]+'" y="'+(kind==='chain'?160:198)+'" text-anchor="middle">t='+(i+1)+'</text>';
    return s+'</svg>';
  }
  var fig=root.querySelector('.figl'),panels=fig.querySelectorAll('.panel');
  each(panels,function(p){p.querySelector('.lat').innerHTML=lattice(p.getAttribute('data-k'))});
  function drawPanel(p,k){
    each(p.querySelectorAll('.l-node'),function(n){n.classList.toggle('on',+n.getAttribute('data-k')<=k)});
    p.querySelector('.lat-n').textContent=Math.min(k,LTOT[p.getAttribute('data-k')]);
  }
  each(panels,function(p){drawPanel(p,12)});
  panelPlayer(fig,panels,drawPanel,12,320);
})();
''')

# ---------------------------------------------------------------- Figure 2: Jacobi sweeps against forward substitution
fig('loop-solvers', 'One equation, two solvers (n = 8)', r'''
.jac{display:grid;grid-template-columns:3.3em repeat(8,minmax(0,1fr)) 3.6em;gap:3px;max-width:340px;align-items:center}
.jac .rl{font-family:var(--font-mono);font-size:10.5px;color:var(--muted);white-space:nowrap}
.jac .rv{font-family:var(--font-mono);font-size:10.5px;color:var(--muted);text-align:right;font-variant-numeric:tabular-nums}
''', '''
<div class="fig fig2">
<header>''' + PLAY + '''</header>
<div class="panels">
<div class="panel"><h4>Jacobi (training): parallel, closer every sweep</h4><div class="jac g-jac"></div>
<div class="count"><b class="jr">–</b> sweeps done · exact positions <b class="je">–</b> / 8 · <b class="jc">–</b> position evaluations (incl. the initial pass)</div></div>
<div class="panel"><h4>Forward substitution (decoding): sequential, done in one pass</h4><div class="jac g-fwd"></div>
<div class="count">Step <b class="fs">–</b> · exact positions <b class="fe">–</b> / 8 · <b class="fc">–</b> position evaluations</div>
<div class="sliders one"><label for="rho"><span>Per-hop gain <var>a</var> = <output class="orho" for="rho">0.70</output></span><input id="rho" class="rho" type="range" min="0.3" max="1.4" step="0.05" value="0.7"></label></div>
<div class="legend"><span><i class="exact"></i>exact</span><span><i class="heat"></i>not converged (darker = larger error)</span><span><i></i>not computed</span><span>right column: max error of that sweep</span></div>
</div>
</div>
</div>
''', r'''
(function(){
  var N=8;
  // J = a*S: each position reads the previous one with gain a. With an initial error of 1 everywhere, the error
  // after s sweeps is J^s * 1: a^s at positions the staircase has not reached, 0 elsewhere.
  function solveToy(rho){
    var rows=[],mx=0,s,t,err;
    for(s=0;s<=N;s++){
      err=[];
      for(t=0;t<N;t++){err[t]=t>=s?Math.pow(rho,s):0;mx=Math.max(mx,err[t])}
      rows.push(err);
    }
    return {rows:rows,max:mx};
  }
  var fig=root.querySelector('.fig2'),gj=fig.querySelector('.g-jac'),gf=fig.querySelector('.g-fwd'),rho=fig.querySelector('.rho');
  var h='',s,c,cur=N+1,data;
  for(s=0;s<=N;s++){
    h+='<span class="rl">'+(s===0?'init':'s = '+s)+'</span>';
    for(c=0;c<N;c++)h+='<span class="sq" data-s="'+s+'" data-t="'+c+'"></span>';
    h+='<span class="rv" data-s="'+s+'"></span>';
  }
  gj.innerHTML=h;
  h='<span class="rl">once</span>';
  for(c=0;c<N;c++)h+='<span class="sq" data-t="'+c+'"></span>';
  gf.innerHTML=h+'<span class="rv"></span>';
  var cells=gj.querySelectorAll('.sq'),vals=gj.querySelectorAll('.rv'),fcells=gf.querySelectorAll('.sq');
  function q(sel){return fig.querySelector(sel)}
  // k = number of Jacobi rows shown (0..N+1); the forward strip shows k-1 cells.
  function draw(k){
    cur=k;
    each(cells,function(el){
      var r=+el.getAttribute('data-s'),c2=+el.getAttribute('data-t'),e;
      if(r>=k){el.className='sq';return}
      e=data.rows[r][c2];
      if(e===0)el.className='sq exact';
      else{el.className='sq err';el.style.setProperty('--e',Math.max(0.1,Math.min(1,Math.pow(e/data.max,0.55))).toFixed(3))}
    });
    each(vals,function(el){
      var r=+el.getAttribute('data-s'),m=0,i;
      if(r>=k){el.textContent='';return}
      for(i=0;i<N;i++)m=Math.max(m,data.rows[r][i]);
      el.textContent=fmt(m);
    });
    var f=Math.max(0,Math.min(N,k-1));
    each(fcells,function(el){el.className='sq'+(+el.getAttribute('data-t')<f?' exact':'')});
    var sw=Math.max(0,k-1);
    q('.jr').textContent=sw;q('.je').textContent=Math.min(N,sw);q('.jc').textContent=k*N;
    q('.fs').textContent=f;q('.fe').textContent=f;q('.fc').textContent=f;
  }
  function recompute(){data=solveToy(+rho.value);fig.querySelector('.orho').textContent=(+rho.value).toFixed(2);draw(cur)}
  rho.addEventListener('input',recompute);
  recompute();
  player(fig,draw,N+1,420);
})();
''')

# ---------------------------------------------------------------- Figure 3: how a standard model, FBT and MoLT-KV read
def _panel3(m, title, tail):
    return ('<div class="panel" data-m="%s"><h4>%s</h4><div class="wire"></div>'
            '<div class="count">New token traverses the stack <b class="trav">–</b>×%s</div></div>') % (m, title, tail)


fig('loop-read', 'Two ways to read within the same class', r'''
svg text.kv{font-size:9.5px}
.wp,.w-gate,.w-membar.own{transition:opacity .3s}
.w-cell{fill:var(--bg);stroke:var(--rule)}
.w-cell.nc{stroke:var(--ink);transition:fill .25s}
.w-cell.nc.on{fill:var(--hop-soft)}
.w-att{color:var(--ink);opacity:.16}
.w-att.on{opacity:1}
.w-tok{color:var(--muted);opacity:.2}
.w-tok polyline{stroke-dasharray:3 3}
.w-tok.on{opacity:1}
.w-disc{color:var(--muted)}
.w-state{color:var(--hop);opacity:.16}
.w-state polyline{stroke-width:3}
.w-state.on{opacity:1}
.w-gate{opacity:.16}
.w-gate.on{opacity:1}
.w-gate circle{fill:var(--surface);stroke:var(--hop);stroke-width:1.5}
.w-gate text{fill:var(--hop);font-size:12px}
.w-mem{color:var(--solve);opacity:.16}
.w-mem polyline{stroke-width:2}
.w-mem.on{opacity:1}
.w-membar{fill:var(--solve-soft);stroke:var(--solve)}
.w-membar.own{stroke-dasharray:4 3;opacity:.16}
.w-membar.own.on{opacity:1}
''', '''
<div class="fig figw">
<header>''' + PLAY + '''</header>
<div class="panels">
''' + _panel3('std', 'Standard transformer: only a token returns', ' · prefix caches <var>L</var> layers of KV')
    + _panel3('fbt', 'FBT: previous top state → input', ' · prefix caches <var>L</var> layers of KV (unchanged)')
    + _panel3('molt', 'MoLT-KV: earlier final outputs → every layer', ' · prefix caches <var>L</var> layers of memory KV (1× total)') + '''
</div>
</div>
''', r'''
(function(){
  var ARIA={std:'Standard transformer: the new token traverses the stack once and reads prefix KV at each layer; only the sampled token returns to the bottom and the top state is discarded',
    molt:'MoLT-KV: final outputs of earlier positions go into memory, every layer of the new token reads memory, one traversal',
    fbt:'Full-bandwidth: the previous position\'s top state is gated with the sampled token and enters the bottom of the new token, one traversal'};
  var TOTAL={std:5,fbt:5,molt:6};
  function wire(m){
    var cx=[66,166,266],i,l;
    function yT(q){return 188-(q-1)*32}
    function yc(q){return yT(q)+12}
    var s='<svg viewBox="0 0 348 264" role="img" aria-label="'+ARIA[m]+'">';
    for(i=0;i<3;i++)for(l=1;l<=4;l++){
      s+='<rect class="w-cell'+(i===2?' nc':'')+'" x="'+(cx[i]-30)+'" y="'+yT(l)+'" width="60" height="24" rx="3"'+(i===2?' data-l="'+l+'"':'')+'/>';
      if(i<2&&m!=='molt')s+='<text class="kv" x="'+cx[i]+'" y="'+(yc(l)+3.5)+'" text-anchor="middle">KV</text>';
    }
    s+='<text x="6" y="'+(yc(1)+4)+'">ℓ=1</text><text x="6" y="'+(yc(4)+4)+'">ℓ=L</text>';
    s+='<text x="66" y="260" text-anchor="middle">t−2</text><text x="166" y="260" text-anchor="middle">t−1</text><text class="lbl" x="266" y="260" text-anchor="middle">t (new)</text>';
    // The sampled token: every model has it.
    var y0=m==='molt'?44:92;
    if(m==='fbt')s+=pl([[174,y0],[174,26],[334,26],[334,246],[266,246],[266,238]],'w-tok',1,true);
    else s+=pl([[174,y0],[174,26],[334,26],[334,246],[266,246],[266,214]],'w-tok',1);
    s+='<text x="254" y="20" text-anchor="middle">sampled token</text>';
    if(m!=='molt')for(l=1;l<=4;l++)s+=pl([[198,yc(l)],[234,yc(l)]],'w-att',null,false,l);
    if(m==='std'){
      s+='<g class="wp w-disc"><polyline points="150,92 150,76"/></g><text x="150" y="71" text-anchor="middle">✕</text><text x="140" y="71" text-anchor="end">h discarded</text>';
    }
    if(m==='molt'){
      s+='<rect class="w-membar" x="36" y="44" width="160" height="18" rx="3"/><text class="lbl" x="116" y="57" text-anchor="middle">memory KV (j &lt; t)</text>';
      s+=pl([[66,92],[66,63]],'w-mem',1)+pl([[166,92],[166,63]],'w-mem',1);
      s+=pl([[196,53],[216,53],[216,200]],'w-mem',1,true);
      for(l=1;l<=4;l++)s+=pl([[216,yc(l)],[234,yc(l)]],'w-mem',null,false,l);
      s+='<rect class="w-membar own" data-s="6" x="236" y="44" width="60" height="18" rx="3"/>'+pl([[266,92],[266,63]],'w-mem',6);
    }
    if(m==='fbt'){
      s+=pl([[188,92],[188,40],[320,40],[320,228],[276,228]],'w-state',1);
      s+='<g class="wp w-state" data-s="1"><polyline points="266,219 266,213"/></g>';
      s+='<g class="w-gate" data-s="1"><circle cx="266" cy="228" r="9"/><text x="266" y="232" text-anchor="middle">⊗</text></g>';
      s+='<text class="lbl" x="254" y="57" text-anchor="middle">top state · D-dim</text>';
    }
    return s+'</svg>';
  }
  function wireSet(panel,m,k){
    var lay=Math.max(0,Math.min(4,k-1));
    each(panel.querySelectorAll('[data-s]'),function(el){el.classList.toggle('on',+el.getAttribute('data-s')<=k)});
    each(panel.querySelectorAll('[data-l]'),function(el){el.classList.toggle('on',+el.getAttribute('data-l')<=lay)});
    panel.querySelector('.trav').textContent=k>=2?1:0;
  }
  var fig=root.querySelector('.figw'),panels=fig.querySelectorAll('.panel');
  each(panels,function(p){p.querySelector('.wire').innerHTML=wire(p.getAttribute('data-m'))});
  function drawPanel(p,k){var m=p.getAttribute('data-m');wireSet(p,m,Math.min(k,TOTAL[m]))}
  each(panels,function(p){drawPanel(p,6)});
  panelPlayer(fig,panels,drawPanel,6,360);
})();
''')

# ---------------------------------------------------------------- Figure 4: the paths from theta to the loss, by hop count
_HOPF = [U3 + ' ' + dF(3),
         U3 + ' (' + Jm('32') + ' ' + dF(2) + ' + ' + Jm('31') + ' ' + dF(1) + ')',
         U3 + ' ' + Jm('32') + ' ' + Jm('21') + ' ' + dF(1)]
_HOPK = ['0 hops', '1 hop', '2 hops']
_HOPW = ['Treats <var>z</var><sub>1</sub>, <var>z</var><sub>2</sub> as constants. Teaches position 3 how to <strong>read</strong> the existing state.',
         'Teaches positions 1 and 2 what to <strong>write</strong> so that the loss at position 3 goes down.',
         'Teaches position 1 how to write so that position 2 can write something useful for position 3.']

fig('loop-hops', 'Paths from theta to the loss at position 3', r'''
.edge{color:var(--ink);transition:opacity .3s,color .3s}
.edge.dim{opacity:.13}
.edge.hot{color:var(--hop)}
.node{fill:var(--surface);stroke:var(--ink);stroke-width:1.4}
.dot{fill:var(--hop);stroke:var(--surface);stroke-width:1.5}
.hop-svg{max-width:560px;margin:0 auto}
.hops{list-style:none;padding:0;margin:12px 0 0;display:grid;gap:6px}
.hops li{display:grid;grid-template-columns:3.6em minmax(0,1fr);gap:4px 10px;padding:8px 10px;border:1px solid var(--rule);border-radius:4px;margin:0;font-size:.92rem;transition:opacity .3s,border-color .3s}
.hops li .k{font-family:var(--font-mono);font-size:12px;color:var(--muted);padding-top:4px}
.hops li .f{overflow-x:auto;padding-bottom:1px}
.hops li .w{grid-column:2;color:var(--muted);line-height:1.6}
.hops li.dim{opacity:.3}
.hops li.hot{border-color:var(--hop)}
''', '''
<div class="fig fig3">
<header><div class="seg" role="group" aria-label="Choose hop count">'''
    + ''.join('<button type="button" data-h="%s" aria-pressed="%s">%s</button>' % (h, 'true' if i == 0 else 'false', lab)
              for i, (h, lab) in enumerate([('all', 'All'), ('0', '0 hops'), ('1', '1 hop'), ('2', '2 hops')])) + '''</div></header>
<div class="hop-svg"></div>
<ul class="hops">'''
    + ''.join('<li data-h="%d"><span class="k">%s</span><span class="f"><span class="mth">%s</span></span><span class="w">%s</span></li>' % (i, _HOPK[i], _HOPF[i], _HOPW[i])
              for i in range(3)) + '''</ul>
</div>
''', r'''
(function(){
  var fig=root.querySelector('.fig3'),box=fig.querySelector('.hop-svg');
  var E={
    t1:{a:[157,40],b:[74,108]},t2:{a:[170,47],b:[170,102]},t3:{a:[183,40],b:[266,108]},
    '21':{a:[79,122],b:[150,122]},'32':{a:[189,122],b:[260,122]},
    '31':{a:[68,139],c:[170,200],b:[271,139]},L:{a:[299,122],b:[336,122]}
  };
  function ept(e,u){
    if(e.c){var v=1-u;return [v*v*e.a[0]+2*u*v*e.c[0]+u*u*e.b[0],v*v*e.a[1]+2*u*v*e.c[1]+u*u*e.b[1]]}
    return [e.a[0]+(e.b[0]-e.a[0])*u,e.a[1]+(e.b[1]-e.a[1])*u];
  }
  var s='<svg viewBox="0 0 380 206" role="img" aria-label="Dependency graph: theta points to z1, z2, z3; z1 points to z2 and z3; z2 points to z3; z3 points to the loss">',k,e,z=[[60,122],[170,122],[280,122]];
  for(k in E){
    e=E[k];
    s+='<g class="wp edge" data-e="'+k+'">'+(e.c
      ?'<path d="M'+e.a[0]+' '+e.a[1]+' Q'+e.c[0]+' '+e.c[1]+' '+e.b[0]+' '+e.b[1]+'"/>'+head(e.b[0],e.b[1],e.b[0]-e.c[0],e.b[1]-e.c[1])
      :'<line x1="'+e.a[0]+'" y1="'+e.a[1]+'" x2="'+e.b[0]+'" y2="'+e.b[1]+'"/>'+head(e.b[0],e.b[1],e.b[0]-e.a[0],e.b[1]-e.a[1]))+'</g>';
  }
  s+='<text x="115" y="113" text-anchor="middle">'+sub('J','21')+'</text><text x="225" y="113" text-anchor="middle">'+sub('J','32')+'</text><text x="170" y="188" text-anchor="middle">'+sub('J','31')+'</text>';
  s+='<circle class="node" cx="170" cy="30" r="16"/><text class="lbl" x="170" y="34" text-anchor="middle">θ</text>';
  for(k=0;k<3;k++)s+='<circle class="node" cx="'+z[k][0]+'" cy="'+z[k][1]+'" r="18"/><text class="lbl" x="'+z[k][0]+'" y="'+(z[k][1]+4)+'" text-anchor="middle">'+sub('z',k+1)+'</text>';
  s+='<circle class="node" cx="352" cy="122" r="15"/><text class="lbl" x="352" y="126" text-anchor="middle">'+sub('L',3)+'</text>';
  for(k=0;k<4;k++)s+='<circle class="dot" r="4.5" cx="-20" cy="-20"/>';
  box.innerHTML=s+'</svg>';

  var sets={'0':['t3','L'],'1':['t2','32','t1','31','L'],'2':['t1','21','32','L']};
  // Gradient paths, from the loss back to theta.
  var paths=[['L','t3'],['L','32','t2'],['L','31','t1'],['L','32','21','t1']];
  var active={all:[0,1,2,3],'0':[0],'1':[1,2],'2':[3]},sel='all';
  var btns=fig.querySelectorAll('.seg button'),edges=box.querySelectorAll('.edge'),rows=fig.querySelectorAll('.hops li'),dots=box.querySelectorAll('.dot');
  function pick(h){
    sel=h;
    each(btns,function(b){b.setAttribute('aria-pressed',b.getAttribute('data-h')===h?'true':'false')});
    each(edges,function(el){var on=h==='all'||sets[h].indexOf(el.getAttribute('data-e'))>=0;el.classList.toggle('dim',!on);el.classList.toggle('hot',on&&h!=='all')});
    each(rows,function(li){var m=li.getAttribute('data-h')===h;li.classList.toggle('dim',h!=='all'&&!m);li.classList.toggle('hot',m)});
  }
  each(btns,function(b){b.addEventListener('click',function(){pick(b.getAttribute('data-h'))})});
  pick('all');

  if(reduce)return;
  var seen=false,SEG=620,GAP=500;
  if('IntersectionObserver' in window)new IntersectionObserver(function(es){seen=es[es.length-1].isIntersecting},{threshold:0.2}).observe(fig);
  else seen=true;
  function frame(now){
    if(seen){
      each(dots,function(d,i){
        var p=paths[i],on=active[sel].indexOf(i)>=0,T0=p.length*SEG+GAP,u=(now%T0)/SEG,si=Math.floor(u);
        if(!on||si>=p.length){d.setAttribute('cx',-20);d.setAttribute('cy',-20);return}
        var pt=ept(E[p[si]],1-(u-si));
        d.setAttribute('cx',pt[0].toFixed(1));d.setAttribute('cy',pt[1].toFixed(1));
      });
    }
    window.requestAnimationFrame(frame);
  }
  window.requestAnimationFrame(frame);
})();
''')

# ---------------------------------------------------------------- Figure 5: the hop terms of J = aS and where truncation cuts
fig('loop-trunc', 'Toy model J = aS, n = 16', r'''
.bars{display:flex;align-items:flex-end;gap:2px;height:150px;border-bottom:1px solid var(--ink)}
.bar{flex:1 1 0;min-width:0;height:100%;display:flex;align-items:flex-end;cursor:pointer}
.bar i{display:block;width:100%;min-height:1px;border-radius:3px 3px 0 0;background:var(--solve);transition:height .25s}
.bar.drop i{background:repeating-linear-gradient(135deg,var(--hop) 0 3px,var(--hop-soft) 3px 6px)}
.bar.sel i{outline:2px solid var(--ink);outline-offset:1px}
.bar.cut{border-right:1px dashed var(--ink);margin-right:2px;padding-right:2px}
.bar.end{cursor:default;align-items:flex-end;justify-content:center;font-family:var(--font-mono);font-size:10px;color:var(--muted);padding-bottom:2px}
.axis{display:flex;gap:2px;font-family:var(--font-mono);font-size:10px;color:var(--muted);margin-top:3px}
.axis span{flex:1 1 0;text-align:center;min-width:0}
''', '''
<div class="fig fig4">
<div class="presets">
<div class="seg gain" role="group" aria-label="Per-hop gain presets">'''
    + ''.join('<button type="button" data-a="%s" aria-pressed="false">%s</button>' % (a, lab)
              for a, lab in [('0.5', 'fast decay'), ('0.95', 'slow decay'), ('1.2', 'explosion')]) + '''</div>
<div class="seg reg" role="group" aria-label="Training setup presets">'''
    + ''.join('<button type="button" data-k="%d" aria-pressed="false">%s · <var>K</var>=%d</button>' % (k, lab, k)
              for k, lab in enumerate(['detach', '2 passes', '3 passes'])) + '''</div>
</div>
<div class="sliders">
<label for="sa"><span>Per-hop gain <var>a</var> = <output class="oa" for="sa">0.70</output></span><input id="sa" class="sa" type="range" min="0.3" max="1.3" step="0.05" value="0.7"></label>
<label for="sk"><span>Truncation <var>K</var> (keep <var>k</var> ≤ <var>K</var>) = <output class="ok" for="sk">1</output></span><input id="sk" class="sk" type="range" min="0" max="15" step="1" value="1"></label>
</div>
<div class="bars" role="img" aria-label="Size of each hop term, a to the power k, normalized to the largest term"></div>
<div class="axis"></div>
<div class="legend"><span><i class="exact"></i>kept</span><span><i class="drop"></i>truncated</span><span>bar heights are normalized to the largest term; tap a bar for its value</span></div>
<div class="readout">
<div>Share kept <span class="mth">∑<sub><var>k</var>≤<var>K</var></sub> <var>a</var><sup><var>k</var></sup> / ∑<sub><var>k</var>&lt;<var>n</var></sub> <var>a</var><sup><var>k</var></sup></span><b class="rKeep">–</b></div>
<div>Selected term<b class="rSel">–</b></div>
<div>Spectral radius of <var>J</var><b>0</b></div>
</div>
</div>
''', r'''
(function(){
  var fig=root.querySelector('.fig4'),n=16,sa=fig.querySelector('.sa'),sk=fig.querySelector('.sk'),bars=fig.querySelector('.bars'),axis=fig.querySelector('.axis'),sel=1,k;
  var hb='',ha='';
  for(k=0;k<n;k++){hb+='<div class="bar" data-k="'+k+'"><i></i></div>';ha+='<span>'+k+'</span>'}
  bars.innerHTML=hb+'<div class="bar end">0</div>';axis.innerHTML=ha+'<span>n</span>';
  var els=bars.querySelectorAll('.bar[data-k]'),ga=fig.querySelectorAll('.gain button'),gk=fig.querySelectorAll('.reg button');
  function draw(){
    var a=+sa.value,K=+sk.value,v=[],mx=0,tot=0,keep=0,i;
    for(i=0;i<n;i++){v[i]=Math.pow(a,i);mx=Math.max(mx,v[i]);tot+=v[i];if(i<=K)keep+=v[i]}
    each(els,function(el,j){
      el.firstChild.style.height=(v[j]/mx*100)+'%';
      el.className='bar'+(j>K?' drop':'')+(j===sel?' sel':'')+(j===K&&K<n-1?' cut':'');
    });
    fig.querySelector('.oa').textContent=a.toFixed(2);fig.querySelector('.ok').textContent=K;
    fig.querySelector('.rKeep').textContent=(keep/tot*100).toFixed(1)+'%';
    fig.querySelector('.rSel').textContent='k = '+sel+' · '+fmt(v[sel]);
    each(ga,function(b){b.setAttribute('aria-pressed',Math.abs(+b.getAttribute('data-a')-a)<1e-9?'true':'false')});
    each(gk,function(b){b.setAttribute('aria-pressed',+b.getAttribute('data-k')===K?'true':'false')});
  }
  sa.addEventListener('input',draw);sk.addEventListener('input',draw);
  each(els,function(el){
    function choose(){sel=+el.getAttribute('data-k');draw()}
    el.addEventListener('click',choose);el.addEventListener('pointerenter',choose);
  });
  each(ga,function(b){b.addEventListener('click',function(){sa.value=b.getAttribute('data-a');draw()})});
  each(gk,function(b){b.addEventListener('click',function(){sk.value=b.getAttribute('data-k');draw()})});
  draw();
})();
''')

# ---------------------------------------------------------------- Figure 6: one draft-and-verify loop, five draft sources
fig('loop-draft', 'One loop, five draft sources', r'''
.draft-svg{max-width:620px}
.d-tok{fill:var(--bg);stroke:var(--rule);stroke-width:1.4;transition:fill .25s,stroke .25s,opacity .25s}
.d-tok.ctx{fill:var(--surface);stroke:var(--ink)}
.d-tok.empty{stroke-dasharray:3 3}
.d-tok.guess{fill:var(--hop-soft);stroke:var(--hop)}
.d-tok.ok{fill:var(--solve);stroke:var(--solve)}
.d-tok.rej{opacity:.55}
svg text.d-lab{font-size:10.5px;fill:var(--ink)}
svg text.d-lab.inv{fill:var(--surface)}
svg text.d-title{font-family:var(--font-head);font-size:11.5px;fill:var(--ink)}
.d-src{color:var(--hop);opacity:.13;transition:opacity .25s}
.d-src.on{opacity:1}
.d-src path{stroke:currentColor;stroke-width:1.5;fill:none}
.d-feat{color:var(--solve)}
.d-node{fill:var(--surface);stroke:var(--solve);stroke-width:1.5}
.d-fsq{fill:var(--hop-soft);stroke:var(--hop);stroke-width:1.2;opacity:.13;transition:opacity .25s}
.d-fsq.on{opacity:1}
.d-box{fill:var(--hop-soft);stroke:var(--hop);stroke-width:1.2}
.d-ghost{fill:none;stroke:var(--hop);stroke-width:1.2;stroke-dasharray:3 3}
.d-band{fill:var(--bg);stroke:var(--rule);transition:fill .25s,stroke .25s}
.d-band.on{fill:var(--solve-soft);stroke:var(--solve)}
svg text.d-bandt{transition:fill .25s}
svg text.d-bandt.on{fill:var(--ink)}
''', '''
<div class="fig figd">
<header>''' + PLAY + '''<div class="seg" role="group" aria-label="Choose the draft source">'''
    + ''.join('<button type="button" data-k="%s" aria-pressed="%s">%s</button>' % (k, 'true' if i == 0 else 'false', lab)
              for i, (k, lab) in enumerate([('sm', 'Small model'), ('medusa', 'Medusa'), ('eagle', 'EAGLE'), ('dflash', 'DFlash'), ('jacobi', 'Jacobi')])) + '''</div></header>
<div class="draft-svg"></div>
<div class="count">Parallel passes of the target model: <b class="d-v">–</b> · tokens confirmed this round: <b class="d-n">–</b></div>
<div class="readout txt"><div>Cost of drafting<b class="d-cost">–</b></div><div>Inside the draft<b class="d-in">–</b></div></div>
<div class="legend"><span><i class="exact"></i>confirmed</span><span><i class="guess"></i>draft (a guess)</span><span><i></i>rejected</span></div>
</div>
''', r'''
(function(){
  var SRC={sm:{lab:'Draft source: a separate small model, one token at a time',cost:'5 small-model forward passes',inn:'one at a time, self-consistent'},
    medusa:{lab:'Draft source: 5 heads on the last hidden state h',cost:'almost none: 5 heads fire at once',inn:'each head guesses alone'},
    eagle:{lab:'Draft source: a small head, feature by feature',cost:'5 small-head forward passes',inn:'one at a time, self-consistent'},
    dflash:{lab:'Draft source: block-diffusion drafter on target features',cost:'1 drafter forward pass',inn:'all at once, positions see each other'},
    jacobi:{lab:'Draft source: the target model\'s previous iterate',cost:'none: no extra model',inn:'from the last round, poor at first'}};
  var fig=root.querySelector('.figd'),box=fig.querySelector('.draft-svg'),btns=fig.querySelectorAll('.seg button'),btn=fig.querySelector('.play');
  var order=['sm','medusa','eagle','dflash','jacobi'],SEQ={sm:1,eagle:1},LAST=7,TY=96,cur='sm',timer=null;
  function X(i){return 22+i*37}
  function down(i,y0,st){return pl([[X(i),y0],[X(i),TY-2]],'d-src',st)}
  function build(k){
    var s='<svg viewBox="0 0 340 148" role="img" aria-label="A row of nine tokens: the first four are existing context and the last five are draft slots; the draft source is drawn above and the target model\'s parallel verification below">',i,j,xm;
    s+='<text class="d-title" x="4" y="13">'+SRC[k].lab+'</text>';
    s+='<rect class="d-band" x="'+(X(4)-17)+'" y="126" width="'+(X(8)-X(4)+34)+'" height="18" rx="4"/><text class="d-bandt" x="'+X(6)+'" y="139" text-anchor="middle">target · 1 parallel pass</text>';
    if(k==='sm'){
      for(j=0;j<5;j++){i=3+j;xm=(X(i)+X(i+1))/2;s+='<g class="wp d-src" data-s="'+(j+1)+'"><path d="M'+X(i)+' '+(TY-2)+' Q'+xm+' '+(TY-62)+' '+X(i+1)+' '+(TY-2)+'"/>'+head(X(i+1),TY-2,X(i+1)-xm,60)+'</g>'}
    }else if(k==='medusa'||k==='eagle'){
      s+=pl([[X(3),TY-2],[X(3),58]],'d-feat',null,true)+'<circle class="d-node" cx="'+X(3)+'" cy="48" r="10"/><text class="lbl" x="'+X(3)+'" y="52" text-anchor="middle">h</text>';
      if(k==='medusa')for(j=0;j<5;j++)s+=pl([[X(3)+9,53],[X(4+j),TY-2]],'d-src',1);
      else for(j=0;j<5;j++){
        i=4+j;
        s+=pl([[X(i-1)+(j===0?10:8),48],[X(i)-8,48]],'d-src',j+1)+'<rect class="d-fsq" data-s="'+(j+1)+'" x="'+(X(i)-7)+'" y="41" width="14" height="14" rx="2"/>'+down(i,56,j+1);
      }
    }else if(k==='dflash'){
      for(i=0;i<4;i++)s+=pl([[X(i),TY-2],[X(i),46]],'d-feat',null,true);
      s+=pl([[X(0),46],[X(4)-17,46]],'d-feat')+'<text x="'+X(1)+'" y="39" text-anchor="middle">h → K/V</text>';
      s+='<rect class="d-box" x="'+(X(4)-17)+'" y="33" width="'+(X(8)-X(4)+34)+'" height="26" rx="5"/><text class="lbl" x="'+X(6)+'" y="50" text-anchor="middle">drafter</text>';
      for(j=0;j<5;j++)s+=down(4+j,59,1);
    }else{
      s+='<text x="'+(X(4)-18)+'" y="54" text-anchor="end">previous</text>';
      for(j=0;j<5;j++)s+='<rect class="d-ghost" x="'+(X(4+j)-12)+'" y="40" width="24" height="20" rx="4"/>'+down(4+j,60,1);
    }
    for(i=0;i<9;i++)s+='<rect class="d-tok '+(i<4?'ctx':'empty')+'" data-i="'+i+'" x="'+(X(i)-12)+'" y="'+TY+'" width="24" height="20" rx="4"/>'+(i>=4?'<text class="d-lab" data-i="'+i+'" x="'+X(i)+'" y="'+(TY+14)+'" text-anchor="middle"></text>':'');
    return s+'</svg>';
  }
  function show(k){
    each(box.querySelectorAll('[data-s]'),function(el){el.classList.toggle('on',+el.getAttribute('data-s')<=k)});
    each(box.querySelectorAll('.d-tok'),function(el){
      var i=+el.getAttribute('data-i'),j=i-4,c;
      if(i<4)return;
      c=k<(SEQ[cur]?j+1:1)?'empty':k<LAST?'guess':j<=3?'ok':'rej';
      el.setAttribute('class','d-tok '+c);
      var lab=box.querySelector('.d-lab[data-i="'+i+'"]');
      lab.textContent=c==='empty'?'':c==='guess'?'?':j<3?'✓':j===3?'+1':'✗';
      lab.setAttribute('class','d-lab'+(c==='ok'?' inv':''));
    });
    each(box.querySelectorAll('.d-band, .d-bandt'),function(el){el.classList.toggle('on',k>=LAST-1)});
    fig.querySelector('.d-v').textContent=k>=LAST-1?1:0;
    fig.querySelector('.d-n').textContent=k>=LAST?4:0;
  }
  function select(k){
    cur=k;box.innerHTML=build(k);
    each(btns,function(b){b.setAttribute('aria-pressed',b.getAttribute('data-k')===k?'true':'false')});
    fig.querySelector('.d-cost').textContent=SRC[k].cost;fig.querySelector('.d-in').textContent=SRC[k].inn;
  }
  function run(k,tour){
    if(timer){clearInterval(timer);timer=null}
    select(k);
    if(reduce){show(LAST);return}
    var tick=0;show(0);btn.textContent='Replay';
    timer=setInterval(function(){
      tick++;
      if(tick<=LAST){show(tick);return}
      if(tick<LAST+3)return;
      clearInterval(timer);timer=null;
      var nx=order.indexOf(k)+1;
      if(tour&&nx<order.length)run(order[nx],true);
    },430);
  }
  each(btns,function(b){b.addEventListener('click',function(){run(b.getAttribute('data-k'),false)})});
  btn.addEventListener('click',function(){run(order[0],true)});
  select('sm');show(LAST);
  if(io){pending.push({el:fig,fn:function(){run(order[0],true)}});io.observe(fig)}
})();
''')

# ---------------------------------------------------------------- Figure 7: passes needed to verify a drafted block exactly
def _panel7(k, title):
    return ('<div class="panel" data-k="%s"><h4>%s</h4><div class="ver"></div>'
            '<div class="count">Passes run: <b class="v-p">–</b> · confirmed exactly: <b class="v-n">–</b> / 6</div></div>') % (k, title)


fig('loop-verify', 'Passes needed to verify 6 draft tokens exactly', r'''
.ver{display:grid;grid-template-columns:3.9em repeat(6,minmax(0,1fr));gap:3px;max-width:250px;align-items:center}
.ver .rl{font-family:var(--font-mono);font-size:10.5px;color:var(--muted);white-space:nowrap}
''', '''
<div class="fig figv">
<header>''' + PLAY + '''</header>
<div class="panels">
''' + _panel7('std', '(a) Standard transformer')
    + _panel7('fb', '(b) FBT, MoLT-KV: one hop per token')
    + _panel7('blk', '(c) Coarsened recurrence: the whole draft in one block') + '''
</div>
<div class="legend"><span><i class="exact"></i>exact</span><span><i class="approx"></i>approximate: the state it used is not exact yet</span><span><i></i>not computed</span></div>
</div>
''', r'''
(function(){
  var fig=root.querySelector('.figv'),panels=fig.querySelectorAll('.panel'),M=6;
  each(panels,function(p){
    var rows=p.getAttribute('data-k')==='fb'?M:1,h='',r,c;
    for(r=1;r<=rows;r++){h+='<span class="rl">pass '+r+'</span>';for(c=0;c<M;c++)h+='<span class="sq" data-r="'+r+'" data-c="'+c+'"></span>'}
    p.querySelector('.ver').innerHTML=h;
  });
  function drawPanel(p,k){
    var fb=p.getAttribute('data-k')==='fb',passes=Math.min(k,fb?M:1);
    each(p.querySelectorAll('.sq'),function(el){
      var r=+el.getAttribute('data-r'),c=+el.getAttribute('data-c');
      if(r>passes){el.className='sq';return}
      if(!fb||c<r)el.className='sq exact';
      else{el.className='sq err';el.style.setProperty('--e','.45')}
    });
    p.querySelector('.v-p').textContent=passes;
    p.querySelector('.v-n').textContent=fb?passes:(passes?M:0);
  }
  each(panels,function(p){drawPanel(p,M)});
  panelPlayer(fig,panels,drawPanel,M,520);
})();
''')

# ---------------------------------------------------------------- Figure 8: the recurrence coarsened into blocks
fig('loop-coarse', 'Coarsening the recurrence (12 positions)', r'''
.coarse-svg{max-width:720px}
.c-block{fill:var(--bg);stroke:var(--rule)}
.c-in{stroke:var(--muted);stroke-width:1.1}
.figc .l-fb path{stroke-width:2}
.l-node.draft{fill:var(--surface);stroke:var(--hop);stroke-dasharray:3 2.5}
.l-node.off{opacity:.3}
.c-note{min-height:1.5em;margin:2px 0 0}
''', '''
<div class="fig figc">
<header><div class="seg" role="group" aria-label="Choose block length">'''
    + ''.join('<button type="button" data-b="%s" aria-pressed="%s">%s</button>'
              % (b, 'true' if b == '3' else 'false', 'variable' if b == 'var' else '<var>B</var>=' + b)
              for b in ['1', '2', '3', '4', '6', '12', 'var']) + '''</div></header>
<div class="coarse-svg"></div>
<div class="count c-note">&nbsp;</div>
<div class="readout">
<div>Blocks<b class="c-m">–</b></div>
<div>Hops (block boundaries)<b class="c-h">–</b></div>
<div>Confirmed per pass, at most<b class="c-v">–</b></div>
</div>
</div>
''', r'''
// "variable" plays draft-and-accept decoding with B_max = 4.
(function(){
  var fig=root.querySelector('.figc'),box=fig.querySelector('.coarse-svg'),btns=fig.querySelectorAll('.seg button'),note=fig.querySelector('.c-note'),n=12,BMAX=4,VAR=[3,1,4,2,2],timer=null;
  function X(i){return 20+i*27.3}
  // h = half-steps in variable mode: even = draft shown for the next block, odd = that block committed.
  function draw(v,h){
    var bl=[],i,b,start=0,centers=[],s='<svg viewBox="0 30 340 88" role="img" aria-label="Twelve positions in a row, grouped into blocks: neighbours inside a block are linked, and feedback arrows connect consecutive blocks">';
    var isVar=v==='var',done,dStart=-1,dEnd=-1;
    if(isVar)bl=VAR;else for(i=0;i<n/+v;i++)bl.push(+v);
    done=isVar?Math.min(bl.length,Math.ceil(h/2)):bl.length;
    for(b=0;b<done;b++){
      var x0=X(start)-12,x1=X(start+bl[b]-1)+12;
      s+='<rect class="c-block" x="'+x0.toFixed(1)+'" y="62" width="'+(x1-x0).toFixed(1)+'" height="32" rx="10"/>';
      centers.push((x0+x1)/2);
      for(i=start;i<start+bl[b]-1;i++)s+='<line class="c-in" x1="'+(X(i)+8).toFixed(1)+'" y1="78" x2="'+(X(i+1)-8).toFixed(1)+'" y2="78"/>';
      start+=bl[b];
    }
    if(isVar&&h%2===0&&done<bl.length){dStart=start;dEnd=Math.min(n,start+BMAX)}
    for(b=1;b<done;b++){
      var a=centers[b-1],c=centers[b],hh=Math.min(44,16+0.3*(c-a));
      s+='<g class="wp l-fb"><path d="M'+a.toFixed(1)+' 62 Q'+((a+c)/2).toFixed(1)+' '+(62-hh).toFixed(1)+' '+c.toFixed(1)+' 62"/>'+head(c,62,(c-a)/2,hh)+'</g>';
    }
    for(i=0;i<n;i++)s+='<circle class="l-node '+(i<start?'on':i>=dStart&&i<dEnd?'draft':'off')+'" cx="'+X(i).toFixed(1)+'" cy="78" r="8"/><text x="'+X(i).toFixed(1)+'" y="111" text-anchor="middle">'+(i+1)+'</text>';
    box.innerHTML=s+'</svg>';
    fig.querySelector('.c-m').textContent=done;
    fig.querySelector('.c-h').textContent=Math.max(0,done-1);
    fig.querySelector('.c-v').textContent=isVar?'4 tokens':v+(v==='1'?' token':' tokens');
    if(!isVar)note.innerHTML='&nbsp;';
    else{
      var rd=Math.min(bl.length,Math.floor(h/2)+1),st=0;
      for(i=0;i<rd-1;i++)st+=bl[i];
      note.textContent='Round '+rd+' · '+Math.min(BMAX,n-st)+' positions in one pass · kept '+(h%2===1||h>=2*bl.length?bl[rd-1]:'…');
    }
    each(btns,function(bt){bt.setAttribute('aria-pressed',bt.getAttribute('data-b')===v?'true':'false')});
  }
  function pick(v){
    if(timer){clearInterval(timer);timer=null}
    if(v!=='var'||reduce){draw(v,2*VAR.length-1);return}
    var h=0;draw(v,0);
    timer=setInterval(function(){h++;draw(v,h);if(h>=2*VAR.length-1){clearInterval(timer);timer=null}},620);
  }
  each(btns,function(bt){bt.addEventListener('click',function(){pick(bt.getAttribute('data-b'))})});
  draw('3',0);
})();
''')

# ---------------------------------------------------------------- Figure 9: the toy experiment, accuracy by position
_PKEY = dict(a=['s1', 's2', 's3', 's3 dash'], b=['s1', 's2', 's2 dash', 's3'])
_PNAME = dict(a=['B = 1, 2, 4', 'B = 8', 'B = 16 (no feedback)', 'B = 16, 16× the steps'],
              b=['2 passes, detached', '2 passes, open gradient', '2 passes, 3 on 10% of steps', '3 passes, open gradient'])
_PTITLE = dict(a='(a) Exact training at different block lengths', b='(b) Truncated training, decoded as a 16-step recurrence')
_PARIA = dict(a='Line chart: accuracy by position under exact training at different block lengths. Use the left and right arrow keys to read one position at a time.',
              b='Line chart: accuracy by position when models from truncated training are decoded as a 16-step recurrence. Use the left and right arrow keys to read one position at a time.')


def _panel9(k):
    keys = ''.join('<span><i class="lk %s"></i>%s</span>' % (_PKEY[k][i], n) for i, n in enumerate(_PNAME[k]))
    return ('<div class="panel" data-k="%s"><h4>%s</h4><div class="legend lkeys">%s</div>'
            '<div class="plot" tabindex="0" role="group" aria-label="%s"></div><div class="p-tip" aria-live="polite"></div></div>') % (k, _PTITLE[k], keys, _PARIA[k])


fig('loop-toy', 'Toy experiment: accuracy by position', r'''
.legend.lkeys{margin:0 0 6px;gap:3px 14px}
.legend i.lk{width:18px;height:0;border:0;border-top:2px solid;border-radius:0;background:none;margin-right:6px;vertical-align:middle}
.legend i.lk.s1,.p-tip i.lk.s1{border-top-color:var(--s1)}.legend i.lk.s2,.p-tip i.lk.s2{border-top-color:var(--s2)}.legend i.lk.s3,.p-tip i.lk.s3{border-top-color:var(--s3)}
.legend i.lk.dash{border-top-style:dashed}
.plot{position:relative}
.plot:focus-visible{outline:2px solid var(--hop);outline-offset:3px}
.plot svg{width:100%;height:auto;display:block;touch-action:pan-y;cursor:crosshair}
.p-grid{stroke:var(--rule);stroke-width:1}
.p-chance{stroke:var(--muted);stroke-width:1}
.p-line{fill:none;stroke-width:2;stroke-linejoin:round;stroke-linecap:round}
.p-line.dash{stroke-dasharray:5 4;stroke-linecap:butt}
.p-line.s1{stroke:var(--s1)}.p-line.s2{stroke:var(--s2)}.p-line.s3{stroke:var(--s3)}
.p-end,.p-dot{stroke:var(--surface);stroke-width:2}
.p-end.s1,.p-dot.s1{fill:var(--s1)}.p-end.s2,.p-dot.s2{fill:var(--s2)}.p-end.s3,.p-dot.s3{fill:var(--s3)}
.p-leader{stroke:var(--muted);stroke-width:1}
.p-cross{stroke:var(--ink);stroke-width:1;opacity:.45}
.p-tip{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:1px 12px;font-size:12px;line-height:1.5;color:var(--muted);margin-top:4px}
.p-tip .hd{grid-column:1 / -1;font-family:var(--font-mono);font-size:11px}
.p-tip b{color:var(--ink);font-variant-numeric:tabular-nums;margin-right:5px}
.p-tip i.lk{display:inline-block;width:14px;height:0;border-top:2px solid;margin-right:5px;vertical-align:middle}
''', '''
<div class="fig figp">
<div class="panels">
''' + _panel9('a') + _panel9('b') + '''
</div>
</div>
''', r'''
// Static lines; a crosshair picks a position and the readout under the plot lists every series there.
// The readout rests on the last position.
(function(){
  var TOY=«TOY»;
  var PD={a:['B ≤ 4','B = 8','B = 16','16× steps'],b:['2 · det.','2 · open','2 + 10%','3 · open']};
  var fig=root.querySelector('.figp');
  var KEYS={a:['s1','s2','s3','s3 dash'],b:['s1','s2','s2 dash','s3']};
  each(fig.querySelectorAll('.panel'),function(p){
    var k=p.getAttribute('data-k'),data=TOY[k],box=p.querySelector('.plot'),tip=p.querySelector('.p-tip'),names=[];
    each(p.querySelectorAll('.lkeys span'),function(sp){names.push(sp.textContent)});
    var W=340,H=204,L=28,R=86,Tp=12,Bm=38,pw=W-L-R,ph=H-Tp-Bm,n=data[0].length,i,j;
    function X(i){return L+pw*i/(n-1)}
    function Y(v){return Tp+ph*(1-v)}
    var s='<svg viewBox="0 0 '+W+' '+H+'" aria-hidden="true">';
    [0,0.5,1].forEach(function(v){s+='<line class="p-grid" x1="'+L+'" x2="'+(L+pw)+'" y1="'+Y(v)+'" y2="'+Y(v)+'"/><text x="'+(L-6)+'" y="'+(Y(v)+4)+'" text-anchor="end">'+v+'</text>'});
    s+='<line class="p-chance" x1="'+L+'" x2="'+(L+pw)+'" y1="'+Y(1/6).toFixed(1)+'" y2="'+Y(1/6).toFixed(1)+'"/><text x="'+(L+4)+'" y="'+(Y(1/6)-4).toFixed(1)+'">chance</text>';
    [1,4,8,12,16].forEach(function(v){s+='<text x="'+X(v-1).toFixed(1)+'" y="'+(Tp+ph+15)+'" text-anchor="middle">'+v+'</text>'});
    s+='<text x="'+(L+pw/2)+'" y="'+(H-6)+'" text-anchor="middle">position</text>';
    for(j=0;j<data.length;j++){
      var d='M';
      for(i=0;i<n;i++)d+=(i?' L':'')+X(i).toFixed(1)+' '+Y(data[j][i]).toFixed(1);
      s+='<path class="p-line '+KEYS[k][j]+'" d="'+d+'"/>';
    }
    // End labels in text ink; labels that would collide are moved apart and tied back with a leader line.
    var ends=data.map(function(dj,jj){return {j:jj,y:Y(dj[n-1])}}).sort(function(a,b){return a.y-b.y});
    for(i=0;i<ends.length;i++)ends[i].ly=i&&ends[i].y-ends[i-1].ly<13?ends[i-1].ly+13:ends[i].y;
    var over=ends[ends.length-1].ly-(Tp+ph+2);
    if(over>0)for(i=ends.length-1;i>=0;i--){ends[i].ly=Math.min(ends[i].ly,(i<ends.length-1?ends[i+1].ly-13:Tp+ph+2))}
    ends.forEach(function(e){
      var xe=X(n-1),key=KEYS[k][e.j].split(' ')[0];
      s+='<line class="p-leader" x1="'+(xe+5)+'" y1="'+e.y.toFixed(1)+'" x2="'+(xe+13)+'" y2="'+e.ly.toFixed(1)+'"/><circle class="p-end '+key+'" cx="'+xe+'" cy="'+e.y.toFixed(1)+'" r="3.5"/><text class="lbl" x="'+(xe+16)+'" y="'+(e.ly+4).toFixed(1)+'">'+PD[k][e.j]+'</text>';
    });
    s+='<line class="p-cross" y1="'+Tp+'" y2="'+(Tp+ph)+'"/>';
    for(j=0;j<data.length;j++)s+='<circle class="p-dot '+KEYS[k][j].split(' ')[0]+'" r="3.5"/>';
    box.innerHTML=s+'</svg>';
    var svg=box.querySelector('svg'),cross=box.querySelector('.p-cross'),dots=box.querySelectorAll('.p-dot'),cur=n-1;
    function show(ix){
      cur=Math.max(0,Math.min(n-1,ix));
      cross.setAttribute('x1',X(cur));cross.setAttribute('x2',X(cur));
      cross.style.display=cur===n-1?'none':'';
      each(dots,function(dt,jj){dt.setAttribute('cx',X(cur));dt.setAttribute('cy',Y(data[jj][cur]));dt.style.display=cur===n-1?'none':''});
      while(tip.firstChild)tip.removeChild(tip.firstChild);
      var hd=document.createElement('span');hd.className='hd';hd.textContent='position '+(cur+1);tip.appendChild(hd);
      for(var jj=0;jj<data.length;jj++){
        var row=document.createElement('span'),key=document.createElement('i'),val=document.createElement('b'),nm=document.createElement('span');
        key.className='lk '+KEYS[k][jj];if(KEYS[k][jj].indexOf('dash')>=0)key.style.borderTopStyle='dashed';
        val.textContent=data[jj][cur].toFixed(2);nm.textContent=names[jj];
        row.appendChild(key);row.appendChild(val);row.appendChild(nm);tip.appendChild(row);
      }
    }
    function fromEvent(ev){var r=svg.getBoundingClientRect();show(Math.round(((ev.clientX-r.left)/r.width*W-L)/pw*(n-1)))}
    svg.addEventListener('pointermove',fromEvent);svg.addEventListener('pointerdown',fromEvent);
    svg.addEventListener('pointerleave',function(){show(n-1)});
    box.addEventListener('keydown',function(ev){if(ev.key==='ArrowLeft'){show(cur-1);ev.preventDefault()}else if(ev.key==='ArrowRight'){show(cur+1);ev.preventDefault()}});
    box.addEventListener('blur',function(){show(n-1)});
    show(n-1);
  });
})();
''')


def toy():
    """The eight series of Figure 9, from the recorded runs: accuracy by position under exact decoding, mean of 3 seeds."""
    with open(SUMMARY, encoding='utf-8') as fh:
        summary = json.load(fh)

    def by(key):
        return summary[key]['decode_by_pos']

    def mean_of(keys):
        return [round(sum(by(k)[i] for k in keys) / len(keys), 3) for i in range(len(by(keys[0])))]

    return dict(a=[mean_of(['exactB1@1000', 'exactB2@1000', 'exactB4@1000']), by('exactB8@1000'), by('exactB16@1000'), by('exactB16@16000')],
                b=[by('jac2det@1000'), by('jac2@1000'), by('jac2mix@1000'), by('jac3@1000')])


def fill(text, name):
    for key, value in C.items():
        text = text.replace('«%s»' % key, value)
    text = text.replace('«NAME»', json.dumps(name))
    if '«TOY»' in text:
        text = text.replace('«TOY»', json.dumps(toy(), separators=(',', ':')))
    assert '«' not in text, text[text.index('«'):][:40]
    return text


def page(f):
    html = '''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>%s</title>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600&family=Source+Serif+4:ital,wght@0,400;1,400&display=swap">
<style>%s%s</style></head><body><main id="wrap">%s</main>
<script>%s%s</script>
</body></html>
''' % (f['title'], CSS, f['css'], f['body'], JS, f['js'])
    return fill(html, f['name'])


def main():
    with open(os.path.join(ROOT, 'tools', 'deckfigs', 'figures.json'), encoding='utf-8') as fh:
        forbidden = json.load(fh)['forbidden']
    os.makedirs(OUT, exist_ok=True)
    for f in FIGS:
        html = page(f)
        for bad in forbidden:
            assert bad not in html, 'forbidden string "%s" in %s' % (bad, f['name'])
        path = os.path.join(OUT, f['name'] + '.html')
        with open(path, 'w', encoding='utf-8') as fh:
            fh.write(html)
        print(os.path.relpath(path, ROOT))


if __name__ == '__main__':
    main()
