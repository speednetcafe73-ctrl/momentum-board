"""Small browser views that update in place (no page reload, no flicker)."""
import os
import tempfile

import streamlit.components.v1 as components

_HEAD = """<!doctype html><html><head><meta charset="utf-8"><style>
body{margin:0;background:#0b0f1a;color:#e5e7eb;font:14px/1.45 system-ui,Segoe UI,Roboto,sans-serif}
.up{color:#22c55e}.dn{color:#ef4444}.mid{color:#facc15}.muted{color:#94a3b8}
.card{background:#101728;border:1px solid #1e2a44;border-radius:12px;padding:12px;margin-bottom:10px}
table{width:100%;border-collapse:collapse;font-size:13px}th,td{padding:6px 8px;text-align:right;border-top:1px solid #18223a;white-space:nowrap}
th{color:#94a3b8;font-size:11px;text-transform:uppercase}th:first-child,td:first-child,th:nth-child(2),td:nth-child(2){text-align:left}
.scroll{overflow:auto;max-height:380px}.fu{animation:fu .8s}.fd{animation:fd .8s}
@keyframes fu{from{background:#14532d}}@keyframes fd{from{background:#7f1d1d}}
</style></head><body><div id="root"></div><script>
function send(type,data){parent.postMessage(Object.assign({isStreamlitMessage:true,type:type},data),"*")}
function height(h){send("streamlit:setFrameHeight",{height:h||document.getElementById('root').scrollHeight+6})}
function esc(s){return String(s).replace(/[&<>"]/g,function(c){return {'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]})}
function num(v){return v==null?'-':Number(v).toFixed(2)}
function pct(v){return v==null?'-':'<span class="'+(v>=0?'up':'dn')+'">'+(v>=0?'+':'')+v.toFixed(2)+'%</span>'}
var root=document.getElementById('root');
"""
_TAIL = """
window.addEventListener('message',function(e){if(e.data&&e.data.type==='streamlit:render')render(e.data.args)});
send("streamlit:componentReady",{apiVersion:1});
</script></body></html>"""

# ---------- sentiment + signal log with ticking prices ----------
_LIVE_JS = """
var last={},top0=0;
function render(a){
 var s=a.sentiment, box=document.getElementById('sc'); if(box) top0=box.scrollTop;
 var cls=s.label==='BULLISH'?'up':s.label==='BEARISH'?'dn':'mid';
 var h='<div class="card"><div class="muted">'+esc(a.title)+'</div><div class="'+cls+'" style="font-size:26px;font-weight:800">'
  +(s.label==='BULLISH'?'🐂 ':s.label==='BEARISH'?'🐻 ':'↔ ')+s.label+' <span style="font-size:14px">score '+(s.score>0?'+':'')+s.score+' / 5</span></div>'
  +'<table><tbody>'+s.reasons.map(function(r){return '<tr><td>'+esc(r[0])+'</td><td style="text-align:left">'+esc(r[1])+'</td><td class="'+(r[2]>0?'up':r[2]<0?'dn':'muted')+'">'+(r[2]>0?'Bullish':r[2]<0?'Bearish':'Neutral')+'</td></tr>'}).join('')+'</tbody></table></div>';
 h+='<div class="card"><b>Signal log</b> <span class="muted">(Picked = scanner me stock aane ka time)</span><div class="scroll" id="sc"><table><thead><tr>'
  +['Picked','Stock','Side','Score','Entry','Live','Since pick','SL','Target','Signals'].map(function(x){return '<th>'+x+'</th>'}).join('')+'</tr></thead><tbody>';
 if(!a.rows.length) h+='<tr><td colspan="10" class="muted">Abhi koi signal nahi.</td></tr>';
 a.rows.forEach(function(r){
  var k=r.stock+r.side, f=last[k]==null||r.live==null||r.live===last[k]?'':(r.live>last[k]?'fu':'fd'); last[k]=r.live;
  var since=r.live==null?null:(r.side==='LONG'?r.live/r.entry-1:1-r.live/r.entry)*100;
  h+='<tr><td>'+r.time+'</td><td><b>'+esc(r.stock)+'</b></td><td class="'+(r.side==='LONG'?'up':'dn')+'">'+r.side+'</td><td>'+r.score+'</td><td>'+num(r.entry)
   +'</td><td class="'+f+'"><b>'+num(r.live)+'</b></td><td>'+pct(since)+'</td><td>'+num(r.sl)+'</td><td>'+num(r.target)+'</td><td>'+esc(r.signals)+'</td></tr>'});
 root.innerHTML=h+'</tbody></table></div></div>';
 document.getElementById('sc').scrollTop=top0; height();
}
"""

# ---------- candlestick charts (canvas) ----------
_CHART_JS = """
var store=[],view={};
function draw(box,c){
 var cv=box.querySelector('canvas'),w=box.clientWidth-16,H=360,r=window.devicePixelRatio||1;
 cv.width=w*r;cv.height=H*r;cv.style.width=w+'px';cv.style.height=H+'px';var g=cv.getContext('2d');g.scale(r,r);
 var v=view[c.sym]||(view[c.sym]={n:75,hover:null}), d=c.bars.slice(-v.n), n=d.length; if(!n)return;
 var pw=w-62,ph=260,vh=60,hi=Math.max.apply(null,d.map(function(x){return x[2]})),lo=Math.min.apply(null,d.map(function(x){return x[3]}));
 (c.levels||[]).forEach(function(q){hi=Math.max(hi,q[0]);lo=Math.min(lo,q[0])});
 var pad=(hi-lo)*.07||1;hi+=pad;lo-=pad;var mv=Math.max.apply(null,d.map(function(x){return x[5]}))||1,st=pw/n,bw=Math.max(st*.65,1);
 function y(p){return 6+(hi-p)/(hi-lo)*ph}
 g.font='10px system-ui';
 for(var i=0;i<5;i++){var p=lo+(hi-lo)*i/4;g.strokeStyle='#1b2740';g.beginPath();g.moveTo(0,y(p));g.lineTo(pw,y(p));g.stroke();g.fillStyle='#64748b';g.fillText(p.toFixed(2),pw+6,y(p)+3)}
 d.forEach(function(x,i){var cx=i*st+st/2,up=x[4]>=x[1],col=up?'#22c55e':'#ef4444';g.strokeStyle=g.fillStyle=col;
  g.beginPath();g.moveTo(cx,y(x[2]));g.lineTo(cx,y(x[3]));g.stroke();
  g.fillRect(cx-bw/2,y(Math.max(x[1],x[4])),bw,Math.max(Math.abs(y(x[1])-y(x[4])),1));
  g.globalAlpha=.45;g.fillRect(cx-bw/2,H-16-x[5]/mv*vh,bw,x[5]/mv*vh);g.globalAlpha=1;
  if(i%Math.ceil(n/6)===0){g.fillStyle='#64748b';g.fillText(x[0].slice(-5),cx-12,H-3)}});
 g.strokeStyle='#a78bfa';g.lineWidth=1.6;g.beginPath();var day=null;
 d.forEach(function(x,i){var cx=i*st+st/2,k=x[0].slice(0,6);if(x[6]==null)return;k!==day?g.moveTo(cx,y(x[6])):g.lineTo(cx,y(x[6]));day=k});g.stroke();g.lineWidth=1;
 var l=d[n-1][4];g.setLineDash([3,3]);g.strokeStyle='#38bdf8';g.beginPath();g.moveTo(0,y(l));g.lineTo(pw,y(l));g.stroke();g.setLineDash([]);
 g.fillStyle='#38bdf8';g.fillRect(pw+2,y(l)-8,58,16);g.fillStyle='#0b0f1a';g.fillText(l.toFixed(2),pw+6,y(l)+3);
 (c.levels||[]).forEach(function(q){g.strokeStyle=g.fillStyle=q[2];g.setLineDash([6,4]);g.beginPath();g.moveTo(0,y(q[0]));g.lineTo(pw,y(q[0]));g.stroke();g.setLineDash([]);g.fillText(q[1]+' '+num(q[0]),6,y(q[0])-4)});
 (c.points||[]).forEach(function(q){var k=d.findIndex(function(x){return x[0]===q[0]});if(k<0)return;var cx=k*st+st/2;g.fillStyle='#facc15';g.beginPath();g.arc(cx,y(q[1]),4,0,7);g.fill();g.fillText(q[2],cx-10,y(q[1])+(y(q[1])>ph/2?14:-8))});
 var j=v.hover==null?n-1:Math.min(n-1,Math.floor(v.hover/st)),q=d[j];
 if(v.hover!=null){g.strokeStyle='#64748b';g.beginPath();g.moveTo(j*st+st/2,0);g.lineTo(j*st+st/2,H-16);g.stroke()}
 box.querySelector('.ohlc').textContent=q[0]+'  O '+num(q[1])+'  H '+num(q[2])+'  L '+num(q[3])+'  C '+num(q[4])+'  Vol '+q[5].toLocaleString('en-IN');
}
function render(a){
 var key=a.charts.map(function(c){return c.sym}).join();
 if(root.dataset.key!==key){root.dataset.key=key;
  root.innerHTML='<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(min(420px,100%),1fr));gap:8px">'+a.charts.map(function(c){
   return '<div class="card" style="min-width:0;margin:0;padding:8px"><div><b>'+esc(c.sym)+'</b> <span class="px"></span> <span class="muted" style="font-size:11px">5 min | purple = VWAP | scroll = zoom</span></div><div class="ohlc muted" style="font-size:11px"></div><canvas></canvas></div>'}).join('')+'</div>';
  Array.from(root.firstChild.children).forEach(function(box,i){var cv=box.querySelector('canvas'),s=a.charts[i].sym;
   cv.onmousemove=function(e){view[s].hover=e.offsetX;draw(box,store[i])};
   cv.onmouseleave=function(){view[s].hover=null;draw(box,store[i])};
   cv.onwheel=function(e){e.preventDefault();view[s].n=Math.max(20,Math.min(225,Math.round(view[s].n*(e.deltaY>0?1.15:.87))));draw(box,store[i])}})}
 store=a.charts;
 Array.from(root.firstChild.children).forEach(function(box,i){var c=store[i];draw(box,c);
  box.querySelector('.px').innerHTML=(c.ltp==null?'':'<b>'+num(c.ltp)+'</b> ')+pct(c.chg)});
 height();
}
window.addEventListener('resize',function(){Array.from((root.firstChild||{}).children||[]).forEach(function(b,i){draw(b,store[i])});height()});
"""

# ---------- the big board: swapped in place only when it changes, LTP cells tick ----------
_BOARD_JS = """
var cur=null;
function render(a){
 if(a.html!==cur){cur=a.html;
  var old=document.getElementById('search'),q=old?old.value:'';
  var doc=new DOMParser().parseFromString(a.html,'text/html');
  var js=Array.from(doc.querySelectorAll('script')).map(function(s){var t=s.textContent;s.remove();return t}).join(';');
  root.innerHTML=Array.from(doc.querySelectorAll('style')).map(function(s){return s.outerHTML}).join('')+doc.body.innerHTML;
  new Function(js)();
  var s=document.getElementById('search');if(s&&q){s.value=q;s.dispatchEvent(new Event('input'))}
 }
 root.querySelectorAll('table').forEach(function(t){
  var col=Array.from(t.querySelectorAll('th')).findIndex(function(h){return h.textContent==='LTP'});if(col<0)return;
  Array.from(t.tBodies[0].rows).forEach(function(r){var p=a.prices[r.dataset.sym],c=r.cells[col];if(p==null||!c)return;
   var was=parseFloat(c.dataset.v);if(Math.abs(was-p)<0.001)return;c.dataset.v=p;c.textContent=num(p);
   c.classList.remove('fu','fd');void c.offsetWidth;c.classList.add(p>was?'fu':'fd')})});
 height();
}
"""


# ---------- Quasimodo A+ table ----------
_QM_JS = """
function render(a){
 var h='<div class="card"><b>🎯 Quasimodo: '+esc(a.title)+' (aaj)</b> <span class="muted">Market: '+esc(a.mood)+'</span><div class="scroll"><table><thead><tr>'
  +['Found','Stock','Side','Grade','Status','Entry','Live','SL','Target','Market saath?','Kyu'].map(function(x){return '<th>'+x+'</th>'}).join('')+'</tr></thead><tbody>';
 if(!a.rows.length)h+='<tr><td colspan="11" class="muted">Abhi koi setup nahi. Setup na ho to trade nahi.</td></tr>';
 a.rows.forEach(function(r){var st=r.status,near=st==='WAITING'&&r.live!=null&&Math.abs(r.live/r.entry-1)<0.002;
  var txt=st==='CONFIRM_WAIT'?'Confirmation candle ka wait':near?'ENTRY ke paas':st==='OPEN'?'Entry mili '+r.filled:st==='WAITING'?'Retest ka wait':st==='TARGET'?'Target laga':st==='SL'?'SL laga':st==='CLOSED'?'Din khatam':'Entry nahi mili';
  h+='<tr><td>'+r.found+'</td><td><b>'+esc(r.stock)+'</b></td><td class="'+(r.side==='BUY'?'up':'dn')+'">'+r.side+'</td><td>'+(st==='CONFIRM_WAIT'?'<span class="muted">abhi pick nahi</span>':'<b class="'+(r.grade==='A+'||r.grade==='TOP'?'mid':'')+'">'+r.grade+'</b> '+r.score+'/'+a.out_of)+'</td><td class="'+(st==='TARGET'?'up':st==='SL'?'dn':near?'mid':'')+'">'+txt
   +'</td><td>'+num(r.entry)+'</td><td><b>'+num(r.live)+'</b></td><td>'+num(r.sl)+'</td><td>'+num(r.target)+'</td><td>'+(r.market?'✅':'❌')+'</td><td>'+esc(r.why)+'</td></tr>'});
 h+='</tbody></table></div></div><div class="card"><b>Backtest: pichhle '+a.sessions+' din</b> <span class="muted">(cost kaat kar, 1R = SL ka paisa)</span><table><thead><tr>'
  +['Grade','Trades','Win %','Avg per trade','Total'].map(function(x){return '<th>'+x+'</th>'}).join('')+'</tr></thead><tbody>';
 a.stats.forEach(function(s){h+='<tr><td>'+s.grade+'</td><td>'+s.trades+'</td><td>'+(s.win==null?'-':s.win.toFixed(0)+'%')+'</td><td class="'+(s.avg>0?'up':'dn')+'">'+(s.avg==null?'-':(s.avg>0?'+':'')+s.avg.toFixed(2)+'R')+'</td><td>'+(s.total>0?'+':'')+s.total.toFixed(1)+'R</td></tr>'});
 root.innerHTML=h+'</tbody></table><div class="muted" style="font-size:12px">Avg 0 se neeche ho to us grade par trade mat lijiye. Itne kam din ka result bharose layak saboot nahi hai.</div></div>';
 height();
}
"""


def _declare(name, js):
    path = os.path.join(tempfile.gettempdir(), "momentum_views", name)
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, "index.html"), "w", encoding="utf-8") as f:
        f.write(_HEAD + js + _TAIL)
    return components.declare_component("mb_" + name, path=path)


live_panel = _declare("live", _LIVE_JS)
charts = _declare("charts", _CHART_JS)
board_view = _declare("board", _BOARD_JS)
qm_panel = _declare("qm", _QM_JS)
