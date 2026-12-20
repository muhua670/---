"""Create the self-contained comparison page from the 18,000 daily predictions."""
from pathlib import Path
import json,sys
import pandas as pd
root=Path(sys.argv[1])
p=pd.read_csv(root/'validation_daily.csv')
series={}
for (s,n,m,l),a in p.groupby(['seed','trees','max_features','min_samples_leaf']):
    series[f'{s}_{n}_{m}_{l}']=a.prediction.tolist()
days=a.target_date.tolist()
actual=a.actual_RV.tolist()
payload=json.dumps(dict(days=days,actual=actual,series=series),separators=(',',':'),allow_nan=False)
primary=pd.read_csv(root/'primary_ranking.csv')
winner=primary[primary.model=='RF'].sort_values('MSE').iloc[0]
message=f"m = {int(winner.max_features)}，叶节点最少 {int(winner.min_samples_leaf)} 个样本</b> 时，MSE 为 {winner.MSE:.6f}"
doc="""<!doctype html>
<html lang="zh-CN"><head><meta charset="UTF-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>随机森林验证期 · 候选特征数对比</title>
<style>
*{box-sizing:border-box}body{margin:0;color:#19272e;background:#f3f4f4;font:15px/1.7 system-ui,"Microsoft YaHei",sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1080px;background:white;margin:22px auto;padding:32px 5% 40px;box-shadow:0 2px 12px #12131408}
header{font-size:13px;color:#51616b;display:flex;justify-content:space-between;letter-spacing:1px;border-bottom:1px solid #23343e;padding-bottom:12px}
h1{font:700 30px/1.4 "Noto Serif CJK SC",SimSun,serif;margin:21px 0 9px}
h2{margin:26px 0 7px;font-size:18px}p{margin:6px 0 12px}.tip{font-size:13px;color:#53636e}
.ctrl{display:flex;align-items:flex-end;gap:10px;flex-wrap:wrap;background:#f5f6f6;padding:14px 16px;margin:16px 0 20px}
label{font-size:13px;color:#2d3b45;display:block}button,select{display:block;background:white;color:inherit;padding:7px 12px;border:1px solid #bdc5c8;border-radius:4px;font-size:14px;cursor:pointer;min-height:36px}
select{margin-top:3px}button:hover,button:focus,select:focus{border-color:#8c3226;background:#f9f2ef}
button:disabled{opacity:.42;cursor:default}button.primary{color:#fff;background:#263b46}
table{font-size:14px;width:100%;border-collapse:collapse;border-top:1.5px solid #2e3e46;border-bottom:1px solid #2e3e46;white-space:nowrap}
td,th{text-align:right;padding:9px 10px;border-bottom:1px solid #dfe3e6}
td:first-child,th:first-child{text-align:left}th{background:#f5f6f6;font-size:13px}
.win,b{color:#902f20;font-weight:650}.win{background:#f8ede9}
.wrap{overflow:auto}#conclusion{border-left:3px solid #8d3626;padding:11px 15px;background:#f9f4f0}
svg{width:100%;display:block;cursor:crosshair;overflow:visible;touch-action:pan-y}
.axis{font:13px system-ui,sans-serif;fill:#4b5b64}
.inline{display:flex;flex-wrap:wrap;align-items:center;gap:10px;font-size:13px}
input{width:100%;accent-color:#842e1f;cursor:pointer}#idx{color:#52636d;font-size:13px}
hr{border:0;border-bottom:1px solid #b4bdc0;margin:24px 0 14px}
@media(max-width:620px){main{margin:0;padding:18px 4%}h1{font-size:24px}h2{font-size:17px}header{font-size:11px}table{font-size:13px}td,th{padding:7px}.ctrl{padding:10px}.axis{font-size:16px}}
</style></head><body><main>
<header><span>SSEC　 /　 随机森林验证实验</span><span>2014-04-04　—　2016-04-20</span></header>
<h1>每个节点考虑几列特征，次日预测更准？</h1>
<p>输入始终为日、周、月三列 RV。m 表示每次节点分裂时的候选特征数。m = 1、2 是主实验，m = 3 是全特征 Bagging 对照。</p>
<p id="conclusion">主实验以 500 日 MSE 选参。<b>__WINNER__。下方可对比不同设定，切换选项不会改变预先确定的选择规则。</p>
<div class="ctrl">
<label>叶节点最少样本数<select id="leaf"><option>10</option><option>20</option><option>50</option></select></label>
<label>树的数量<select id="trees"><option>128</option><option>192</option></select></label>
<label>随机种子<select id="seed"><option>42</option><option>2026</option></select></label>
<label>验证区间<select id="block"><option value="all">全部 500 日</option><option value="A">前 250 日</option><option value="B">后 250 日</option></select></label>
<button id="reset" class="primary">恢复主实验</button>
</div>
<h2>同一设定下的误差比较</h2>
<div class="wrap" id="table"></div><p id="compare"></p>
<p class="tip">各项损失越低越好。底色标出该列最低值，包含 Bagging。最后一列与 m = 1 同日相比。QLIKE 采用 r − log(r) − 1，r 为真实值除以预测值。</p>
<h2>累计平方误差差值</h2>
<div class="inline"><span style="color:#973927">━━　m = 1 减 m = 2</span><span style="color:#235c75">━━　m = 1 减 m = 3</span></div>
<p class="tip">高于零表示该方案累计平方误差小于 m = 1。每段从所选区间首日重新累计，横轴等距排列交易日。点击折线区域可查看对应日期。</p>
<svg id="plot" viewBox="0 0 850 258" role="img" aria-label="相对候选特征数为一的累计平方误差改善"></svg>
<input type="range" id="where" min="0" max="499" value="0" aria-label="切换交易日">
<div class="inline"><button id="back">上一日</button><select id="day" aria-label="验证目标日"></select><button id="next">下一日</button><button id="peak">两组 RF 分歧最大日</button><span id="idx"></span></div>
<h2 id="heading">逐日复核</h2><div class="wrap" id="detail"></div>
<p id="single" class="tip"></p>
<hr>
<h2>所有组合的 MSE</h2><div class="wrap" id="matrix"></div>
<p class="tip">此表随随机种子、树数和验证区间变化。固定每一行的叶节点最少样本数，再横向比较候选特征数。表内标记为该行最低值。</p>
<p class="tip">全部数据内嵌，可离线查看。仅展示验证期表现。第一天用 2,221 对样本训练，随后逐日扩展，最后一天用 2,720 对。2016-04-21 起的正式测试期未参与选参。</p>
</main>
<script>
const data=__PAYLOAD__;
const el=id=>document.getElementById(id);
const fmt=(x,n=6)=>x.toFixed(n);
let start,end,profiles,peakDay,cumul;
function profile(m,l){
 const pred=data.series[[el('seed').value,el('trees').value,m,l].join('_')];
 const se=[],ae=[],q=[];
 let ss=0,sa=0,sq=0;
 for(let i=start;i<end;i++){
  const a=data.actual[i],v=pred[i],e=a-v,r=a/v;
  se[i]=e*e;ae[i]=Math.abs(e);q[i]=r-Math.log(r)-1;
  ss+=se[i];sa+=ae[i];sq+=q[i];
 }
 return {m,pred,se,ae,q,metrics:[ss/(end-start),sa/(end-start),sq/(end-start)]};
}
function makeTable(id,heads,rows){
 el(id).innerHTML='<table><thead><tr>'+heads.map(h=>'<th>'+h+'</th>').join('')+'</tr></thead><tbody>'+rows.map(row=>'<tr>'+row.map(v=>'<td'+(typeof v==='object'&&v.win?' class="win"':'')+'>'+(typeof v==='object'?v.txt:v)+'</td>').join('')+'</tr>').join('')+'</tbody></table>';
}
function name(m){return m===3?'m = 3　Bagging':'m = '+m+'　RF'}
function digit(x,v){return {txt:fmt(x),win:x===Math.min(...v)}}
function draw(){
 const block=el('block').value;
 start=block==='B'?250:0;end=block==='A'?250:500;
 profiles=[1,2,3].map(m=>profile(m,el('leaf').value));
 const [a,b,c]=profiles;
 const wins=x=>x.se.slice(start,end).filter((v,i)=>v<a.se[start+i]).length;
 const gap=100*(b.metrics[0]/a.metrics[0]-1);
 el('compare').innerHTML='在选定的 '+(end-start)+' 天中，m = 2 的 MSE 比 m = 1 <b>'+(gap<0?'低 ':'高 ')+fmt(Math.abs(gap),2)+'%</b>，有 '+wins(b)+' 天的绝对误差更小。';
 makeTable('table',['候选特征数','MSE','MAE','QLIKE','优于 m = 1 的天数'],profiles.map(p=>[name(p.m),...p.metrics.map((v,j)=>digit(v,profiles.map(o=>o.metrics[j]))),p.m===1?'—':wins(p)+' / '+(end-start)]));
 makeTable('matrix',['叶节点最少样本数','m = 1','m = 2','m = 3'],[10,20,50].map(l=>{let values=[1,2,3].map(m=>profile(m,l).metrics[0]);return [l,...values.map(v=>digit(v,values))]}));
 cumul=[[],[]];let max=-1;peakDay=start;
 for(let i=start;i<end;i++){
  const gap=a.se[i]-b.se[i];
  if(Math.abs(gap)>max){max=Math.abs(gap);peakDay=i}
  cumul[0].push((cumul[0].at(-1)||0)+gap);
  cumul[1].push((cumul[1].at(-1)||0)+a.se[i]-c.se[i]);
 }
 const arr=cumul.flat(),mi=Math.min(0,...arr),ma=Math.max(0,...arr);
 const step=Math.max(1,Math.ceil((ma-mi)/5)),lo=Math.floor(mi/step)*step,hi=Math.ceil(ma/step)*step;
 const xx=k=>65+k*750/(end-start-1),yy=v=>12+(hi-v)/(hi-lo)*205;
 let plot='';
 for(let v=lo;v<=hi;v+=step){
  plot+='<line x1="65" x2="815" y1="'+yy(v)+'" y2="'+yy(v)+'" stroke="'+(v===0?'#627481':'#d6dde1')+'"/><text class="axis" x="55" y="'+(yy(v)+5)+'" text-anchor="end">'+v+'</text>';
 }
 for(let j=0;j<5;j++){let k=Math.round((end-start-1)*j/4);plot+='<text class="axis" x="'+xx(k)+'" y="244" text-anchor="middle">'+data.days[start+k].slice(0,7)+'</text>'}
 for(let j of [1,0])plot+='<polyline stroke="'+(j===0?'#973927':'#235c75')+'" fill="none" stroke-width="2" points="'+cumul[j].map((v,k)=>xx(k)+','+yy(v)).join(' ')+'"/>';
 el('plot').innerHTML=plot+'<line id="cursor" y1="8" y2="220" stroke="#171d20" stroke-dasharray="3 3"/>';
 el('where').min=start;el('where').max=end-1;
 el('day').innerHTML=data.days.slice(start,end).map((d,j)=>'<option value="'+(j+start)+'">'+d+'</option>').join('');
 show(peakDay)
}
function show(i){
 i=Math.max(start,Math.min(end-1,Number(i)));
 el('where').value=i;el('day').value=i;
 let x=65+(i-start)*750/(end-start-1);
 el('cursor').setAttribute('x1',x);el('cursor').setAttribute('x2',x);
 el('back').disabled=i===start;el('next').disabled=i===end-1;
 el('idx').textContent='验证期第 '+(i+1)+' 天，训练 '+(2221+i)+' 对';
 el('heading').textContent=data.days[i]+'　实际 RV 为 '+fmt(data.actual[i]);
 makeTable('detail',['候选特征数','次日预测','平方误差','绝对误差','QLIKE'],profiles.map(p=>[name(p.m),fmt(p.pred[i]),fmt(p.se[i]),fmt(p.ae[i]),fmt(p.q[i])]));
 el('single').textContent='当日平方误差差值（m = 1 减 m = 2）为 '+fmt(profiles[0].se[i]-profiles[1].se[i],4)+'，截至当日累计差值为 '+fmt(cumul[0][i-start],4)+'。分歧最大日按两组 RF 单日平方误差差值的绝对值选取。';
}
for(const k of ['leaf','seed','trees','block'])el(k).onchange=draw;
el('day').onchange=()=>show(el('day').value);el('where').oninput=()=>show(el('where').value);
el('back').onclick=()=>show(+el('where').value-1);el('next').onclick=()=>show(+el('where').value+1);
el('peak').onclick=()=>show(peakDay);
el('plot').onclick=e=>{let r=el('plot').getBoundingClientRect();show(start+Math.round(((e.clientX-r.left)/r.width*850-65)/750*(end-start-1)))};
el('reset').onclick=()=>{for(let [k,v] of Object.entries({seed:'42',trees:'128',leaf:'10',block:'all'}))el(k).value=v;draw()};
draw();
</script></body></html>"""
Path(sys.argv[2]).write_text(doc.replace('__PAYLOAD__',payload).replace('__WINNER__',message),encoding='utf8')
