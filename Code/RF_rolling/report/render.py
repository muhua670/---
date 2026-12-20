"""Render the rolling forecast memo. Optional dependencies PyMuPDF, fonttools, Noto CJK."""
from pathlib import Path
import numpy as np,pandas as pd,fitz,sys,os,re,hashlib
from fontTools.ttLib import TTFont
from fontTools import subset
root=Path(sys.argv[1]);dest=Path(sys.argv[2])
fs=Path(os.environ.get('NOTO_DIR','/usr/share/fonts/opentype/noto'))
fonts={}
for name,src in [('body','SerifCJK-Regular'),('title','SerifCJK-Bold'),('bold','SansCJK-Bold'),('sans','SansCJK-Regular')]:
    chars=Path(__file__).read_text(encoding='utf8')+''.join(chr(i) for i in range(32,127))
    fname=Path('.rf_fonts')/(name+hashlib.sha256(''.join(sorted(set(chars))).encode()).hexdigest()[:10]+'.otf')
    fname.parent.mkdir(exist_ok=True)
    if not fname.exists():
        tt=TTFont(fs/f'Noto{src}.ttc',fontNumber=2)
        ss=subset.Subsetter(options=subset.Options(retain_gids=True))
        ss.populate(text=chars);ss.subset(tt)
        if 'GSUB' in tt: del tt['GSUB']
        tt.save(fname)
    fonts[name]=fitz.Font(fontfile=str(fname))
doc=fitz.open()
def rgb(s):return tuple(int(s[i:i+2],16)/255 for i in [0,2,4])
ink=rgb('17262c');gray=rgb('4e5d62');light=rgb('d9dddc');red=rgb('8d3023');tint=rgb('f8f0eb');white=rgb('ffffff');teal=rgb('265a68')
L=43;R=552;W=R-L
def text(x,y,s,size=10.7,face='body',color=ink,align=0):
    font=fonts[face];s=str(s);a=x-font.text_length(s,fontsize=size)*align
    if a<35 or a+font.text_length(s,fontsize=size)>561: print('horizontal warning',s)
    page.insert_text((a,y),s,fontname=face,fontsize=size,color=color)
def line(x,y,xx,yy,col=light,width=.6):
    page.draw_line((x,y),(xx,yy),color=col,width=width)
def rect(x,y,xx,yy,col):
    page.draw_rect((x,y,xx,yy),color=None,fill=col)
def split(s,size,face,width):
    words=re.findall(r'[A-Za-z0-9][A-Za-z0-9._/%+-]*|.',s)
    result=[];a=''
    for word in words:
        if fonts[face].text_length(a+word,fontsize=size)>width and a and word not in '。！；、，：）？》”':
            if a[-1] in '（《“':result.append(a[:-1]);a=a[-1]
            else:result.append(a);a=''
        a+=word if a else word.lstrip()
    if a:result.append(a)
    return result

def para(y,s,size=10.8,height=18,face='body',color=ink):
    for row in split(s,size,face,W-4):
        text(L,y,row,size,face,color);y+=height
    return y
def note(y,s):
    return para(y,s,9.1,14.7,'sans',gray)
def box(y,s):
    rows=split(s,10.35,'sans',W-30)
    h=len(rows)*17+17;rect(L,y,R,y+h,tint);rect(L,y,L+2.7,y+h,red)
    for i,t in enumerate(rows):text(L+12,y+20+i*17,t,10.35,'sans')
    return y+h
def section(y,s):text(L,y,s,13.2,'bold');return y+11
def table(y,head,rows,widths,h=25,emph=(),left=(),fs=10):
    assert sum(widths)==W and len(widths)==len(head),(sum(widths),head)
    for i,row in enumerate([head]+rows):
        if i==0:rect(L,y,R,y+h,rgb('edf1f1'))
        elif (i-1) in emph:rect(L,y,R,y+h,tint)
        x=L
        for j,(val,w) in enumerate(zip(row,widths)):
            face='bold' if i==0 or i-1 in emph else 'sans'
            size=9.2 if i==0 else fs
            if fonts[face].text_length(str(val),fontsize=size)>w-6:print('cell width',val,w)
            text(x+6 if j in left else x+w/2,y+h*.5+size*.37,val,size,face,red if i-1 in emph else ink,0 if j in left else .5)
            x+=w
        y+=h
        line(L,y,R,y,gray if i==0 or i==len(rows) else light,.6)
    return y
def new(i,label,title):
    global page
    page=doc.new_page(width=595.28,height=841.89)
    for name,font in fonts.items():page.insert_font(fontname=name,fontbuffer=font.buffer)
    text(L,35,'SSEC    /    RANDOM FOREST',9,'bold',red)
    text(R,35,'滚动预测     /     '+label,9,'sans',gray,1)
    line(L,46,R,46,gray,.8)
    text(L,85,title,20,'title')
    line(L,793,R,793,gray,.6)
    text(L,811,'上证综指次日已实现方差预测     /     2016-04-21 至 2019-12-31',8.5,'sans',gray)
    text(R,811,f'0{i}    /    04',8.5,'bold',gray,1)
def f(n):return f'{n:.6f}'
def read(n):return pd.read_csv(root/(n+'.csv'))
def check(y):
    print('page',len(doc),'ends at',round(y,1))
    if y>791:print('TOO LONG')
m=read('metrics').set_index('model')
p=read('predictions')
diff=read('comparisons')
seg=read('paired_periods')
detail=read('paired_daily')
aud=read('truncation_audit').set_index('model')
def effect(t):
 return f'{t:+.2f}%'
def val(t):return f'{t:.4f}'
def prob(t):return '<0.001' if t<.001 else f'{t:.3f}'
def contrasts(y,question):
 d=diff[diff.question==question]
 rows=[]
 for (b,c),v in d.groupby(['base','candidate'],sort=False):
    v=v.set_index('loss')
    rows.append([b,c,*[effect(v.loc[k,'gain_pct']) for k in ['MSE','MAE','QLIKE']],int(v.loc['MSE','wins'])])
 return table(y,['基准','候选','MSE 降幅','MAE 降幅','QLIKE 降幅','平方误差更小天数'],rows,[79,74,84,81,90,101],25,fs=9.5)
def chart(y,q):
 d=detail[detail.question==q]
 groups=list(d.groupby(['base','candidate'],sort=False))
 hi=max(0,max(z.MSE_cum_gain.max() for _,z in groups))
 lo=min(0,min(z.MSE_cum_gain.min() for _,z in groups))
 step=max(.2,round((hi-lo)/5,1))
 bottom=np.floor(lo/step)*step;top=np.ceil(hi/step)*step
 xl=L+42;xr=R-15;yt=y+28;yb=yt+103
 xp=lambda i:xl+i*(xr-xl)/899
 yp=lambda a:yb-(a-bottom)*103/(top-bottom)
 for v in np.arange(bottom,top+.01,step):
    line(xl,yp(v),xr,yp(v),gray if abs(v)<1e-5 else light)
    text(xl-5,yp(v)+3,f'{v:.1f}',8,'sans',gray,1)
 for dtime in ['2016-04','2017-01','2018-01','2019-01','2019-12']:
    i=p.index[p.target_date.str.startswith(dtime)][0]
    text(xp(i),yb+14,dtime,8,'sans',gray,.5)
 for j,((b,c),z) in enumerate(groups):
    col=[teal,red,rgb('776b3b')][j]
    left=L+10+j*168
    line(left,y+7,left+17,y+7,col,1.6)
    text(left+21,y+10,b+' 减 '+c,8.6,'sans',col)
    page.draw_polyline([(xp(i),yp(v)) for i,v in enumerate(z.MSE_cum_gain)],color=col,width=1.25,lineJoin=1)
 return yb+34
def testrow(b,c):
 v=diff[(diff.base==b)&(diff.candidate==c)].set_index('loss')
 return [b,c,*[prob(v.loc[k,'p_HAC5']) for k in ['MSE','MAE','QLIKE']]]
def ptable(y,pairs):
 return table(y,['基准','候选','MSE 的 p 值','MAE 的 p 值','QLIKE 的 p 值'],[testrow(*t) for t in pairs],[90,89,110,105,115],22)
new(1,'结果总览','截尾改善了随机森林的次日波动率预测')
y=para(117,'RF-TR3 在八个模型中取得最低的均方误差、平均绝对误差和 QLIKE。相对原始 RF，它的 MSE 下降 13.02%。相对采用相同截尾规则的 HAR，MSE 只下降 1.71%，统计证据较弱。',11.5,19)
y=section(y+12,'八个模型在同一组 900 个目标日上的表现')
rows=[[i+1,k,f(t.MSE),f(t.MAE),f(t.QLIKE),f(t.bias_forecast_minus_actual)] for i,(k,t) in enumerate(m.iterrows())]
y=table(y,['排名','模型','MSE','MAE','QLIKE','平均预测偏差'],rows,[41,96,90,90,91,101],24,[0],left=(1,))
y=note(y+17,'按 MSE 排序，三项损失越低越好。偏差为预测减真实值的均值，正数代表平均高估。QLIKE 取 r − log(r) − 1，r 为实际值除以预测值。实际值是未经截尾的日度已实现方差，单位为百分数收益率的平方。')
y=section(y+15,'三个研究问题分别比较什么')
y=para(y+9,'一、保持日、周、月输入不变，用 RF 替换 HAR。RF 在多数日期更接近实际值，MAE 与 QLIKE 显著降低，但对大误差惩罚更重的 MSE 有所上升。')
y=para(y+5,'二、保持 RF 参数不变，分别引入三种截尾处理。三组损失均降低，TR3 改善最多。')
y=para(y+5,'三、保持截尾规则不变，逐一比较 RF 与 HAR。三组 RF 的平均误差都略低，但在考虑损失差的序列相关后，九项差异均未达到 5% 显著性水平。')
y=box(y+5,'训练设置　四个 RF 均使用 128 棵树、每次分裂 2 个候选特征、每个叶节点至少 10 个样本，最大深度不限，有放回抽样，平方误差分裂，随机种子 42。参数来自正式测试前 500 日验证。')
y=note(y+16,'截尾规则　TR1 取第 95 百分位，TR2 取均值加 2 倍样本标准差，TR3 取第 75 百分位加 1.5 倍四分位距。每日按最近 2,743 个交易日，分别计算日、周、月三个变量的上限。')
check(note(y+7,'数据入口　results/metrics.csv 与 results/predictions.csv。小组上证综指历史样本，2005-01-04 至 2019-12-31。HAR 基准沿用 Wen 等（2022）的一天期复现，DOI 10.1002/for.2807。'))
new(2,'研究问题一','原始 RF 在多数日期更准，均方误差却更高')
y=para(116,'原始 RF 在 559 个交易日的绝对误差小于 HAR，占 62.1%。它把平均高估幅度从 0.1504 降至 0.0799，MAE 与 QLIKE 分别下降 8.29% 和 12.70%。但在部分高波动日，较大的预测偏差改变了 MSE 的排名。')
y=contrasts(y+4,'RQ1')
y=note(y+17,'降幅 = 100 ×（基准损失 − 候选损失）/ 基准损失。负值表示误差上升。下同。')
y=section(y+15,'把高波动的 90 日单独列出来')
s=seg[(seg.question=='RQ1')&(seg.loss=='MSE')].set_index('period')
y=table(y,['按实际 RV 划分','HAR 的 MSE','RF 的 MSE','RF 更准天数','对总差值的贡献'],[[lab,f(s.loc[k,'base_loss']),f(s.loc[k,'candidate_loss']),str(s.loc[k,'wins'])+' / '+str(s.loc[k,'N']),f"{s.loc[k,'contribution_full_mean']:+.6f}"] for lab,k in [('最高 90 日','top90'),('其余 810 日','other810')]],[110,96,93,97,113],25)
y=para(y+20,'其余 810 日中，RF 有 532 天更准，对总体 MSE 的改善为 0.002339。实际 RV 最高的 90 日中，RF 只有 27 天更准，给总体 MSE 带来的额外损失为 0.016176。二者合并，RF 的 MSE 高出 0.013837。')
y=note(y+1,'测试前第 95 百分位为 7.58968，超过测试期最大值 7.09470。因此按测试期实际 RV 最高的 10% 做事后分析，不用于拟合或选参。贡献为该组平方误差差值之和除以 900。')
y=section(y+17,'累计平方误差差值随时间的变化')
y=chart(y,'RQ1')
y=note(y,'横轴为目标交易日，纵轴是从首日累加的基准平方误差减候选平方误差。上升表示 RF 在这一段节省了误差，低于零表示累计误差高于 HAR。2018 年和 2019 年，RF 的 MSE 分别高出 8.26% 和 15.90%。')
y=ptable(y+8,[('HAR','RF')])
check(box(y+12,'结论　以 MSE 为主指标，原始 RF 没有显示出优于 HAR 的证据。MAE 和 QLIKE 的改善在 5% 水平显著。三种损失衡量的预测代价不同，不能由其中一项推断所有场景。'))
new(3,'研究问题二','三种截尾处理都改善了 RF，TR3 降幅最大')
y=para(116,'四个 RF 每天都用同一窗口重新训练，三个截尾版本分别对日、周、月特征设上限，也对已知训练标签使用当期日度上限。检验时全部保留未经截尾的实际值，包括大幅波动日。')
y=contrasts(y+4,'RQ2')
y=section(y+27,'截尾主要改变了历史训练样本')
rows=[[k,f'{v.mean_labels_capped:.1f} / 2721',int(v.days_input_capped),int(v.days_below_RF),f(v.mean_tree_sd)] for k,v in aud.iloc[1:].iterrows()]
y=table(y,['模型','平均截尾标签数','当日输入改变天数','预测低于 RF 天数','树间标准差均值'],rows,[76,111,110,111,101],24,fs=9.3)
y=para(y+20,'TR3 每个窗口平均限制约 267 个训练标签，却只有 3 天直接改变预测输入。即使当日输入不变，历史标签和特征也会影响树的切分及叶节点均值。结果与减轻部分过度预测的解释相符。分离这两种作用还需额外的对照实验。')
y=section(y+15,'相邻两个交易日展示了截尾的代价和收益')
rows=[]
for d in ['2018-02-09','2018-02-12']:
 r=p[p.target_date==d].iloc[0]
 rows.append([d,f(r.actual),f(r.RF),f(r['RF-TR3']),f"{((r.actual-r.RF)**2-(r.actual-r['RF-TR3'])**2):+.4f}"])
y=table(y,['目标日','实际 RV','原始 RF','RF-TR3','平方误差减少量'],rows,[111,92,96,96,114],24)
y=para(y+21,'2 月 9 日波动升到测试期峰值，TR3 压低了预测，导致低估加重。下一交易日实际波动回落，原始 RF 仍预测接近 5，TR3 则把高估幅度缩小。全期看，TR3 节省的平方误差约 87.1% 来自实际 RV 较低的 810 天。')
y=section(y+12,'同日损失差检验')
y=ptable(y,[('RF','RF-TR'+str(i)) for i in [1,2,3]])
check(note(y+17,'表列 5 阶 HAC 双侧 p 值，未做多重检验校正。若对全部 21 项检验一起作 Holm 校正，TR1、TR2 的 MSE 校正后 p 值分别为 0.062、0.080，TR3 的三项改善仍均达到 5% 水平。'))
new(4,'研究问题三','同一截尾规则下，RF 的领先幅度有限')
y=para(116,'让两类模型使用相同的历史窗口、输入、截尾规则和实际值，减少数据处理差异对模型比较的影响。三种规则下 RF 的三项平均损失均较低，MSE 的降幅介于 0.19% 与 1.71% 之间。')
y=contrasts(y+4,'RQ3')
y=section(y+25,'累计平方误差差值对单日表现较敏感')
y=chart(y,'RQ3')
y=para(y,'2018 年 2 月 9 日，三组 RF 对波动峰值的预测都比同规则 HAR 更接近真实值。仅在评分时去掉这一天，三组 MSE 排名都反转。这个检查没有改动训练集，正式结果仍保留全部 900 个目标日。')
rows=[]
for t in diff[(diff.question=='RQ3')&(diff.loss=='MSE')].itertuples():
 rows.append([t.base+' 与 '+t.candidate,f'{t.gain:+.6f}',f'{t.gain_excl_largest_abs_day:+.6f}'])
y=table(y+2,['同规则配对','全期 MSE 差值','去掉 2 月 9 日后的差值'],rows,[200,130,179],22,fs=9.6)
y=section(y+24,'同日损失差检验')
y=ptable(y,[('HAR-TR'+str(i),'RF-TR'+str(i)) for i in [1,2,3]])
y=note(y+15,'表列双侧 DM 检验的近似 p 值。主报告使用 5 阶 Bartlett 权重的 HAC 长期方差。按早期 HAR 复现的简单标准误，TR3 的 MAE、QLIKE 分别为 p = 0.031 和 0.038。考虑自相关后升至 0.065 和 0.091。')
check(note(y+4,'每个窗口生成 2,721 对训练样本和 1 行预测输入。全部 3,600 项 HAR 预测均与存档一致。分段结果与其他滞后阶数的检验见 paired_periods.csv 和 comparisons.csv。'))
doc.set_toc([[1,s,i] for i,s in enumerate(['总览','原始 RF 与 HAR','截尾能否改善 RF','相同截尾下的比较'],1)])
doc.set_metadata({'title':'上证综指滚动预测与三项机器学习比较'})
doc.save(dest,garbage=4,deflate=True)
