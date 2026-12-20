"""Render the validation memo. Optional dependencies PyMuPDF, fonttools, Noto CJK."""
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
    text(R,35,'验证实验     /     '+label,9,'sans',gray,1)
    line(L,46,R,46,gray,.8)
    text(L,85,title,20,'title')
    line(L,793,R,793,gray,.6)
    text(L,811,'上证综指次日已实现方差预测     /     2014-04-04 至 2016-04-20',8.5,'sans',gray)
    text(R,811,f'0{i}    /    04',8.5,'bold',gray,1)
def f(n):return f'{n:.6f}'
def read(n):return pd.read_csv(root/(n+'.csv'))
def check(y):
    print('page',len(doc),'ends at',round(y,1))
    if y>791:print('TOO LONG')
a=read('primary_ranking')
rf=a[a.model=='RF'].sort_values('MSE')
bag=a[a.model!='RF'].sort_values('MSE')
assert tuple(rf[['max_features','min_samples_leaf']].iloc[0])==(2,10)
new(1,'选参结果','随机森林调参结果与候选特征数比较')
y=para(117,'按预先约定的 500 日平均平方误差（MSE）选择，128 棵树、随机种子 42 时，候选特征数为 2、叶节点最少 10 个样本的组合排名第一。换种子后排名反转，不能据此认定两个候选特征始终更好。',11.35,19)
y=section(y+13,'六组随机森林的验证结果')
rows=[[str(i+1),t.max_features,t.min_samples_leaf,f(t.MSE),f(t.MAE),f(t.QLIKE)] for i,t in enumerate(rf.itertuples())]
y=table(y,['排名','候选特征数 m','叶节点下限','MSE','MAE','QLIKE'],rows,[45,99,83,96,92,94],25,[0])
y=note(y+16,'每行使用同样的 500 个目标交易日。三项误差越小越好。QLIKE 使用归一化形式。只按 MSE 排名，另两项用于了解不同类型的误差。')
y=section(y+17,'固定叶节点下限，比较每次分裂看几列')
rows=[]
for leaf in [10,20,50]:
    v=a[a.min_samples_leaf==leaf].set_index('max_features').MSE
    rows.append([leaf,*[f(v[m]) for m in (1,2,3)],f'{100*(1-v[2]/v[1]):.2f}%'])
y=table(y,['叶节点下限','m = 1','m = 2','m = 3（Bagging）','1 改为 2 的降幅'],rows,[82,92,92,128,115],26)
y=para(y+21,'在这三档叶节点下限下，m 从 1 增至 2 都降低了 MSE。继续增至 3，叶节点下限为 20 和 50 时还有改善，下限为 10 时反而略差。因此，候选特征数和叶节点大小需要结合起来选。')
y=box(y+6,'最好的 Bagging 使用全部 3 列、叶节点下限为 20，MSE 为 15.663887。它和最好的 RF 只相差 0.007296，约为 Bagging 误差的 0.047%。Bagging 单列为对照，不参与六组 RF 的选参。')
y=section(y+27,'后续比较采用同一套参数')
y=para(y+9,'建议将上述参数固定给原始 RF 和三个 RF 截尾版本，分别重新拟合。保留 m = 1、叶节点下限 10 作为敏感性对照。正式测试表现仍待检验，本轮未使用 2016-04-21 起的 900 个测试日。')
check(note(y+5,'数据表　primary_ranking.csv　 /　参数记录　selected_rf.json'))
new(2,'分裂机制','候选特征数如何改变树的分裂')
y=para(116,'模型始终接收三列原始特征，分别为发出日的 RV、包含当日的 5 日均值和 22 日均值。候选特征数 m 控制每个节点先随机抽几列来寻找切分点。下一次分裂会重新抽取，整棵树可以用到所有列。')
y=section(y+14,'三个取值在代码里的含义')
y=table(y,['Python 参数','节点分裂时的候选范围','实验角色'],[
['max_features=1','随机抽取 1 列，寻找这列的最佳切分点','随机森林'],
['max_features=2','随机抽取 2 列，比较候选切分点','随机森林'],
['max_features=3','同时比较日、周、月 3 列','Bagging 对照']],[137,250,122],28,left=(0,1),fs=9.7)
y=note(y+18,'整数 1 与浮点数 1.0 含义不同。后者指全部特征的 100%，在本例中对应 3 列。若候选列没有有效切分，算法可能继续检查其他列。')
y=section(y+16,'从 2014 年 4 月 4 日的 384 棵树看实际分裂')
y=para(y+9,'三组均设叶节点下限 10、种子 42，每组 128 棵树。逐棵核对后，相同序号的树在三组中使用完全相同的自助抽样记录。下表统计每棵树根节点最终采用的变量。')
nodes=read('first_day_summary')
y=table(y+2,['m','根节点选日值','选周均值','选月均值','树内用齐三列','当日预测'],[[t.m,t.root_D,t.root_W,t.root_M,str(t.trees_using_all_three)+' / 128',f(t.mean_prediction)] for t in nodes.itertuples()],[39,103,81,81,111,94],26)
y=para(y+21,'m = 1 时，37 棵树从月均值开始切分。m = 2 或 3 时，根节点没有选月均值，但每棵树仍在更深的节点用到了月均值。这里记录的是首日的实际切分次数，不能当作全期变量重要性。')
y=section(y+13,'为什么增加候选列可能有帮助')
y=para(y+9,'更多候选列让单棵树有机会选到误差更小的切分点，同时也可能让树的预测趋同。对每个验证日，单树平均平方误差减去各树预测值的总体方差，恰好等于整片森林的平方误差。')
tab=a[a.min_samples_leaf==10].sort_values('max_features')
y=table(y+2,['m','单树平均平方误差','树间预测方差均值','森林 MSE'],[[t.max_features,f(t.avg_tree_MSE),f(t.avg_tree_variance),f(t.MSE)] for t in tab.itertuples()],[55,160,165,129],24)
check(note(y+16,'固定叶节点下限 10。m 从 1 改为 2 时，单树误差下降约 0.1952，树间方差下降约 0.0769，两者相抵后森林 MSE 减少约 0.1184。这是对本次结果的数值分解。'))
new(3,'逐日比较','两个候选特征的微弱领先来自哪些日期')
y=para(116,'固定 128 棵树、种子 42、叶节点下限 10。将每天 m = 1 的平方误差减去 m = 2 的平方误差，正值代表 m = 2 当天更准。500 天里 m = 2 有 256 天的绝对误差更小，整体 MSE 降低了 0.75%。')
y=section(y+12,'前后两段的结论不同')
v=read('paired_summary')
v=v[(v.seed==42)&(v.trees==128)&(v.base_m==1)&(v.alternative_m==2)&(v.min_samples_leaf==10)].set_index('period')
rows=[]
for k,s in [('A','2014-04-04 至 2015-04-14'),('B','2015-04-15 至 2016-04-20'),('all','全部 500 日')]:
 t=v.loc[k]
 rows.append([s,f(t.base_MSE),f(t.alternative_MSE),f'{t.MSE_gain:+.6f}',f'{int(t.days_alternative_better)} / {int(t.N)}'])
y=table(y,['目标日区间','m = 1 MSE','m = 2 MSE','MSE 差值','m = 2 更准'],rows,[166,88,88,87,80],26,[2],left=(0,),fs=9.7)
y=note(y+17,'前段、后段实际 RV 的均值分别为 1.494 和 5.004。两段各占 250 日，但大误差经过平方会被放大，后段对整体排名的影响更大。')
y=section(y+20,'累计平方误差差值在 2015 年中出现大幅波动')
z=read('influence_m1_m2_leaf10')
hist=z.sort_values('target_date').reset_index(drop=True)
a1=hist.cumulative_SE_gain.to_numpy()
xl=L+30;xr=R-13;yt=y+11;yb=yt+136
xp=lambda i:xl+i*(xr-xl)/499
yp=lambda s:yb-(s+50)/210*136
for level in [-40,0,40,80,120,160]:
 line(xl,yp(level),xr,yp(level),gray if level==0 else light)
 text(xl-6,yp(level)+3,str(level),8,'sans',gray,1)
for k in ['2014-04','2014-10','2015-04','2015-10','2016-04']:
 ix=hist.index[hist.target_date.str.startswith(k)][0]
 text(xp(ix),yb+12,k,8.2,'sans',gray,.5)
page.draw_polyline([(xp(i),yp(b)) for i,b in enumerate(a1)],color=teal,width=1.35,lineJoin=1)
for i in [304,345,499]:
 page.draw_circle((xp(i),yp(a1[i])),2.45,color=None,fill=red)
text(xp(304)-6,yp(a1[304])-3,'7 月 2 日',8.5,'bold',red,1)
text(xp(345)+7,yp(a1[345])-10,'8 月 28 日',8.5,'bold',red)
text(xp(499)-4,yp(a1[499])-8,'+59.194',8.5,'bold',red,1)
y=note(yb+32,'横轴是目标交易日，纵轴是从首日开始累加的平方误差差值。折线上升时，m = 2 比 m = 1 节省了平方误差。')
y=section(y+19,'单日影响最大的三个交易日')
y=table(y,['目标日','实际 RV','m = 1 预测','m = 2 预测','平方误差差值'],
[[t.target_date,f'{t.actual_RV:.5f}',f(t.base_prediction),f(t.alternative_prediction),f'{t.SE_gain:+.4f}'] for t in z.head(3).itertuples()],[111,83,103,103,109],24,left=(0,))
y=box(y+15,'7 月 2 日两组都大幅低估实际 RV。m = 2 的预测多出约 1.03，却少产生了 58.41 的平方误差，接近全期净差 59.19。仅在评分时去掉这一天，MSE 差值从 0.118388 缩至 0.001575。主结果仍保留全部日期。')
check(note(y+19,'逐日数据　paired_daily.csv　 /　单日影响　influence_m1_m2_leaf10.csv'))
new(4,'复查与运行','叶节点下限的选择比候选特征数更稳定')
y=para(117,'四种情形都使用相同的 500 个验证日。每次只在六组 RF 中比较，叶节点下限为 10 的组合都排第一。种子 42 时两种树数都支持 m = 2，换成 2026 后两种树数都支持 m = 1。')
w=read('best_by_m')
y=section(y+12,'每种候选特征数下的最低 MSE')
def cell(t,m):
 return f"{getattr(t,'best_mse_m'+str(m)):.5f}  /  {int(getattr(t,'best_leaf_m'+str(m)))}"
y=table(y,['种子','树数','m = 1','m = 2','m = 3 对照','RF 首选'],[[t.seed,t.trees,cell(t,1),cell(t,2),cell(t,3),f'm = {t.rf_winner_m}'] for t in w.itertuples()],[51,49,109,109,115,76],26,[0],fs=9.7)
y=note(y+18,'每格给出最低 MSE / 对应叶节点下限。首行为预先约定的主实验。192 棵版本保留前 128 棵，再补 64 棵树。不同情形共享数据，不能当作四个独立样本。')
y=section(y+17,'同一叶节点下限下，m 从 1 改为 2 的 MSE 差值')
q=read('compare_m1_m2').pivot(index=['seed','trees'],columns='min_samples_leaf',values='MSE_gain')
y=table(y,['种子','树数','叶节点下限 10','叶节点下限 20','叶节点下限 50'],[[k[0],k[1],*[f'{r[l]:+.6f}' for l in [10,20,50]]] for k,r in q.iterrows()],[69,68,124,124,124],24)
y=para(y+21,'正值表示 m = 2 更好。下限为 20 或 50 时，m = 2 在四种情形中都更好。下限为 10 时，排序受随机抽样影响。不能用复查中某个更低的数字反过来选择种子，也不能把这些小差距解释为显著优势。')
y=section(y+14,'从历史交易日到下一日预测')
y=para(y+9,'以 rv5 × 10,000 为目标，从 2005-01-04 至 2016-04-20 的 2,743 个交易日构造 2,721 对特征与标签。使用最早的 2,221 对训练，每日扩展并重新拟合，最后一次用 2,720 对。标签最晚到发出日收盘。')
y=para(y+4,'所有模型均有放回抽样，采用平方误差分裂准则，最大深度不限。共拟合 9,000 片森林，保留 1,728,000 个逐树预测值，形成 18,000 条逐日预测。保留逐树预测，不存储树结构。')
y=box(y+5,'在 Code/RF 下执行 python workflow/verify.py --refit 抽查逐树结果。用 python workflow/run.py --workers 4 从头重跑。逐日值见 results/validation_daily.csv。')
check(note(y+18,'项目数据　SSEC_OxfordMan_all.csv 的测试前子集。代码环境　Python 3.12.16，scikit-learn 1.8.0。'))
doc.set_toc([[1,s,i] for i,s in enumerate(['验证结果','候选特征数与分裂','分段与单日影响','稳定性与复现'],1)])
doc.set_metadata({'title':'上证综指随机森林验证与候选特征数比较'})
doc.save(dest,garbage=4,deflate=True)
