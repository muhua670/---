function run_har
% MATLAB Online alternative for the four h=1 models. No extra toolbox needed.
% Open this file with Code/HAR intact, then click Run. No source edits.
root = fileparts(fileparts(mfilename('fullpath')));
out = fullfile(root,'matlab_output');
if ~exist(out,'dir'), mkdir(out); end
cfg = jsondecode(fileread(fullfile(root,'config','settings.json')));
file = fullfile(root,'data','raw',cfg.file);
opts = detectImportOptions(file,'Delimiter',',');
opts = setvartype(opts,{'Var1','Symbol'},'string');
opts = setvartype(opts,{'rv5'},'double');
f = readtable(file,opts);
d = datetime(extractBefore(f.Var1,11),'InputFormat','yyyy-MM-dd');
ix = f.Symbol==string(cfg.symbol) & d>=datetime(cfg.start,'InputFormat','yyyy-MM-dd') ...
    & d<=datetime(cfg.end,'InputFormat','yyyy-MM-dd');
[d,j] = sort(d(ix));
d.Format = 'yyyy-MM-dd';
y = f.rv5(ix)*cfg.scale;
y = y(j);
w = cfg.window_raw;
n = cfg.n_test;
assert(numel(y)==3643 && w==2743 && n==900 && w+n==numel(y));
assert(numel(unique(d))==3643 && all(isfinite(y)) && all(y>0));
X = [y,movmean(y,[4 0]),movmean(y,[21 0])];
X = X(22:end,:);
assert(isequal(size(X),[3622 3]));
forecasts = zeros(n,4);
capsByDay = zeros(n,9);
for i = 1:n
    % Window starts at raw index i. The feature at i+2721 ends at i+2742.
    H = X(i:i+w-22,:);
    assert(size(H,1)==2722 && H(end,1)==y(w+i-1));
    C = ceilings(H,cfg);
    capsByDay(i,:) = reshape(C(2:4,:).',1,9);
    for k = 1:4
        Z = min(H,C(k,:));
        forecasts(i,k) = fitOne(Z);
    end
end
assert(all(isfinite(forecasts(:))) && all(forecasts(:)>0));
origin_date = d(w:end-1); target_date = d(w+1:end); actual = y(w+1:end);
assert(origin_date(1)==datetime(2016,4,20) && target_date(1)==datetime(2016,4,21));
model = ["HAR";"TR1";"TR2";"TR3"];
p = [table(origin_date,target_date,actual),array2table(forecasts,'VariableNames',cellstr(model)')];
writetable(p,fullfile(out,'predictions.csv'));
names = {'TR1_D','TR1_W','TR1_M','TR2_D','TR2_W','TR2_M','TR3_D','TR3_W','TR3_M'};
writetable([table(target_date),array2table(capsByDay,'VariableNames',names)],fullfile(out,'caps.csv'));
r = actual./forecasts;
e = actual-forecasts;
L = cat(3,r-log(r)-1,e.^2,abs(e));
avg = squeeze(mean(L,1));
dm = nan(4,3);
for k = 2:4
    delta = squeeze(L(:,1,:)-L(:,k,:));
    dm(k,:) = sqrt(n)*mean(delta,1)./std(delta,0,1);
end
ql8 = mean(log(forecasts)+r,1)';
metrics = [table(model,ql8),array2table([avg,dm],'VariableNames', ...
    {'QLIKE','MSE','MAE','DM_QLIKE','DM_MSE','DM_MAE'})];
writetable(metrics,fullfile(out,'metrics.csv'));
% Only retrospective diagnostics use full-sample thresholds.
C = ceilings(X,cfg);
R2 = zeros(4,1);
for k = 1:4
    [~,R2(k)] = fitOne(min(X,C(k,:)));
end
gain_pp = 100*(R2-R2(1));
writetable(table(model,R2,gain_pp),fullfile(out,'table2_h1.csv'));
a = readtable(fullfile(root,'results','predictions.csv'));
assert(max(abs(forecasts-a{:,4:7}),[],'all')<1e-8,'Check forecast mismatch');
assert(max(abs(actual-a.actual))<1e-9,'Check actuals');
b = readtable(fullfile(root,'results','table3_h1_DM.csv'));
assert(max(abs(dm(2:4,:)-reshape(b.DM,3,3).'),[],'all')<1e-7,'Check DM');
disp(metrics)
disp('PASS: all 3600 forecasts and 9 DM values agree with Python within tolerance.')
end

function C = ceilings(X,cfg)
U = sort(X,1);
q1 = hazen(U,0.25); q3 = hazen(U,0.75); q95 = hazen(U,cfg.q_upper);
C = [inf(1,3);q95;mean(X,1)+cfg.sd_multiple*std(X,0,1);q3+cfg.iqr_multiple*(q3-q1)];
end

function q = hazen(U,p)
% One-based index. Only interior quantiles are needed here.
h = size(U,1)*p+0.5; a = floor(h);
q = U(a,:)+(h-a)*(U(a+1,:)-U(a,:));
end

function [pred,r2] = fitOne(Z)
A = [ones(size(Z,1)-1,1), Z(1:end-1,:)];
b = Z(2:end,1);
beta = A\b;
pred = [1,Z(end,:)]*beta;
r2 = 1-sum((b-A*beta).^2)/sum((b-mean(b)).^2);
end
